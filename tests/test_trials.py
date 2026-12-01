import numpy as np
import pytest

from mirror.app import MirrorApp
from mirror.metrics import NO_DECISION
from mirror.trials import brushing_trial, count_false_gestures, gesture_trial, identify_trial

from .helpers import fist, palm, thumb_up
from .test_app import FACE, FRAME, FakeIdentifier, brush_hands
from .test_profiles_identity import new_shot, person

FPS = 30


def stream(seconds, hands_at=lambda t: [], face=None, start=0.0):
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        yield FRAME, face, hands_at(t), t


def test_gesture_trial_hit_miss_and_wrong_gesture(cfg):
    g = cfg["gestures"]
    assert gesture_trial(stream(3, lambda t: [palm()]), g, "palm")[0] == "palm"
    assert gesture_trial(stream(3, lambda t: [thumb_up()]), g, "thumb_up")[0] == "thumb_up"
    got, latency = gesture_trial(stream(3, lambda t: [fist()]), g, "palm")
    assert got == "" and latency is None
    # свайп: ладонь быстро идёт вправо
    got, _ = gesture_trial(stream(1.5, lambda t: [palm(cx=0.2 + 0.6 * t)]), g, "swipe_right")
    assert got == "swipe_right"


def test_gesture_latency_is_about_hold_time(cfg):
    _, latency = gesture_trial(stream(3, lambda t: [palm()]), cfg["gestures"], "palm")
    assert cfg["gestures"]["hold_ms"] / 1000 <= latency < cfg["gestures"]["hold_ms"] / 1000 + 0.2


def test_no_false_gestures_while_hand_is_just_raised_or_absent(cfg):
    count, elapsed = count_false_gestures(stream(60, lambda t: [fist()]), cfg["gestures"], 60)
    assert count == 0 and elapsed >= 59
    # рука в кадре и неподвижно показывает ладонь: жест сработает один раз и не повторяется
    count, _ = count_false_gestures(stream(10, lambda t: [palm()]), cfg["gestures"], 10)
    assert count == 1


def test_brushing_trial_reports_zone_and_active_time(cfg):
    pred, active = brushing_trial(stream(14, brush_hands, face=FACE), cfg["brushing"], duration_sec=10)
    assert pred == "upper_left"          # brush_hands по умолчанию: слева, ниже рта
    assert active > 5


def test_brushing_trial_without_hands_gives_no_zone(cfg):
    pred, active = brushing_trial(stream(14, face=FACE), cfg["brushing"], duration_sec=10)
    assert pred == "" and active == 0


def make_app(cfg, vec, profiles):
    from mirror.storage.profiles import ProfileStore
    store = ProfileStore(":memory:")
    for name, v in profiles.items():
        store.add_profile(name, v)
    return MirrorApp(cfg, FakeIdentifier(vec), store, None, {})


def test_identify_trial_known_person_and_timings(cfg):
    base, shots = person(1)
    app = make_app(cfg, new_shot(base, 10), {"Аня": shots})
    got, activation, decision = identify_trial(stream(10, face=FACE), app)
    assert got == "Аня"
    assert 0 <= activation <= 1.0           # дебаунс 0,3 с
    assert activation <= decision <= 3.5


def test_identify_trial_stranger_is_guest(cfg):
    stranger, _ = person(2)
    app = make_app(cfg, new_shot(stranger, 11), {"Аня": person(1)[1]})
    assert identify_trial(stream(10, face=FACE), app)[0] == "guest"


def test_identify_trial_without_face_is_not_counted(cfg):
    base, shots = person(1)
    app = make_app(cfg, new_shot(base, 12), {"Аня": shots})
    assert identify_trial(stream(5), app) == (None, None, None)
