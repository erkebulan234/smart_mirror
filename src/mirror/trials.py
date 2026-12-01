"""Опыты для замеров метрик. Каждая функция принимает поток кадров, поэтому проверяется без камеры.

Поток: итератор кортежей (frame, face_landmarks | None, hands, now), как в главном цикле приложения.
Запуск с настоящей камерой: measure.py.
"""
from collections import Counter

from .cv.brushing import BrushingTracker, extract_features
from .cv.gestures import GestureRecognizer
from .events import EventType
from .metrics import NO_DECISION


def gesture_trial(stream, gesture_cfg, expected, timeout_sec=3.0):
    """Один опыт с жестом. Возвращает (что распознано или '', время от начала опыта).

    Засчитывается первый сработавший жест: если показали palm, а сработал swipe_left, это ошибка.
    """
    recognizer = GestureRecognizer(gesture_cfg)
    t0 = None
    for _frame, _face, hands, now in stream:
        t0 = now if t0 is None else t0
        got = recognizer.update(hands[0] if hands else None, now)
        if got:
            return got, now - t0
        if now - t0 >= timeout_sec:
            break
    return "", None


def count_false_gestures(stream, gesture_cfg, duration_sec):
    """Сколько жестов сработало за duration_sec, пока человек занят своими делами. Возвращает (число, секунды)."""
    recognizer = GestureRecognizer(gesture_cfg)
    t0, count, elapsed = None, 0, 0.0
    for _frame, _face, hands, now in stream:
        t0 = now if t0 is None else t0
        elapsed = now - t0
        if recognizer.update(hands[0] if hands else None, now):
            count += 1
        if elapsed >= duration_sec:
            break
    return count, elapsed


def brushing_trial(stream, brushing_cfg, duration_sec, prep_sec=2.0):
    """Опыт «чищу заданную зону»: prep_sec на подготовку не считается, затем duration_sec измерения.

    Возвращает (зона, которую система называла чаще всего, секунд засчитано как чистка).
    """
    tracker = BrushingTracker(brushing_cfg)
    near_ratio = brushing_cfg["mouth_distance_ratio"]
    t0, started, zones = None, False, Counter()
    for frame, face, hands, now in stream:
        t0 = now if t0 is None else t0
        if not started:
            if now - t0 < prep_sec:
                continue
            tracker.start(now)
            started, t_start = True, now
        aspect = frame.shape[1] / frame.shape[0] if frame is not None else 4 / 3
        features = extract_features(face, hands, near_ratio, aspect) if face else None
        tracker.update(now, features)
        if tracker.detected_zone:
            zones[tracker.detected_zone] += 1
        if now - t_start >= duration_sec:
            break
    predicted = zones.most_common(1)[0][0] if zones else ""
    return predicted, tracker.elapsed if started else 0.0


def identify_trial(stream, app, decision_timeout_sec=6.0):
    """Опыт идентификации через настоящую логику приложения (MirrorApp).

    Время отсчитывается от первого кадра, где лицо найдено. Возвращает
    (профиль, секунд до FACE_APPEARED, секунд до решения). Профиль NO_DECISION, если решения не было.
    """
    marks = {}

    def on(event_type):
        def handler(event):
            marks.setdefault(event_type, (app._t, event))
        return handler

    app.bus.subscribe(EventType.FACE_APPEARED, on(EventType.FACE_APPEARED))
    app.bus.subscribe(EventType.USER_IDENTIFIED, on(EventType.USER_IDENTIFIED))

    t_face = None
    for frame, face, hands, now in stream:
        app.process(frame, face, hands, now)
        if face and t_face is None:
            t_face = now
        if EventType.USER_IDENTIFIED in marks:
            break
        if t_face is not None and now - t_face >= decision_timeout_sec:
            break
    if t_face is None:
        return None, None, None            # лицо так и не появилось: опыт не засчитывается
    appeared = marks.get(EventType.FACE_APPEARED)
    decided = marks.get(EventType.USER_IDENTIFIED)
    return (decided[1].payload["profile"] if decided else NO_DECISION,
            appeared[0] - t_face if appeared else None,
            decided[0] - t_face if decided else None)
