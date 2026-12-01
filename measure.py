"""Замеры метрик из ТЗ на настоящей камере. Результаты пишутся в data/measurements/*.csv.

Люди в журнале обозначаются метками (P1, P2, ...): ни имён, ни кадров не сохраняется.

  python measure.py identify  --person P1 --light day --expected Еркебулан --trials 10
  python measure.py identify  --person P2 --light day --expected guest     --trials 10   # чужой человек
  python measure.py gestures  --person P1 --light day --trials 5
  python measure.py false     --person P1 --light day --minutes 5      # ложные жесты за время обычных движений
  python measure.py brushing  --person P1 --light day --trials 2       # чистка каждой из 4 зон по 10 с
  python measure.py stability --minutes 30                             # FPS и память на длинном прогоне
  python measure.py report                                             # итоговая таблица

Во всех опытах управление в окне камеры: ПРОБЕЛ = начать опыт, q = закончить.
--light: метка освещения (например day, evening): нужны два разных значения.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import cv2  # noqa: E402

from mirror import metrics  # noqa: E402
from mirror.config import load_config, resolve_path  # noqa: E402
from mirror.events import ZONES  # noqa: E402
from mirror.trials import brushing_trial, count_false_gestures, gesture_trial, identify_trial  # noqa: E402

GESTURES = ("palm", "thumb_up", "swipe_left", "swipe_right")
OUT_DIR = resolve_path("data/measurements")


class Rig:
    """Камера + MediaPipe + окно. Даёт поток кадров в том же формате, что главный цикл приложения."""

    def __init__(self, cfg, need_hands=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        from mirror.models import ensure_model

        self.cfg, self.mp = cfg, mp
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model("face_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_faces=1))
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model("hand_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_hands=2))
        cam = cfg["camera"]
        self.cap = cv2.VideoCapture(cam["index"])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
        if not self.cap.isOpened():
            raise SystemExit("Камера не открылась: проверьте camera.index в config.yaml")
        self.win = "measure"
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        self.text = ""
        self.quit = False

    def frames(self):
        """Бесконечный поток (frame, face, hands, now). Окно обновляется здесь же."""
        while not self.quit:
            ok, frame = self.cap.read()
            if not ok:
                return
            if self.cfg["camera"]["mirror"]:
                frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            f = self.face.detect(img)
            h = self.hand.detect(img)
            self._show(frame)
            yield (frame, f.face_landmarks[0] if f.face_landmarks else None,
                   list(h.hand_landmarks), now)

    def _show(self, frame):
        view = frame.copy()
        for i, line in enumerate(self.text.split("\n")):   # cv2.putText не умеет кириллицу: текст латиницей
            cv2.putText(view, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(self.win, view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self.quit = True

    def wait_space(self, text):
        """Ждёт пробел; кадры при этом показываются. False, если нажали q."""
        self.text = text + "\nSPACE = start, q = quit"
        while not self.quit:
            ok, frame = self.cap.read()
            if not ok:
                return False
            if self.cfg["camera"]["mirror"]:
                frame = cv2.flip(frame, 1)
            view = frame.copy()
            for i, line in enumerate(self.text.split("\n")):
                cv2.putText(view, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(self.win, view)
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" "):
                return True
            if key == ord("q"):
                self.quit = True
        return False

    def flash(self, text, sec=1.2):
        self.text = text
        t0 = time.perf_counter()
        for _ in self.frames():
            if time.perf_counter() - t0 >= sec:
                break

    def close(self):
        self.cap.release()
        cv2.destroyAllWindows()


# ---------- команды ----------

def cmd_identify(args, cfg):
    from mirror.app import MirrorApp
    from mirror.cv.identity import FaceIdentifier
    from mirror.storage.profiles import ProfileStore

    store = ProfileStore(resolve_path(cfg["storage"]["db_path"]))
    if args.expected != "guest" and args.expected not in store.list_profiles():
        raise SystemExit(f"Профиля '{args.expected}' нет. Есть: {store.list_profiles()}. "
                         "Для чужого человека укажите --expected guest")
    identifier = FaceIdentifier(cfg["identification"])
    rig = Rig(cfg)
    try:
        for i in range(1, args.trials + 1):
            if not rig.wait_space(f"Trial {i}/{args.trials}: leave the frame, press SPACE, step in"):
                break
            app = MirrorApp(cfg, identifier, store)       # новый экземпляр: каждый опыт начинается в состоянии ожидания
            rig.text = "Look at the mirror"
            got, activation, decision = identify_trial(rig.frames(), app)
            if rig.quit:
                break
            if got is None:
                print(f"Опыт {i}: лицо не появилось, не засчитан")
                continue
            metrics.append_row(OUT_DIR, "identification", dict(
                person=args.person, light=args.light, expected=args.expected, got=got,
                activation_sec="" if activation is None else f"{activation:.2f}",
                decision_sec="" if decision is None else f"{decision:.2f}"))
            ok = got == args.expected
            print(f"Опыт {i}: ожидалось {args.expected}, система: {got}, "
                  f"активация {activation if activation is None else round(activation, 2)} с, "
                  f"решение {decision if decision is None else round(decision, 2)} с -> {'верно' if ok else 'ОШИБКА'}")
            rig.flash("OK" if ok else "WRONG")
    finally:
        rig.close()
        store.close()


def cmd_gestures(args, cfg):
    rig = Rig(cfg)
    try:
        for n in range(1, args.trials + 1):
            for g in GESTURES:
                if not rig.wait_space(f"Round {n}: show {g}"):
                    return
                rig.text = f"Show {g} now"
                got, latency = gesture_trial(rig.frames(), cfg["gestures"], g)
                if rig.quit:      # опыт прерван клавишей q: не засчитываем
                    return
                metrics.append_row(OUT_DIR, "gestures", dict(
                    person=args.person, light=args.light, expected=g, got=got,
                    latency_sec="" if latency is None else f"{latency:.2f}"))
                print(f"Раунд {n}, {g}: система: {got or 'не распознан'} -> {'верно' if got == g else 'ОШИБКА'}")
                rig.flash("OK" if got == g else "WRONG", 0.8)
    finally:
        rig.close()


def cmd_false(args, cfg):
    rig = Rig(cfg)
    try:
        if not rig.wait_space(f"Act normally for {args.minutes} min: talk, touch face, wave. Gestures count as errors"):
            return
        rig.text = "Recording... (q = stop early)"
        count, elapsed = count_false_gestures(rig.frames(), cfg["gestures"], args.minutes * 60)
        minutes = elapsed / 60
        if minutes > 0.2:
            metrics.append_row(OUT_DIR, "false_gestures", dict(
                person=args.person, light=args.light, minutes=f"{minutes:.2f}", count=count))
        print(f"Ложных жестов: {count} за {minutes:.1f} мин (это {count / minutes * 5 if minutes else 0:.1f} за 5 мин)")
    finally:
        rig.close()


def cmd_brushing(args, cfg):
    rig = Rig(cfg)
    try:
        for n in range(1, args.trials + 1):
            for zone in ZONES:
                label = zone.replace("_", " ")
                if not rig.wait_space(f"Round {n}: brush {label} (as seen in mirror) for {args.seconds}s"):
                    return
                rig.text = f"Get ready: {label}"
                predicted, active = brushing_trial(rig.frames(), cfg["brushing"], args.seconds)
                if rig.quit:
                    return
                metrics.append_row(OUT_DIR, "brushing", dict(
                    person=args.person, light=args.light, expected_zone=zone, predicted_zone=predicted,
                    duration_sec=args.seconds, active_sec=f"{active:.1f}"))
                print(f"Раунд {n}, {zone}: система назвала {predicted or '—'}, засчитано {active:.1f} с из {args.seconds}")
                rig.flash("done", 0.8)
    finally:
        rig.close()


def cmd_stability(args, cfg):
    from mirror.app import MirrorApp
    from mirror.cv.identity import FaceIdentifier
    from mirror.services.schedule import load_schedule
    from mirror.storage.profiles import ProfileStore
    from mirror.ui.renderer import Renderer

    try:
        import psutil
        proc = psutil.Process()
        rss = lambda: proc.memory_info().rss / 1e6  # noqa: E731
    except ImportError:
        print("psutil не установлен: память измеряться не будет (pip install psutil)")
        rss = lambda: ""  # noqa: E731

    store = ProfileStore(resolve_path(cfg["storage"]["db_path"]))
    app = MirrorApp(cfg, FaceIdentifier(cfg["identification"]), store, None,
                    load_schedule(resolve_path(cfg["schedule"]["path"])))
    renderer = Renderer(cfg["ui"])
    rig = Rig(cfg)
    (OUT_DIR / "stability.csv").unlink(missing_ok=True)   # каждый прогон пишется заново
    rig.text = ""
    t_start = last = time.perf_counter()
    frames_in_interval, errors = 0, 0
    print(f"Прогон {args.minutes} мин. Работайте у зеркала как обычно (появляйтесь, показывайте жесты). q = стоп.")
    try:
        stream = rig.frames()
        while True:
            try:
                frame, face, hands, now = next(stream)
                app.process(frame, face, hands, now)
                renderer.render(frame, app.build_view())
            except StopIteration:
                break
            except Exception as e:   # сбой одного кадра не прерывает прогон, но считается ошибкой
                errors += 1
                print(f"Ошибка кадра: {type(e).__name__}: {e}", file=sys.stderr)
            frames_in_interval += 1
            now = time.perf_counter()
            if now - last >= 10:
                fps = frames_in_interval / (now - last)
                metrics.append_row(OUT_DIR, "stability", dict(
                    t_sec=f"{now - t_start:.0f}", fps=f"{fps:.1f}",
                    rss_mb=rss() if rss() == "" else f"{rss():.0f}", errors=errors))
                print(f"{(now - t_start) / 60:5.1f} мин  FPS {fps:5.1f}  ошибок {errors}")
                last, frames_in_interval = now, 0
            if now - t_start >= args.minutes * 60:
                break
    finally:
        rig.close()
        store.close()


def cmd_report(args, cfg):
    text = metrics.build_report(OUT_DIR)
    print(text)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(f"\nСохранено: {OUT_DIR / 'summary.md'}")


def main():
    p = argparse.ArgumentParser(description="Замеры метрик умного зеркала")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--person", required=True, help="метка человека: P1, P2, ...")
        sp.add_argument("--light", required=True, help="метка освещения: day, evening, ...")

    sp = sub.add_parser("identify"); common(sp)
    sp.add_argument("--expected", required=True, help="имя профиля или guest (чужой человек)")
    sp.add_argument("--trials", type=int, default=10)
    sp = sub.add_parser("gestures"); common(sp)
    sp.add_argument("--trials", type=int, default=5, help="сколько раз показать каждый жест")
    sp = sub.add_parser("false"); common(sp)
    sp.add_argument("--minutes", type=float, default=5)
    sp = sub.add_parser("brushing"); common(sp)
    sp.add_argument("--trials", type=int, default=2, help="сколько кругов по 4 зонам")
    sp.add_argument("--seconds", type=int, default=10, help="длительность опыта на зону")
    sp = sub.add_parser("stability")
    sp.add_argument("--minutes", type=float, default=30)
    sub.add_parser("report")

    args = p.parse_args()
    cfg = load_config()
    {"identify": cmd_identify, "gestures": cmd_gestures, "false": cmd_false, "brushing": cmd_brushing,
     "stability": cmd_stability, "report": cmd_report}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
