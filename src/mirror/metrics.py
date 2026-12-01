"""Журнал замеров и расчёт метрик из раздела «Критерии приёмки» ТЗ.

Опыты записываются в CSV-файлы (data/measurements/*.csv), по одной строке на опыт.
Здесь нет камеры и OpenCV: только запись строк и расчёт процентов, поэтому всё проверяется тестами.
Люди в журнале обозначаются условными метками (P1, P2, ...): имена и лица не сохраняются.
"""
import csv
from collections import defaultdict
from pathlib import Path

from .cv.identity import GUEST

NO_DECISION = "none"   # система не успела принять решение (для своих это ошибка, для чужих не FAR)

FIELDS = {
    # expected: имя профиля или guest; got: что решила система; activation/decision: секунды от появления лица
    "identification": ["person", "light", "expected", "got", "activation_sec", "decision_sec"],
    "gestures": ["person", "light", "expected", "got", "latency_sec"],
    "false_gestures": ["person", "light", "minutes", "count"],
    # side/quadrant: expected и predicted — зона в формате upper_left; active_sec — сколько секунд засчитано как чистка
    "brushing": ["person", "light", "expected_zone", "predicted_zone", "duration_sec", "active_sec"],
    "stability": ["t_sec", "fps", "rss_mb", "errors"],
}

# Целевые значения из ТЗ
TARGETS = {
    "identification": 0.95, "far": 0.05, "activation_sec": 1.0, "gestures": 0.90, "false_per_5min": 2,
    "brushing": 0.85, "side": 0.80, "quadrant": 0.60, "fps": 15.0,
}


def append_row(directory, name, row):
    """Добавляет строку в CSV (создаёт файл с заголовком при первом обращении)."""
    path = Path(directory) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS[name])
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS[name]})


def read_rows(directory, name):
    path = Path(directory) / f"{name}.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(value):
    """Число из ячейки CSV или None, если ячейка пустая."""
    return None if value in ("", None) else float(value)


def _share(hits, total):
    return hits / total if total else None


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


# ---------- расчёт по группам опытов ----------

def identification_summary(rows):
    """Точность для зарегистрированных, доля чужих, принятых за своих (FAR), время активации и решения."""
    own = [r for r in rows if r["expected"] != GUEST]
    strangers = [r for r in rows if r["expected"] == GUEST]
    return {
        "own_trials": len(own),
        "accuracy": _share(sum(r["got"] == r["expected"] for r in own), len(own)),
        "stranger_trials": len(strangers),
        # FAR: незнакомого система назвала именем зарегистрированного профиля
        "far": _share(sum(r["got"] not in (GUEST, NO_DECISION) for r in strangers), len(strangers)),
        "activation_sec": _mean([_num(r["activation_sec"]) for r in rows]),
        "decision_sec": _mean([_num(r["decision_sec"]) for r in rows]),
        "people": len({r["person"] for r in rows}),
        "lights": sorted({r["light"] for r in rows}),
    }


def gestures_summary(rows, false_rows):
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["expected"]][1] += 1
        per[r["expected"]][0] += r["got"] == r["expected"]
    minutes = sum(float(r["minutes"]) for r in false_rows)
    count = sum(int(r["count"]) for r in false_rows)
    return {
        "trials": len(rows),
        "accuracy": _share(sum(h for h, _ in per.values()), len(rows)),
        "per_gesture": {g: _share(h, n) for g, (h, n) in sorted(per.items())},
        "false_minutes": minutes,
        "false_per_5min": count / minutes * 5 if minutes else None,
        "people": len({r["person"] for r in rows}),
    }


def brushing_summary(rows, min_active_share=0.3):
    """Обнаружено: активное время не меньше доли опыта. Сторона и квадрант считаются среди опытов с ответом."""
    detected = [r for r in rows if float(r["active_sec"]) >= min_active_share * float(r["duration_sec"])]
    answered = [r for r in detected if r["predicted_zone"]]
    side = lambda z: z.split("_")[1]  # noqa: E731  (left / right)
    return {
        "trials": len(rows),
        "detected": _share(len(detected), len(rows)),
        "side": _share(sum(side(r["predicted_zone"]) == side(r["expected_zone"]) for r in answered), len(answered)),
        "quadrant": _share(sum(r["predicted_zone"] == r["expected_zone"] for r in answered), len(answered)),
        "people": len({r["person"] for r in rows}),
    }


def stability_summary(rows):
    if not rows:
        return {}
    fps = [float(r["fps"]) for r in rows]
    rss = [v for v in (_num(r["rss_mb"]) for r in rows) if v is not None]
    return {
        "minutes": float(rows[-1]["t_sec"]) / 60,
        "fps_min": min(fps), "fps_avg": sum(fps) / len(fps),
        "rss_growth_mb": (rss[-1] - rss[0]) if len(rss) >= 2 else None,
        "errors": int(rows[-1]["errors"]),
    }


# ---------- итоговая таблица ----------

def _pct(x):
    return "нет данных" if x is None else f"{x:.0%}"


def _mark(ok):
    return "—" if ok is None else ("✓" if ok else "✗")


def build_report(directory):
    """Текст итоговой таблицы метрик (Markdown) по всем CSV в папке."""
    ident = identification_summary(read_rows(directory, "identification"))
    gest = gestures_summary(read_rows(directory, "gestures"), read_rows(directory, "false_gestures"))
    brush = brushing_summary(read_rows(directory, "brushing"))
    stab = stability_summary(read_rows(directory, "stability"))
    T = TARGETS

    def ge(v, t):
        return None if v is None else v >= t

    def le(v, t):
        return None if v is None else v <= t

    rows = [
        ("Идентификация владельцев", f"≥ {T['identification']:.0%}", _pct(ident["accuracy"]),
         ge(ident["accuracy"], T["identification"]), f"{ident['own_trials']} опытов"),
        ("Чужие приняты за своих (FAR)", f"≤ {T['far']:.0%}", _pct(ident["far"]),
         le(ident["far"], T["far"]), f"{ident['stranger_trials']} опытов"),
        ("Активация после появления лица", f"≤ {T['activation_sec']:.0f} с",
         "нет данных" if ident["activation_sec"] is None else f"{ident['activation_sec']:.2f} с",
         le(ident["activation_sec"], T["activation_sec"]), "среднее"),
        ("Жесты распознаны", f"≥ {T['gestures']:.0%}", _pct(gest["accuracy"]),
         ge(gest["accuracy"], T["gestures"]), f"{gest['trials']} опытов"),
        ("Ложные жесты за 5 мин", f"≤ {T['false_per_5min']}",
         "нет данных" if gest["false_per_5min"] is None else f"{gest['false_per_5min']:.1f}",
         le(gest["false_per_5min"], T["false_per_5min"]), f"{gest['false_minutes']:.0f} мин наблюдения"),
        ("Чистка обнаружена", f"≥ {T['brushing']:.0%}", _pct(brush["detected"]),
         ge(brush["detected"], T["brushing"]), f"{brush['trials']} опытов"),
        ("Сторона рта определена верно", f"≥ {T['side']:.0%}", _pct(brush["side"]),
         ge(brush["side"], T["side"]), ""),
        ("Квадрант определён верно", f"≥ {T['quadrant']:.0%}", _pct(brush["quadrant"]),
         ge(brush["quadrant"], T["quadrant"]), ""),
    ]
    if stab:
        rows += [
            ("FPS (минимум за прогон)", f"≥ {T['fps']:.0f}", f"{stab['fps_min']:.1f}",
             ge(stab["fps_min"], T["fps"]), f"среднее {stab['fps_avg']:.1f}"),
            ("Стабильность", "30 мин без сбоев", f"{stab['minutes']:.0f} мин, ошибок {stab['errors']}",
             stab["minutes"] >= 30 and stab["errors"] == 0, _growth(stab["rss_growth_mb"])),
        ]
    else:
        rows.append(("FPS и стабильность", f"≥ {T['fps']:.0f} FPS, 30 мин", "нет данных", None, ""))

    lines = ["| Метрика | Цель | Результат | Статус | Примечание |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {t} | {r} | {_mark(ok)} | {note} |" for n, t, r, ok, note in rows]
    people = max(ident["people"], gest["people"], brush["people"])
    lights = ", ".join(ident["lights"]) or "—"
    lines += ["", f"Людей в опытах: {people}. Освещение в опытах идентификации: {lights}."]
    return "\n".join(lines)


def _growth(mb):
    return "память не измерялась (pip install psutil)" if mb is None else f"рост памяти {mb:+.0f} МБ"
