import pytest

from mirror import metrics as m


def ident(person, expected, got, light="day", act="0.4", dec="0.9"):
    return dict(person=person, light=light, expected=expected, got=got, activation_sec=act, decision_sec=dec)


def test_csv_roundtrip_and_header_written_once(tmp_path):
    m.append_row(tmp_path, "identification", ident("P1", "Аня", "Аня"))
    m.append_row(tmp_path, "identification", ident("P2", "guest", "guest"))
    rows = m.read_rows(tmp_path, "identification")
    assert [r["person"] for r in rows] == ["P1", "P2"]
    assert (tmp_path / "identification.csv").read_text(encoding="utf-8").count("person,") == 1
    assert m.read_rows(tmp_path, "gestures") == []        # файла нет, это не ошибка


def test_identification_accuracy_and_far_are_separate():
    rows = [ident("P1", "Аня", "Аня"), ident("P1", "Аня", "Аня"), ident("P1", "Аня", "guest"),
            ident("P1", "Аня", "Борис"),                    # перепутали с другим профилем: тоже ошибка
            ident("P2", "guest", "guest"), ident("P3", "guest", "guest"),
            ident("P4", "guest", "Аня"), ident("P5", "guest", "guest")]
    s = m.identification_summary(rows)
    assert s["accuracy"] == pytest.approx(0.5)             # 2 из 4
    assert s["far"] == pytest.approx(0.25)                 # 1 из 4 чужих принят за своего
    assert s["own_trials"] == 4 and s["stranger_trials"] == 4 and s["people"] == 5


def test_guest_recognised_as_guest_is_not_false_accept():
    s = m.identification_summary([ident("P1", "guest", "guest")])
    assert s["far"] == 0 and s["accuracy"] is None         # своих опытов нет: точность не определена


def test_gestures_accuracy_and_false_rate_per_5_minutes():
    rows = [dict(person="P1", light="day", expected="palm", got="palm", latency_sec="0.6"),
            dict(person="P1", light="day", expected="palm", got="", latency_sec=""),
            dict(person="P1", light="day", expected="thumb_up", got="thumb_up", latency_sec="0.7"),
            dict(person="P1", light="day", expected="swipe_left", got="swipe_right", latency_sec="0.5")]
    false_rows = [dict(person="P1", light="day", minutes="5", count="1"),
                  dict(person="P2", light="day", minutes="10", count="5")]
    s = m.gestures_summary(rows, false_rows)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["per_gesture"]["palm"] == pytest.approx(0.5) and s["per_gesture"]["swipe_left"] == 0
    assert s["false_per_5min"] == pytest.approx(6 / 15 * 5)   # 6 ложных за 15 минут = 2 за 5


def test_brushing_detection_side_and_quadrant():
    def row(exp, pred, active, dur=10):
        return dict(person="P1", light="day", expected_zone=exp, predicted_zone=pred,
                    duration_sec=dur, active_sec=active)
    rows = [row("upper_left", "upper_left", 8), row("upper_left", "lower_left", 7),   # сторона верна, квадрант нет
            row("lower_right", "lower_left", 6),                                      # сторона неверна
            row("upper_right", "", 1)]                                                # чистка не обнаружена
    s = m.brushing_summary(rows)
    assert s["detected"] == pytest.approx(0.75)
    assert s["side"] == pytest.approx(2 / 3)
    assert s["quadrant"] == pytest.approx(1 / 3)


def test_stability_summary():
    rows = [dict(t_sec=str(t), fps=str(f), rss_mb=str(r), errors="0")
            for t, f, r in [(10, 20, 300), (900, 18, 310), (1800, 19, 340)]]
    s = m.stability_summary(rows)
    assert s["minutes"] == 30 and s["fps_min"] == 18 and s["rss_growth_mb"] == 40 and s["errors"] == 0


def test_report_marks_pass_and_fail(tmp_path):
    for r in [ident("P1", "Аня", "Аня")] * 19 + [ident("P1", "Аня", "guest")]:   # 95%
        m.append_row(tmp_path, "identification", r)
    m.append_row(tmp_path, "identification", ident("P2", "guest", "Аня"))          # FAR 100% (1 опыт)
    text = m.build_report(tmp_path)
    line = {ln.split("|")[1].strip(): ln for ln in text.splitlines() if ln.startswith("| ")}
    assert "✓" in line["Идентификация владельцев"]
    assert "✗" in line["Чужие приняты за своих (FAR)"]
    assert "нет данных" in line["Жесты распознаны"]
