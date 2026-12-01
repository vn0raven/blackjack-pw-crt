import csv
import json

import pytest

from src.analysis import aggregate, load_run, sample_efficiency


@pytest.fixture
def calibration(tmp_path):
    manifest = {
        "status": "complete", "mode": "calibration", "sessions": 2, "B": 39,
        "lengths": [25], "rates": [], "rows": 6, "conditions": 3, "fallback": "basic_strategy",
        "config": {"experiment": {"N_values": [25], "final": {"B": 39}}, "crt": {"alpha": .05}},
    }
    rows = [
        {"batch": batch, "N": 25, "bot": bot, "regime": "none", "nominal_rate": 0,
         "B": 39, "hole_accesses": 0, "changes_from_fallback": 0, "binary_p": .025,
         "pw_p": .075 if batch == 0 else .05, "binary_flag": 1, "pw_flag": batch}
        for bot in ("basic_strategy", "hilo_counter", "exact_composition")
        for batch in (0, 1)
    ]

    def write():
        (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with (tmp_path / "paired_sessions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    return tmp_path, rows, write


def test_analysis_from_verified_rows(calibration):
    path, _, write = calibration
    write()
    _, rows = load_run(path)
    summary = aggregate(rows, draws=1000)
    assert aggregate(rows[::-1], draws=1000) == summary
    first = summary[0]
    assert (first["binary_flags"], first["pw_flags"], first["pw_minus_binary_pp"]) == (2, 1, -50)
    assert (first["paired_95_low_pp"], first["paired_95_high_pp"]) == (-100, 0)
    assert first["metric"] == "false_alarm"
    assert sample_efficiency(summary) == []


@pytest.mark.parametrize(("defect", "message"), [
    ("incomplete", "marked incomplete"),
    ("duplicate", "Incomplete or duplicate"),
    ("off_grid", "Invalid pw p-value"),
    ("flag", "Invalid pw p-value"),
    ("leak", "accessed hidden cards"),
])
def test_analysis_rejects_inconsistent_data(calibration, defect, message):
    path, rows, write = calibration
    if defect == "incomplete":
        (path / "INCOMPLETE").touch()
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "off_grid":
        rows[0]["pw_p"] = .073
    elif defect == "flag":
        rows[0]["pw_flag"] = 1
    elif defect == "leak":
        rows[0]["hole_accesses"] = 1
    write()
    with pytest.raises(ValueError, match=message):
        load_run(path)


def test_efficiency_uses_smallest_tested_length_and_includes_exact_threshold():
    rows = [
        {"N": n, "regime": "uniform", "nominal_rate": .25, "metric": "detection",
         "binary_flag_rate": binary, "pw_flag_rate": pw}
        for n, binary, pw in [(100, .9, .75), (25, .7, .4), (50, .8, .6)]
    ]
    assert sample_efficiency(rows) == [
        {"regime": "uniform", "nominal_rate": .25,
         "binary_min_tested_N": 50, "pw_min_tested_N": "unreached"}
    ]
