"""Fast checks for pilot pairing, reproducibility, and incomplete output."""

import csv
import json
from pathlib import Path

import pytest

from src import pipeline


def test_smoke_replays_and_pairs_zero_leak(tmp_path: Path):
    results = []
    for name in ("first", "second"):
        output = tmp_path / name
        manifest = pipeline.execute(output, smoke=True, workers=1, fallback="basic_strategy")
        assert manifest["rows"] == 52 and manifest["conditions"] == 26
        assert (output / "manifest.json").is_file()
        assert not (output / "INCOMPLETE").exists()
        with (output / "paired_sessions.csv").open(newline="") as handle:
            results.append(list(csv.DictReader(handle)))
    assert results[0] == results[1]

    for batch in ("0", "1"):
        for length in ("3", "6"):
            rows = [r for r in results[0] if r["batch"] == batch and r["N"] == length]
            basic = next(r for r in rows if r["bot"] == "basic_strategy")
            zero_leak = [r for r in rows if r["bot"] == "hidden_card" and r["nominal_rate"] == "0.0"]
            assert len(zero_leak) == 2
            for row in zero_leak:
                assert row["hole_accesses"] == row["changes_from_fallback"] == "0"
                assert row["binary_p"] == basic["binary_p"]
                assert row["pw_p"] == basic["pw_p"]


def test_failed_batch_never_publishes_complete_manifest(tmp_path, monkeypatch):
    class BrokenPool:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def map(self, *_):
            raise RuntimeError("worker failed")

    monkeypatch.setattr(pipeline, "ProcessPoolExecutor", BrokenPool)
    output = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="worker failed"):
        pipeline.execute(output, smoke=True, workers=1, fallback="basic_strategy")
    assert (output / "INCOMPLETE").is_file()
    assert not (output / "manifest.json").exists()


def test_incomplete_rows_are_rejected():
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        pipeline._validate_rows([], sessions=1, lengths=[3], rates=[0.0], B=39)


def test_final_smoke_resumes_without_repeating_completed_batch(tmp_path, monkeypatch):
    config = json.loads(pipeline.CONFIG_PATH.read_text(encoding="utf-8"))
    config["experiment"]["N_values"] = [3, 6]
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(pipeline, "CONFIG_PATH", config_path)
    monkeypatch.setattr(pipeline, "_git", lambda *args: "" if args[0] == "status" else "test-revision")

    class StopAfterFirst:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def map(self, run, tasks):
            yield run(tasks[0])
            raise RuntimeError("interrupted")

    output = tmp_path / "resume"
    arguments = {"mode": "final-smoke", "workers": 1, "fallback": "basic_strategy"}
    monkeypatch.setattr(pipeline, "ProcessPoolExecutor", StopAfterFirst)
    with pytest.raises(RuntimeError, match="interrupted"):
        pipeline.execute(output, **arguments)
    first = output / "batches" / "0000.json"
    saved = first.read_bytes()

    class FinishRemaining(StopAfterFirst):
        def map(self, run, tasks):
            assert [task[0] for task in tasks] == [1]
            return map(run, tasks)

    monkeypatch.setattr(pipeline, "ProcessPoolExecutor", FinishRemaining)
    manifest = pipeline.execute(output, resume=True, **arguments)
    assert manifest["B"] == 1999 and manifest["seed"] == pipeline.FINAL_SMOKE_SEED
    assert manifest["rows"] == 52 and manifest["batches_this_invocation"] == 1
    assert saved == first.read_bytes() and not (output / "INCOMPLETE").exists()


def test_calibration_distinguishes_inflation_from_typical_sampling_variation():
    groups = [
        {"N": length, "bot": bot, "sessions": 250, "binary_flag_rate": 0.048, "pw_flag_rate": 0.076}
        for length in (25, 50, 100, 200)
        for bot in ("basic_strategy", "hilo_counter", "exact_composition")
    ]
    assert pipeline.calibration_decision(groups, 0.05)["decision"] == "GO"
    groups[0]["pw_flag_rate"] = 0.104
    release = pipeline.calibration_decision(groups, 0.05)
    assert release["decision"] == "REVISE"
    assert len(release["checks"]) == 24
    assert release["checks"][1]["flagged"] == 26


def test_final_mode_requires_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_git", lambda *args: "" if args[0] == "status" else "test-revision")
    output = tmp_path / "final"
    with pytest.raises(ValueError, match="requires a complete"):
        pipeline.execute(output, mode="final", workers=1, fallback="basic_strategy")
    assert not output.exists()
