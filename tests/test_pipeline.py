"""Fast checks for pilot pairing, reproducibility, and incomplete output."""

import csv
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
