import json
from types import SimpleNamespace

import numpy as np
import pytest

from src import payoff_filter_experiment as experiment
from src.pipeline import CONFIG_PATH, run_batch


@pytest.mark.parametrize(("margins", "expected"), [
    ([0.2, 0.7], False), ([-0.2, -0.7], False), ([0.2, -0.7], True),
    ([0.2, 1e-9], True), ([-0.2, -1e-9], True), ([0.0], True), ([0.7], False),
])
def test_public_mask_uses_only_listed_legal_ranks(margins, expected):
    table = {rank: {"hit": margin, "stand": 0.0} for rank, margin in enumerate(margins, 2)}
    assert experiment.keep_hand(table, 1e-9) is expected


def test_filtered_tail_matches_hand_enumeration():
    settings = {"alpha": .05, "binary_tie_tolerance": 1e-9}
    tables = [
        {2: {"hit": .2, "stand": 0}, 3: {"hit": .9, "stand": 0}},
        {2: {"hit": -.2, "stand": 0}, 3: {"hit": .4, "stand": 0}},
    ]
    records = [SimpleNamespace(action="hit", hole_rank=2), SimpleNamespace(action="stand", hole_rank=2)]
    # Enumerate all four possible draws. Stand's margin on the retained hand
    # is +0.2 for rank 2 and -0.4 for rank 3. Two totals reach the observed one.
    draws = np.array([[0, 0, 1, 1], [0, 1, 0, 1]])
    result = experiment.score_session(records, tables, draws, settings)
    assert result["retained_hands"] == 1 and result["filtered_p"] == 3 / 5
    assert result["pw_p"] == 4 / 5
    records[0] = SimpleNamespace(action="stand", hole_rank=3)
    assert experiment.score_session(records, tables, draws, settings)["filtered_p"] == 3 / 5
    zero = experiment.score_session(records[:1], tables[:1], draws[:1], settings)
    assert zero["retained_hands"] == 0 and zero["filtered_p"] == 1
    retained = experiment.score_session(records[1:], tables[1:], draws[1:], settings)
    assert retained["filtered_p"] == retained["pw_p"]


def test_seeded_experiment_preserves_primary_rows_and_endpoints():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    lengths, rates, draws = [6, 12], [0.0, .25, 1.0], 39
    combined = []
    for batch in range(2):
        task = batch, 2151205, lengths, rates, draws, "basic_strategy", config
        primary, _ = run_batch(task)
        extra, _ = run_batch(task, score_session=experiment.score_session)
        for baseline, row in zip(primary, extra, strict=True):
            assert baseline == {key: row[key] for key in baseline}
        combined.extend(extra)
    experiment.validate(combined, 2, lengths, rates, draws, .05)
    first = experiment.summarize(combined, 2)
    assert experiment.summarize(list(reversed(combined)), 2) == first
    assert len(first) == 18
    combined[0]["filtered_flag"] = 1 - combined[0]["filtered_flag"]
    with pytest.raises(ValueError, match="p-value or flag"):
        experiment.validate(combined, 2, lengths, rates, draws, .05)
