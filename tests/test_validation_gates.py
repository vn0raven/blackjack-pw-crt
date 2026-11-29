"""Test harness and pre-benchmark validation gate stubs for Blackjack PW-CRT."""

import importlib
import json
from pathlib import Path

import pytest


CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "experiment_config.json"


def test_project_scaffold_and_config() -> None:
    """Verify all src modules import cleanly and frozen config loads expected values."""
    module_names = [
        "src",
        "src.simulator",
        "src.ev_engine",
        "src.bots",
        "src.crt",
        "src.pipeline",
        "src.analysis",
    ]
    for name in module_names:
        mod = importlib.import_module(name)
        assert mod is not None

    assert CONFIG_PATH.is_file(), f"Missing config file at {CONFIG_PATH}"
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    assert cfg["game_rules"]["deck_size"] == 52
    assert cfg["game_rules"]["revealed_prefix_min"] == 0
    assert cfg["game_rules"]["revealed_prefix_max"] == 25
    assert cfg["game_rules"]["dealer_peek"] is True
    assert cfg["game_rules"]["dealer_stands_soft_17"] is True
    assert cfg["game_rules"]["fixed_wager"] == 1
    assert cfg["game_rules"]["continuation_hit_below"] == 17
    assert cfg["game_rules"]["actions"] == ["hit", "stand"]

    assert cfg["crt"]["alpha"] == 0.05
    assert cfg["crt"]["binary_tie_tolerance"] == 1e-9

    assert cfg["experiment"]["N_values"] == [25, 50, 100, 200]
    assert cfg["experiment"]["leak_rates"] == [0.0, 0.1, 0.25, 0.5, 1.0]
    assert cfg["experiment"]["pilot"] == {"sessions": 100, "B": 499}
    assert cfg["experiment"]["final"] == {"sessions": 500, "B": 1999}


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_1_deck_conservation() -> None:
    """Gate 1: Total deck count conserved at 52 cards."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_2_rule_enforcement() -> None:
    """Gate 2: Soft/hard Ace handling, S17 dealer, bust, and push rules."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_3_peek_conditioning() -> None:
    """Gate 3: Peek conditioning zeros impossible hole ranks and renormalizes."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_4_brute_force_ev_verification() -> None:
    """Gate 4: Brute-force EV verification including hard-16 vs 6 with {5, 5, 10, 10}."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_5_cache_integrity() -> None:
    """Gate 5: Cached EV values match dynamic recomputation."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_6_information_isolation() -> None:
    """Gate 6: Bots 1-3 cannot read dealer hole rank H."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_7_invariance_property() -> None:
    """Gate 7: Scale and shift invariance of CRT p-values."""


@pytest.mark.skip(reason="Pending Phase 2/3 implementation")
def test_gate_8_false_alarm_calibration() -> None:
    """Gate 8: CRT p-values under honest play follow Uniform(0, 1)."""
