"""Checks for the reporting code. No empirical results use these fixtures."""

import pytest
from scripts.compare_matrix import paired, signature, METRICS


def test_paired_constant_difference():
    a = [dict.fromkeys(METRICS, i) for i in range(5)]
    b = [dict.fromkeys(METRICS, i + 0.25) for i in range(5)]
    for result in paired(a, b).values():
        assert result == {"mean": 0.25, "ci95": [0.25, 0.25]}


def test_validation_identity():
    source = dict(
        config=dict(seed=1729, profile="C2", mode="gz_only", heun_steps=16, noise={}),
        split_hash="unit",
        rows=[dict(id=str(i), noise_seed=i, draw_seed=i + 1, draws=32) for i in range(100)],
    )
    before = signature(source)
    source["rows"][0]["noise_seed"] += 1
    assert before != signature(source)
    source["rows"][0]["id"] = "1"
    with pytest.raises(ValueError):
        signature(source)
