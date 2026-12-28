from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from gravity_bayes.config import Config
from gravity_bayes.evaluation import intervals, aggregate
from gravity_bayes.training import (
    epoch_keys,
    verification,
    save,
    load_checkpoint,
    schedule,
    restore,
    rng_state,
)
from gravity_bayes.models.a_code import ACode


@pytest.mark.parametrize("file", list(Path("configs").glob("*.yaml")))
def test_release_and_permissions(file):
    cfg = Config.read(file)
    spec = cfg.resolve()
    assert spec["oracle"] is False and spec["grid_zyx"] == [30, 200, 200]
    assert spec["noise"]["mode"] == cfg.mode and spec["target_kind"] == cfg.target_kind
    with pytest.raises(ValueError):
        replace(cfg, profile="oracle")
    with pytest.raises(ValueError):
        replace(cfg, mode="use_clean_gradients")
    assert schedule(cfg, 0, 5000) == 1 / cfg.warmup
    assert schedule(cfg, cfg.warmup - 1, 5000) == 1.0
    assert schedule(cfg, 5000, 5000) == 0.0


def test_epoch_tail_and_restart():
    keys = list(range(666))

    def batch(i):
        return epoch_keys(keys, 1729, i, 16)

    rows = sum([batch(i) for i in range(84)], [])
    for i in (0, 666):
        assert sorted(rows[i : i + 666]) == keys
    assert rows[656:672] == batch(41)


def test_atomic_rng(tmp_path):
    fn = tmp_path / "state.pt"
    save(dict(rng=rng_state()), fn)
    expected = torch.rand(5)
    restore(load_checkpoint(fn)["rng"])
    assert torch.equal(torch.rand(5), expected)
    assert not fn.with_suffix(".part").exists()


def test_empirical_scores():
    draws = torch.tensor([[1.0, 4.0], [2.0, 4.0], [3.0, 4.0]])
    truth = torch.tensor([2.0, 8.0])
    metrics = intervals(draws, truth)
    assert metrics["cover90"] == 0.5
    crps = (draws - truth).abs().mean() - 0.5 * (draws[:, None] - draws[None]).abs().mean()
    assert np.isclose(metrics["crps"], crps)
    report = aggregate([dict(id="a", x=1, y=2), dict(id="b", x=3)])
    assert report["mean"]["x"] == 2 and report["count"]["y"] == 1


def test_no_training_if_missing_or_inadequate(tmp_path):
    cfg = Config.read("configs/acode_s1.yaml")
    store = SimpleNamespace(cfg=cfg, audit={})
    with pytest.raises(FileNotFoundError):
        verification(store, tmp_path)
    store.cfg = Config.read("configs/a_general_v1.yaml")
    with pytest.raises(RuntimeError, match="A1"):
        verification(store, tmp_path)


def test_known_count_control_is_separate():
    model = ACode(torch.nn.Identity()).eval()
    context = (torch.zeros(2, 256), None)
    requested = torch.tensor([4, 7])
    control = model.sample_given_count(context, 5, 47, requested)
    assert (control.count == requested).all()
    assert (model.sample(context, 12, 47).count != requested).any()
    with pytest.raises(ValueError):
        model.sample_given_count(context, 2, 47, torch.tensor([1, 8]))
