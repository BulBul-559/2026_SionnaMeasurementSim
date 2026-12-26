"""Synthetic CPU checks of the paired VRL protocol, including validation isolation."""

import numpy as np
import pytest
import torch

from sionna_measurement_sim.benchmark import vision_pair as pair
from sionna_measurement_sim.benchmark import vision_training as train


class _Reader:
    def __init__(self, count, offset):
        self.count, self.offset = count, offset
        self.calls = []

    def __len__(self):
        return self.count

    def get(self, ids):
        self.calls.append(list(ids))
        n = len(ids)
        x = (torch.tensor(ids, dtype=torch.float32) + self.offset) / 32
        return {
            "image": torch.zeros(n, 1, 64, 64),
            "valid_pixel_mask": torch.ones(n, 1, 64, 64, dtype=torch.bool),
            "meter_per_pixel": torch.full((n,), 0.05),
            "target_xy_m": torch.stack((x, 1 - x), dim=1),
            "bs_xy_m": torch.stack((x + 1, x), dim=1),
            "csi_input": torch.zeros(n, 2, 32, 768),
            "csi_power_db": x - 90,
        }


@pytest.fixture
def readers():
    return {
        split: {mode: _Reader(n, offset) for mode in pair.MODES}
        for split, n, offset in (("train", 18, 0), ("val", 9, 32))
    }


def test_gate_checks_full_splits_tail_duplicates_and_pin(readers):
    report = pair.compare_inputs(readers, "cohort")
    assert report["counts"] == {"train": 18, "val": 9}
    assert report["fields"] == sorted(pair._FIELDS)
    for split, n in report["counts"].items():
        order = np.random.default_rng(pair.SEED).permutation(n).tolist()
        expected = [order[i : i + 8] for i in range(0, n, 8)] + [[n - 1, 0, n - 1]]
        for reader in readers[split].values():
            assert reader.calls == expected
    assert pair.compare_inputs(readers, "cohort") == report
    assert pair.compare_inputs(readers, "other")["inputs_sha256"] != report["inputs_sha256"]


@pytest.mark.parametrize("bad", ["count", "extra", "nonfinite", "duplicate"])
def test_input_gate_rejects_bad_validation_rows(readers, bad):
    right = readers["val"]["native"]
    if bad == "count":
        right.count -= 1
    else:
        original = right.get

        def corrupt(ids):
            data = original(ids)
            if bad == "extra":
                data["link_id"] = torch.tensor(ids)
            elif bad == "nonfinite":
                data["csi_power_db"][0] = torch.nan
            elif len(set(ids)) != len(ids):
                data["target_xy_m"][-1, 0] += 1
            return data

        right.get = corrupt
    with pytest.raises(ValueError, match="counts|fields|differs"):
        pair.compare_inputs(readers, "cohort")


@pytest.fixture
def engine(monkeypatch, tmp_path):
    # Real SGD and model fingerprints; only the tiny model and loss are substituted.
    def loss(_, model, batch):
        assert model.training == torch.is_grad_enabled()
        assert model.training != torch.is_inference_mode_enabled()
        assert bool((batch["target_xy_m"][:, 0] < 1).all()) == model.training
        return (model(batch["bs_xy_m"]) - batch["target_xy_m"]).square().mean()

    monkeypatch.setattr(train, "_load", lambda _: (None, "cpu-trainer"))
    monkeypatch.setattr(train, "_source_digest", lambda _: "cpu-source")
    monkeypatch.setattr(train, "_make_model", lambda _: torch.nn.Linear(2, 2))
    monkeypatch.setattr(train, "_loss", loss)
    monkeypatch.setattr(pair, "_loss", loss)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            yield train.Engine(tmp_path, "cpu")
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def test_same_training_order_and_validation_without_updates(engine, readers):
    result = pair.paired(engine, readers)
    (round_,) = result["rounds"]
    assert round_["exact"] and result["warmup_steps_per_mode"] == 0
    expected = pair.batches(18, pair.SEED)[:2]
    assert round_["batches"] == expected
    assert [r["mode"] for r in round_["runs"]] == list(pair.MODES)
    for run in round_["runs"]:
        assert readers["train"][run["mode"]].calls == expected
        assert readers["val"][run["mode"]].calls == [list(range(8)), [8]]
        assert run["steps"] == 2 and run["samples"] == 16 and len(run["val_losses"]) == 2
        assert (
            run["initial_sha256"] != run["final_sha256"] == pair._hash(engine._model.state_dict())
        )
        assert run["peak_allocated_bytes"] is run["peak_reserved_bytes"] is None


@pytest.mark.parametrize("split,field", [("train", "losses"), ("val", "val_losses")])
def test_pair_rejects_loss_drift(engine, readers, split, field):
    readers[split]["native"].offset += 1
    with pytest.raises(ValueError, match="paired runs differ: " + field):
        pair.paired(engine, readers)


def test_evaluation_detects_silent_weight_mutation(engine, readers, monkeypatch):
    evaluate = pair._loss

    def mutate(trainer, model, batch):
        model.weight.add_(1)
        return evaluate(trainer, model, batch)

    monkeypatch.setattr(pair, "_loss", mutate)
    with pytest.raises(ValueError, match="model changed"):
        pair.paired(engine, readers)
