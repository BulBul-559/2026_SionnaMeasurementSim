"""A pair of SRS trials can share one reference fetch per training batch."""

import json
import sys

import numpy as np
from test_stage_alignment import _request
from test_training_view import _plan, _scene

from sionna_measurement_sim.app.observe import observe
from sionna_measurement_sim.app.training_index import main
from sionna_measurement_sim.training import stage_view


def test_two_trials_fetch_one_truth_and_keep_feature_boundaries(tmp_path, monkeypatch, capsys):
    parent, entry = _scene(tmp_path)
    argv = [
        "training_index",
        "--mode",
        "paired",
        "--plan",
        str(_plan(tmp_path, entry)),
        "--output",
        str(tmp_path / "paired"),
    ]
    for trial in (7, 8):
        path = tmp_path / f"obs-{trial}"
        observe(_request(trial=trial), parent.directory, path)
        argv.extend(["--obs", str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    main()
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    original = stage_view.channel_at
    calls = []

    def traced(*args, **kwargs):
        calls.append(kwargs["rows"].tolist())
        return original(*args, **kwargs)

    monkeypatch.setattr(stage_view, "channel_at", traced)
    with stage_view.TrainingView(
        result["index"], result["manifest_sha256"], split="train", max_open=1
    ) as view:
        block = view.read([18, 2, 16, 0, 18])
        assert len(calls) == 1 and len(set(calls[0])) == 2
        assert set(vars(block)) == {"cfr", "target", "valid", "regions", "frequencies_hz"}
        np.testing.assert_array_equal(block.target[[0, 2, 4]], block.target[[1, 3, 0]])
        assert [r["trial_id"] for r in view.identities([18, 2, 16, 0, 18])] == [8, 7, 8, 7, 8]
