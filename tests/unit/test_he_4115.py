"""Packed-only HE checks must not open path or raw data."""

import json

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.phy.he_ltf import ACTIVE_BINS, SPACING_HZ
from sionna_measurement_sim.postprocess.he_4115 import measure, report


@pytest.fixture
def case(tmp_path):
    path = tmp_path / "02_empty_ch01.yaml"
    center = 2412000000
    cfg = {
        "input": {"scene_id": "room02"},
        "output": {"root_dir": str(tmp_path)},
        "carrier": {
            "center_frequency_hz": center,
            "num_subcarriers": 245,
            "subcarrier_spacing_hz": SPACING_HZ,
        },
    }
    path.write_text(yaml.safe_dump(cfg))
    with h5py.File(tmp_path / "channel.h5", "w") as h:
        h.attrs["complete"] = True
        h.attrs["plan"] = json.dumps(
            {
                "config": path.name,
                "room": "room02",
                "fft_size": 256,
                "exclude_bins": [-1, 0, 1],
                "center_hz": center,
                "tone_spacing_hz": SPACING_HZ,
            }
        )
        h["link/tx_role"] = "ue"
        h["link/rx_role"] = "bs"
        h["link/phy_link_direction"] = "uplink"
        h["frequency/center_frequency_hz"] = center
        h["frequency/subcarrier_spacing_hz"] = SPACING_HZ
        h["frequency/num_subcarriers"] = 242
        h["frequency/frequencies_hz"] = center + np.array(ACTIVE_BINS) * SPACING_HZ
        h["link_id"] = h["ue_id"] = np.arange(36)
        h["bs_id"] = np.zeros(36, int)
        h["valid_mask"] = np.ones(36, bool)
        tones = np.exp(0.3j * np.array(ACTIVE_BINS))
        h["cfr"] = np.tile(tones.astype(np.complex64), (36, 1, 1, 1))
    return path


def test_report_reference_and_awgn(case):
    result = report([case])
    assert result["cases"][0] == measure(case)
    s = result["summary"]
    assert s["links"] == 36 and s["cfr_bytes"] == 36 * 242 * 8
    assert s["clean"]["link_p50_p95_max"][-1] < 1e-28
    assert s["awgn20"]["nmse"] == pytest.approx(0.01, rel=0.04)
    with pytest.raises(ValueError, match="duplicate"):
        report([case, case])


@pytest.mark.parametrize("key", ["frequency/frequencies_hz", "link_id", "cfr", "valid_mask"])
def test_bad_packed(case, key):
    with h5py.File(case.parent / "channel.h5", "r+") as h:
        h[key][1] = 0
    with pytest.raises(ValueError):
        measure(case)
