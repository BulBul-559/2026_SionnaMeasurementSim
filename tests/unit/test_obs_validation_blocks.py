"""Payload reads are bounded independently of observation publication size."""

from collections import defaultdict

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.io import stage_contract as contract


def _obs(h5, *, joint=True, legacy=False):
    """Five tiny frames with mixed decoder codes, partial sounding and signed IQ bounds."""
    n, nr, nf, symbols = 5, 2, 12, 2
    ports = 2 if joint else 1
    fc, df = 3.5e9, 30e3
    bins = np.arange(-6, 6)
    products = ["cfr_est", "rx_iq", "rx_grid", "decoded_bits"]
    if joint:
        products.append("members")
    codes = np.array([[0, 3], [1, 2], [2, 3], [1, 1], [3, 0]], np.uint8)[:, :ports]
    valid = codes != 1
    done = np.isin(codes, [0, 3])
    measured = np.arange(nf)[None, :] % 2 == np.arange(ports)[:, None]
    pilots = np.zeros((ports, symbols, nf), np.complex64)
    pilots[:, 0, :] = measured
    sym, sub = np.nonzero((pilots != 0).any(axis=0))
    values = np.where(valid[..., None] & measured, 1 + 1j, np.nan)
    offsets = np.array([-2, 0, -1, 0, -2])
    stops = np.array([36, 38, 37, 36, 37])
    iq = np.zeros((n, nr, 40), np.complex64)
    for i in range(n):
        iq[i, :, offsets[i] + 2 : stops[i] + 2] = 1j

    def by_user(v):
        return v if joint else v[:, 0]

    fields = {
        "meta/contract_name": contract.OBS,
        "meta/schema_version": contract.VERSION,
        "meta/products": products,
        "meta/obs_id": "obs",
        "meta/recipe_sha256": "recipe",
        "source/truth_id": "truth",
        "source/manifest_sha256": "manifest",
        "index/observation_id": np.arange(n),
        "index/snapshot_id": np.arange(n),
        "index/frame_id": np.zeros(n, int),
        "index/trial_id": np.zeros(n, int),
        "index/rx_id": np.zeros(n, int),
        "axes/frequencies_hz": fc + df * bins,
        "axes/carrier_hz": fc,
        "axes/time_s": np.arange(n) * 0.01,
        "resources/protocol": "nr_pusch_joint" if joint else "nr_pusch",
        "resources/fft_bin": bins,
        "resources/spacing_hz": df,
        "resources/pilots": pilots,
        "resources/port_map": np.arange(ports)[:, None],
        "resources/power_scale": np.ones(ports),
        "resources/subcarrier_index": sub,
        "resources/symbol_index": sym,
        "resources/measured": measured,
        "resources/interpolated": np.zeros_like(measured),
        "resources/extrapolated": np.zeros_like(measured),
        "signal/rx_grid": np.ones((n, nr, symbols, nf), np.complex64),
        "signal/rx_iq": iq,
        "sampling/first_sample": -2,
        "sampling/fft_size": 16,
        "sampling/sample_rate_hz": df * 16,
        "sampling/oversampling": 1,
        "sampling/cp_length": [2, 2],
        "sampling/cp_sufficient": np.ones((n, nr, symbols), bool),
        "sampling/window_offset": 0 if legacy else offsets,
        "estimates/cfr": np.repeat(values[:, None], nr, axis=1),
        "estimates/decoded_bits": np.repeat(
            by_user(np.where(done, 1, 255)).astype("u1")[..., None], 8, axis=-1
        ),
        "status/detection": ["not_run"] * n,
        "status/noise_variance": np.zeros(n),
        "status/receiver_code": by_user(codes),
        "status/estimation_success": by_user(valid),
        "status/failure_reason": by_user(np.where(valid, "", "failed")),
        "status/decoder_n0": np.where(done.any(axis=1), 0.1, np.nan),
        "status/decoding": by_user(np.array(["crc_pass", "not_run", "error", "crc_fail"])[codes]),
    }
    if not legacy:
        fields["sampling/record_bounds"] = np.column_stack([offsets, stops])
    if joint:
        fields["index/group_id"] = np.zeros(n, int)
        fields["members/tx_id"] = np.tile([0, 1], (n, 1))
        fields["members/link_id"] = fields["members/tx_id"] << 32
    else:
        fields["index/link_id"] = np.zeros(n, int)
    orders = {**contract.ORDERS, **contract.JOINT_ORDERS} if joint else contract.ORDERS
    for k, value in fields.items():
        arr = np.asarray(value)
        if arr.dtype.kind == "U":
            arr = arr.astype(h5py.string_dtype())
        ds = h5.create_dataset(k, data=arr)
        if k in orders:
            ds.attrs["index_order"] = orders[k]


@pytest.fixture
def obs(tmp_path):
    with h5py.File(tmp_path / "obs.h5", "x") as h5:
        _obs(h5)
        yield h5


@pytest.mark.parametrize("hint, budget, expected", [(2, 8192, 2), (64, 1280, 2), (8, 1, 1)])
def test_payload_and_status_reads_are_bounded(obs, monkeypatch, hint, budget, expected):
    # Largest array per record is IQ at 2 ports * 40 samples * 8 B = 640 B.
    watched = {
        "/signal/rx_grid",
        "/signal/rx_iq",
        "/sampling/record_bounds",
        "/sampling/window_offset",
        "/estimates/decoded_bits",
        "/estimates/cfr",
        *("/status/" + key for key in obs["status"]),
    }
    reads = defaultdict(list)
    original = h5py.Dataset.__getitem__

    def bounded(ds, key, *args, **kwargs):
        if ds.name in watched:
            assert isinstance(key, slice), (ds.name, key)
            start, stop, step = key.indices(len(ds))
            assert step == 1 and 0 < stop - start <= expected, (ds.name, key)
            reads[ds.name].extend(range(start, stop))
        return original(ds, key, *args, **kwargs)

    monkeypatch.setattr(contract, "_OBS_BLOCK_BYTES", budget)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", bounded)
    contract.validate_stage(obs, contract.OBS, block_frames=hint)
    assert set(reads) == watched
    assert all(v == list(range(5)) for v in reads.values())


@pytest.mark.parametrize("joint, legacy", [(False, True), (True, True), (False, False)])
def test_accepts_partial_estimates_and_unavailable_decoder_variance(tmp_path, joint, legacy):
    with h5py.File(tmp_path / "o.h5", "x") as h5:
        _obs(h5, joint=joint, legacy=legacy)
        contract.validate_stage(h5, contract.OBS, block_frames=1)


@pytest.mark.parametrize(
    "field, index, value, error",
    [
        ("signal/rx_grid", (4, 0, 1, 0), np.nan, "receiver grid"),
        ("signal/rx_iq", (2, 1, 7), np.inf, "invalid IQ"),
        ("signal/rx_iq", (4, 0, 39), np.nan, "invalid IQ"),
        ("signal/rx_iq", (2, 0, 0), 1j, "IQ padding"),
        ("sampling/record_bounds", (4, 1), 35, "IQ record bounds"),
        ("sampling/window_offset", 4, -5, "truncated IQ record"),
        ("estimates/cfr", (4, 0, 0, 0), np.nan, "non-finite joint estimate"),
        ("estimates/cfr", (4, 1, 1, 0), 1j, "unsounded estimates"),
        ("estimates/cfr", (3, 1, 0, 0), 0j, "failed joint estimate"),
        ("estimates/decoded_bits", (2, 0, 0), 1, "invalid decoded bits"),
        ("estimates/decoded_bits", (4, 1, 1), 255, "invalid decoded bits"),
        ("status/receiver_code", (4, 1), 8, "failure code"),
        ("status/decoder_n0", 2, np.nan, "invalid decoder variance"),
        ("status/noise_variance", 4, -1, "invalid physical noise"),
        ("status/estimation_success", (4, 0), False, "estimation state"),
        ("status/failure_reason", (4, 1), "bad", "failure reason"),
        ("status/decoding", (4, 0), "wrong", "decoder state"),
        ("status/detection", 4, "wrong", "unexpected detector"),
    ],
)
def test_rejects_corruption_in_later_blocks(obs, field, index, value, error):
    obs[field][index] = value
    with pytest.raises(ValueError, match=error):
        contract.validate_stage(obs, contract.OBS, block_frames=2)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_rejects_invalid_frame_limit(obs, bad):
    with pytest.raises(ValueError, match="block_frames"):
        contract.validate_stage(obs, contract.OBS, block_frames=bad)
