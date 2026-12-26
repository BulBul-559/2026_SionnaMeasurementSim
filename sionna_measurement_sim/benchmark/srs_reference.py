"""Compare V3 SRS to independent 5G Toolbox vectors, without MATLAB or RT.

Run python -m sionna_measurement_sim.benchmark.srs_reference from a source checkout.
Resources, cyclic factors and per-active-RE power are hard gates. Raw complex
sequence error is measured separately. Use --require-sequence nr_short to gate it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sionna_measurement_sim.config.stages import ObservationSpec
from sionna_measurement_sim.phy.srs_receiver import pilot_grid

REFERENCE = Path(__file__).with_name("nr_srs_matlab.json")
if not REFERENCE.is_file():  # In a source checkout the vector lives with the test fixtures.
    REFERENCE = Path(__file__).resolve().parents[2] / "tests/fixtures/nr_srs_matlab.json"
MODES = ("zc_like", "nr_zc", "nr_short")
COMPLEX_ATOL = 2e-5  # complex64 pilot rotations, including up to 23 phase increments
POWER_RTOL = 1e-6
_NAMES = ("comb2_default", "comb4_upper", "comb2_fixed", "comb2_hop", "comb4_hop")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _shifts(comb: int, shift: int) -> list[int]:
    # The subset always divides by 12. Map physical phase, not shift labels.
    count = {2: 8, 4: 12}[comb]
    index, remainder = divmod(shift * 12, count)
    if remainder or not 0 <= shift < count:
        raise ValueError("cyclic shift not representable on the subset's 12-point lattice")
    return [index, (index + 6) % 12]


def sounding(case: dict, mode: str, *, base=False) -> ObservationSpec:
    # Only these fixed schedules are comparable. No table or positions are
    # inferred from the reference rows. This is not a general NR hop planner.
    key = (case["csrs"], case["bsrs"], case["bhop"])
    _require(key in {(0, 0, 0), (1, 1, 1), (1, 1, 0)}, "unsupported SRS plan")
    hop = key == (1, 1, 0)
    shift, comb = case["cyclic_shift"], case["comb"]
    if mode == "nr_short":
        period = {2: 8, 4: 12}[comb]
        indices = [shift, (shift + period // 2) % period]
    else:
        indices = _shifts(comb, shift)
    return ObservationSpec(
        protocol="nr_srs",
        spacing_hz=30_000,
        num_prb=case["grid_prb"],
        tx_power_dbm=10,
        srs={
            "start_symbol": 12,
            "num_srs_symbols": 2,
            "sequence_type": mode,
            "sequence_id": case["sequence_id"],
            "comb_size": case["comb"],
            "comb_offset": case["offset"],
            "cyclic_shift_indices": [0] if base else indices,
            "bwp_start_prb": case["start_prb"],
            "bwp_num_prb": 4,
            "hopping": {"enabled": True, "frequency_offsets_prb": [0, 4]} if hop else {},
        },
    )


def _compare(case: dict, mode: str) -> dict:
    label = f"{case['name']}/{mode}"
    rows = np.asarray(case["rows"], dtype=np.float64)
    _require(rows.shape == (96 // case["comb"], 8), f"{label}: reference dimensions")
    _require(np.isfinite(rows).all(), f"{label}: nonfinite reference")
    reference = rows[:, 2::2] + 1j * rows[:, 3::2]
    _require(np.allclose(abs(reference), 1, atol=1e-12, rtol=0), f"{label}: reference magnitude")
    cyclic = reference[:, 1:] / reference[:, :1]
    n = np.tile(np.arange(len(rows) // 2), 2)
    expected = np.exp(1j * n[:, None] * np.asarray(case["alpha_rad"]))
    _require(np.max(abs(cyclic - expected)) < 1e-12, f"{label}: reference phase")

    emitted = []
    power_error = 0.0
    for base, ports in ((True, 1), (False, 2)):
        spec = sounding(case, mode, base=base)
        plan, tx, _ = pilot_grid(spec, ports)
        k, sym = plan.re_subcarrier_indices, plan.re_symbol_indices
        _require(np.array_equal(np.column_stack([k, sym]), rows[:, :2]), f"{label}: indices")
        mask = np.zeros((14, 12 * spec.num_prb), bool)
        mask[sym, k] = True
        _require(
            mask.sum() == len(rows) and np.array_equal(plan.resource_mask, mask),
            f"{label}: resource mask",
        )
        activity = np.broadcast_to(mask, (ports, *mask.shape))
        pilots = plan.pilot_symbols
        _require(
            np.array_equal(pilots != 0, activity) and np.array_equal(tx != 0, activity),
            f"{label}: inactive RE or missing port",
        )
        # V3 uses 10 dBm per occupied RE per port here, not total slot power.
        power = np.abs(tx.astype(np.complex128)) ** 2
        relative = float(np.max(abs(power[activity] / 10 - 1)))
        _require(relative <= POWER_RTOL, f"{label}: per-port RE power")
        _require(np.max(abs(tx / np.sqrt(10) - pilots)) <= COMPLEX_ATOL, f"{label}: transmit phase")
        power_error = max(power_error, relative)
        emitted.append(pilots[:, sym, k].T.astype(np.complex128))

    base, pilots = emitted
    phase_error = float(np.max(abs(pilots / base - cyclic)))
    _require(phase_error <= COMPLEX_ATOL, f"{label}: cyclic factor")
    # No phase fitting, sequence permutation, conjugation or normalization.
    delta = pilots - reference[:, 1:]
    worst = float(np.max(abs(delta)))
    return {
        "indices_equal": True,
        "cyclic_factor_max_abs": phase_error,
        "power_max_relative": power_error,
        "base_max_abs": float(np.max(abs(base - reference[:, :1]))),
        "pilot_max_abs": worst,
        "pilot_nmse": float(np.sum(abs(delta) ** 2) / np.sum(abs(reference[:, 1:]) ** 2)),
        "sequence_matches": worst <= COMPLEX_ATOL,
    }


def compare(reference: Path = REFERENCE) -> dict:
    raw = reference.read_bytes()
    data = json.loads(raw)
    _require(
        data["source"] == "MATLAB 5G Toolbox"
        and [data[k] for k in ("spacing_hz", "slot", "symbol_start", "symbol_count", "ports")]
        == [30000, 0, 12, 2, 2]
        and tuple(c["name"] for c in data["cases"]) == _NAMES,
        "unexpected reference coverage",
    )
    cases = {c["name"]: {mode: _compare(c, mode) for mode in MODES} for c in data["cases"]}
    return {
        "source": data["source"],
        "release": data["matlab_release"],
        "toolbox_version": data["toolbox_version"],
        "reference_sha256": hashlib.sha256(raw).hexdigest(),
        "complex_atol": COMPLEX_ATOL,
        "power_rtol": POWER_RTOL,
        "sequence_matches": {
            mode: all(row[mode]["sequence_matches"] for row in cases.values()) for mode in MODES
        },
        "cases": cases,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--require-sequence", choices=MODES)
    args = parser.parse_args(argv)
    report = compare(args.reference)
    print(json.dumps(report, allow_nan=False, indent=2))
    return int(
        bool(args.require_sequence) and not report["sequence_matches"][args.require_sequence]
    )


if __name__ == "__main__":
    raise SystemExit(main())
