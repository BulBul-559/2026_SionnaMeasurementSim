import pytest

from sionna_measurement_sim.postprocess.measurement_summary import REGIONS, summarize


def _row(scene, err, energy, *, signal="success", recipe="a", axis="x", split="train"):
    scored = int(signal == "success" and energy > 0)
    failures = int(signal == "failure")
    zero = int(not scored and signal == "success")
    row = dict(
        scene_id=scene,
        recipe_id=recipe,
        axis_sha256=axis,
        protocol="nr_srs",
        trial_id=1,
        snr_db=10.0,
        noise="awgn",
        receiver_prior="unused",
        split=split,
        reference="exact_cfr",
        coverage_mode="full_plan",
        selected_frames=0,
        received_frames=1,
        total=1,
        failed=failures,
    )
    row["metrics"] = {
        k: dict(scored=scored, zero_reference=zero, nmse=err / energy if scored else None)
        for k in REGIONS
    }
    row["energy_sums"] = {
        k: dict(
            error_energy=err if scored else 0.0,
            reference_energy=energy if scored else 0.0,
            zero_reference_error_energy=err if zero else 0.0,
            estimation_failed=failures,
            no_resources=int(signal == "absent"),
        )
        for k in REGIONS
    }
    return row


def test_scene_weight_not_energy_weight_and_zero_is_separate():
    rows = [
        _row("a", 1.0, 1.0),
        _row("b", 2.0, 100.0),
        _row("c", 6.0, 0.0),
        _row("d", 0, 5, signal="failure"),
        _row("e", 0, 1, signal="absent"),
    ]
    summary = summarize(rows)
    m = summary["groups"][0]["metrics"]["measured"]
    assert summary["counts"]["total"] == 5
    assert m["nmse"] == 3 / 101 and m["scene_mean_nmse"] == 0.51
    assert m["zero_reference_error_energy"] == 6
    assert m["estimation_failed"] == m["zero_reference"] == m["no_resources"] == 1
    assert m["scenes_scored"] == m["scored"] == 2 and m["worst_scene"] == "a"


def test_noncomparable_groups_and_missing_nmse():
    s = summarize([_row("a", 0.0, 0.0), _row("b", 1, 1, axis="y"), _row("c", 1, 1, split="val")])
    assert len(s["groups"]) == 3
    m = s["groups"][0]["metrics"]["measured"]
    assert m["nmse"] is m["scene_mean_nmse"] is m["worst_scene"] is m["scene_p95_nmse"] is None


def test_joint_frames_and_decoder_count_only_completed():
    a, b = _row("a", 0, 1), _row("b", 0, 1)
    for r, bad, bits, errors in [(a, 1, 12, 3), (b, 0, 36, 0)]:
        r["protocol"] = "nr_pusch_joint"
        r["total"] = 2
        for k in REGIONS:
            r["metrics"][k]["scored"] = 2
        r["decoder"] = dict(
            completed=1,
            not_completed=1,
            crc_failed=bad,
            scored_bits=bits,
            bit_errors=errors,
            crc_pass_with_wrong_bits=0,
        )
    g = summarize([a, b])["groups"][0]
    assert g["received_frames"] == 2 and g["total"] == 4
    assert g["decoder"]["bler"] == 0.5 and g["decoder"]["ber"] == 3 / 48
    assert g["decoder"]["not_completed"] == 2


def test_coverage_and_accounting_fail_closed():
    a = _row("a", 1.0, 1.0)
    with pytest.raises(ValueError, match="incomplete"):
        summarize([a, _row("b", 0.0, 0.0, recipe="b")])
    with pytest.raises(ValueError, match="duplicate"):
        summarize([a, a])
    a["energy_sums"]["measured"]["reference_energy"] = 10.0
    with pytest.raises(ValueError, match="accounting"):
        summarize([a])
