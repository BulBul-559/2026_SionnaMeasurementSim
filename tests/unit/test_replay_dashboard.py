"""Report contract for complete, safe static 4115 panels."""

import pytest

from sionna_measurement_sim.postprocess.replay_dashboard import render


def test_full_panel_escapes_data_and_rejects_duplicates():
    cases = []
    for i in range(7):
        for k in range(6):
            cases.append(
                {
                    "case": "</script>",
                    "bs_ue_m": [i, 0.2],
                    "depth": 4,
                    "diffuse": False,
                    "room": "room02" if k < 3 else "room03",
                    "carrier_hz": [2412e6, 2437e6, 2462e6][k % 3],
                    "details": [
                        dict(
                            link=n,
                            valid=True,
                            paths=1,
                            peak_absolute=0.0,
                            active=0.0,
                            omitted=0.0,
                            full=0.0,
                        )
                        for n in range(36)
                    ],
                    "active": {"p50_p95_max": [0, 0, 0]},
                    "omitted": {"p50_p95_max": [0, 0, 0]},
                    "full": {"p50_p95_max": [0, 0, 0]},
                    "paths": 36,
                }
            )
    data = {"summary": {"files": 42, "links": 1512, "paths": 1512}, "cases": cases}
    page = render(data)
    assert page.count("</script>") == 1 and "\\u003c/script>" in page
    he = {
        "summary": {
            "links": 1512,
            "files": 42,
            "snr_db": 20,
            "clean": {"nmse": 0.0},
            "awgn20": {"nmse": 0.01},
        },
        "cases": [],
    }
    for i, c in enumerate(cases):
        c["case"] = str(i)
        he["cases"].append(
            {
                "case": str(i),
                "center_hz": c["carrier_hz"],
                "room": c["room"],
                "links": 36,
                "energy": 10,
                "clean": {"link_nmse": [0.0] * 36, "nmse": 0.0, "error_energy": 0.0},
                "awgn20": {"link_nmse": [0.01] * 36, "nmse": 0.01, "error_energy": 0.1},
            }
        )
    he["cases"].reverse()
    assert "const hedata={" in render(data, he)
    he["cases"][0]["room"] = "different"
    with pytest.raises(ValueError, match="HE axis"):
        render(data, he)
    he["cases"][0]["room"] = cases[-1]["room"]
    he["summary"]["awgn20"]["nmse"] = 1.0
    with pytest.raises(ValueError, match="aggregate HE"):
        render(data, he)
    cases[-1] = cases[0]
    with pytest.raises(ValueError, match="matrix"):
        render(data)
