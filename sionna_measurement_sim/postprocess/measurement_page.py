"""Standalone, paginated C comparison browser with no external dependencies."""

import json
from pathlib import Path

TEMPLATE = Path(__file__).with_suffix(".html")


def render(root, report, rows):
    groups = report["groups"]
    keys = {(g["split"], g["recipe_id"], g["axis_sha256"]): i for i, g in enumerate(groups)}
    points = []
    for r in rows:
        point = {
            k: r[k]
            for k in (
                "scene_id",
                "total",
                "failed",
                "received_frames",
                "path",
                "decoder_bler",
                "decoder_completed",
                "spatial_matrices",
                "spatial_silent",
                "spatial_rank_deficient_active",
                "spatial_min_ratio",
                "spatial_max_ratio",
                "decoder_not_completed",
                "measured_nmse",
                "interpolated_nmse",
                "extrapolated_nmse",
            )
        }
        point["group"] = keys[r["split"], r["recipe_id"], r["axis_sha256"]]
        points.append(point)
    embedded = json.dumps(
        {
            "counts": report["counts"],
            "groups": groups,
            "settings": [
                {
                    "domain": "IQ" if spec.get("iq") else "频域",
                    "effects": spec["impairments"],
                }
                for group in groups
                for spec in (report["recipes"][group["recipe_id"]]["spec"],)
            ],
            "points": points,
            "details": report["details"],
            "pin": report["observation_batch_sha256"],
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    safe = embedded.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    (root / "index.html").write_text(
        TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", safe), encoding="utf-8"
    )
