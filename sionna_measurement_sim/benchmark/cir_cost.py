"""Measure real MIMO payload and shuffled reconstruction from the same V3 solve."""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from sionna_measurement_sim.io.compact_cir import open_compact_cir, publish_compact_cir
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import checksum, open_truth, publication, write_record
from sionna_measurement_sim.postprocess.stage_qa import Plan, build_truth_qa

REL_LIMIT = 2e-5
WEAK_PEAK = 1e-12
ABS_LIMIT = 1e-10


def _summary(values):
    if not len(values):
        return None
    return {
        k: float(v)
        for k, v in zip(
            ("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]), strict=True
        )
    }


def errors(raw, rebuilt):
    """One error per complete MIMO link. Do not divide by a zero reference."""
    if raw.shape != rebuilt.shape or raw.ndim != 4 or not len(raw):
        raise ValueError("expected aligned [link,rx,tx,frequency]")
    a = raw.reshape(len(raw), -1).astype(np.complex128)
    b = rebuilt.reshape(a.shape).astype(np.complex128)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite channels")
    strong = np.max(abs(a), axis=1) > WEAK_PEAK
    absolute = np.max(abs(b - a), axis=1)
    relative = np.zeros(len(raw))
    relative[strong] = np.linalg.norm((b - a)[strong], axis=1) / np.linalg.norm(a[strong], axis=1)
    return [
        dict(
            max_abs=float(absolute[i]),
            relative_l2=float(relative[i]) if strong[i] else None,
            passed=bool(relative[i] <= REL_LIMIT if strong[i] else absolute[i] <= ABS_LIMIT),
        )
        for i in range(len(raw))
    ]


def _bytes(items):
    return dict(
        logical=sum(x.nbytes for x in items), allocated=sum(x.id.get_storage_size() for x in items)
    )


def _scene(item, root, archive):
    ref = open_truth(root)
    if ref.manifest_sha256 != item.manifest_sha256:
        raise ValueError("wrong truth pin")
    with open_h5_read(root / "truth.h5") as source:
        if "channel/cfr" not in source or "channel/cir" not in source:
            raise ValueError("requires both CFR and CIR in the same solve")
        nt, n, nrx, ntx, nf = source["channel/cfr"].shape
        if (
            nt != 1
            or not np.all(source["links/scene_id"].asstr()[:] == item.scene_id)
            or n > 1024
            or nrx * ntx * nf > 262144
        ):
            raise ValueError("requires a small single-snapshot T with matching axes")
    start = perf_counter_ns()
    publish_compact_cir(root, archive, block_links=4)
    build = (perf_counter_ns() - start) / 1e6
    with open_h5_read(root / "truth.h5") as t, open_compact_cir(archive, truth_dir=root) as arc:
        cfr = t["channel/cfr"]
        if arc.shape[:4] != cfr.shape[:4]:
            raise ValueError("compact CIR axes differ from CFR")
        frequencies = t["axes/frequencies_hz"][:]
        pairs = nrx * ntx
        packed = arc.h5["cir"]
        counts = np.diff(packed["offsets"][:])
        details = []
        timers = []
        for rep in range(3):
            order = np.random.default_rng(4115 + rep).permutation(n)
            for begin in range(0, n, 4):
                ids = order[begin : begin + 4]
                unique, inverse = np.unique(ids, return_inverse=True)
                rows = (ids[:, None] * pairs + np.arange(pairs)).reshape(-1)

                # Handles are prevalidated. Alternate the first route on each pass.
                def direct(links=unique, where=inverse):
                    start = perf_counter_ns()
                    direct = cfr[0, links, :, :, :][where]
                    return direct, (perf_counter_ns() - start) / 1e6

                if rep % 2 == 0:
                    raw, read = direct()
                one = perf_counter_ns()
                selection = arc.read_rows(rows)
                two = perf_counter_ns()
                rebuilt = selection.cfr(frequencies).reshape(len(ids), nrx, ntx, nf)
                three = perf_counter_ns()
                if rep % 2:
                    raw, read = direct()
                timers.append(
                    dict(
                        repeat=rep,
                        links=ids.tolist(),
                        direct_ms=read,
                        packed_ms=(two - one) / 1e6,
                        compute_ms=(three - two) / 1e6,
                    )
                )
                actual = errors(raw, rebuilt)
                if rep == 0:
                    for idx, val in zip(ids, actual, strict=True):
                        details.append(
                            dict(row=int(idx), link_id=int(t["links/link_id"][idx]), **val)
                        )
                    if len(details) == n:
                        details.sort(key=lambda x: x["row"])
                elif any(
                    any(details[i][k] != v for k, v in val.items())
                    for i, val in zip(ids, actual, strict=True)
                ):
                    raise ValueError("reconstruction depends on request order")
        return dict(
            scene_id=item.scene_id,
            split=item.split,
            truth_manifest_sha256=ref.manifest_sha256,
            archive_manifest_sha256=checksum(archive / "manifest.json"),
            compact_file_bytes=(archive / "compact_cir.h5").stat().st_size,
            shape=list(arc.shape),
            frequencies=nf,
            cfr=_bytes([cfr]),
            dense=_bytes(list(t["channel/cir"].values())),
            compact=_bytes(list(packed.values())),
            build_ms=build,
            active_paths=int(counts.sum()),
            empty_rows=int((counts == 0).sum()),
            padding_fraction=(
                1 - float(counts.sum()) / (len(counts) * arc.shape[-1]) if arc.shape[-1] else None
            ),
            paths_per_antenna_pair=_summary(counts),
            timers=timers,
            errors=details,
        )


def run(plan: Path, pin: str, output: Path):
    if checksum(plan) != pin:
        raise ValueError("plan digest mismatch")
    items = Plan.model_validate_json(plan.read_bytes()).scenes
    roots = [(plan.parent / item.truth_dir).resolve(strict=True) for item in items]
    if any(output.resolve().is_relative_to(p) for p in [*roots, plan.parent.resolve()]):
        raise ValueError("independent output required")
    with publication(output) as tmp:
        build_truth_qa(plan, tmp / "qa")
        records = [
            _scene(item, root, tmp / f"compact-{i}")
            for i, (item, root) in enumerate(zip(items, roots, strict=True))
        ]
        per_link = [v for r in records for v in r["errors"]]
        metrics = [m for r in records for m in r["timers"]]
        summary = dict(
            links=len(per_link),
            failed=sum(not x["passed"] for x in per_link),
            relative_l2=_summary(
                [x["relative_l2"] for x in per_link if x["relative_l2"] is not None]
            ),
            weak=sum(x["relative_l2"] is None for x in per_link),
            payload_bytes={
                k: sum(r[k]["allocated"] for r in records) for k in ("cfr", "dense", "compact")
            },
            ms_per_pass={
                k: sum(m[k] for m in metrics) / 3 for k in ("direct_ms", "packed_ms", "compute_ms")
            },
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if checksum(plan) != pin or any(
            open_truth(root).manifest_sha256 != r["truth_manifest_sha256"]
            for root, r in zip(roots, records, strict=True)
        ):
            raise ValueError("source changed during run")
        write_record(
            tmp / "report.json",
            dict(
                contract="v3_mimo_cir_cost_v1",
                plan_sha256=pin,
                limits=dict(relative_l2=REL_LIMIT, weak_peak=WEAK_PEAK, absolute=ABS_LIMIT),
                summary=summary,
                scenes=records,
            ),
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    summary = run(**vars(a))
    print(json.dumps(dict(summary=summary, sha256=checksum(a.output / "report.json"))))
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
