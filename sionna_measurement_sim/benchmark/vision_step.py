"""CPU-only VisionRadioLoc training-step parity for the frozen pilot's first two links."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack, closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

_SEED = 4115
_LR = 1e-3
_LIMIT = 512
_FIELDS = ("image", "valid_pixel_mask", "meter_per_pixel", "target_xy_m",
           "bs_xy_m", "csi_input", "csi_power_db")
_TRAINER = "stage2_h1v2_integrated_reranker_train"
_ATOL, _RTOL = 1e-6, 1e-5


def _hash(tensors):
    h = hashlib.sha256()
    for name, x in sorted(tensors.items()):
        h.update(json.dumps([name, list(x.shape), str(x.dtype)]).encode())
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def _compare(left, right, *, exact=False):
    if not left or left.keys() != right.keys():
        raise ValueError("empty or differing tensor names")
    errors = {}
    for name, x in left.items():
        y = right[name]
        if (x.dtype != y.dtype or x.shape != y.shape or not torch.isfinite(x).all()
                or not torch.isfinite(y).all()):
            raise ValueError(f"invalid tensor {name}")
        if torch.equal(x, y):
            errors[name] = 0.0
        elif exact or not x.is_floating_point() or not torch.allclose(x, y, atol=_ATOL, rtol=_RTOL):
            raise ValueError(f"tensor mismatch: {name}")
        else:
            errors[name] = float((x - y).abs().max())
    return {
        "vrl_sha256": _hash(left), "merged_sha256": _hash(right),
        "compared": len(errors), "max_abs": max(errors.values()),
        "nonzero_errors": {k: v for k, v in errors.items() if v},
    }


def _make_model(trainer):
    from csi_encoder.config import S1BackboneConfig
    from csi_encoder.models.s1_backbones import build_s1_backbone
    from vision_encoder.models import VisualEnvironmentEncoder
    from vision_radio_loc.models.feature_adapters import PowerScalarFusion

    vision = VisualEnvironmentEncoder.from_config(
        backbone_name="resunet", image_channels=1, pretrained_backbone=False,
        tokenizer_hidden_dim=16, token_dim=32, token_stride_pixels=16,
    )
    csi = build_s1_backbone(S1BackboneConfig(
        name="spectral_conv_pyramid", in_channels=2, ant_pairs=32, subcarriers=768,
        width=8, latent_dim=32,
    ))
    return torch.nn.ModuleDict({
        "vision": trainer.VisionCandidateFeatureForward(vision),
        "csi": trainer.CsiGlobalTokenForward(csi),
        "power": PowerScalarFusion(feature_dim=32),
        "matcher": trainer.build_matcher(
            fusion="f3", head="h1v2", candidate_mask_policy="valid",
            csi_dim=32, candidate_feature_dim=32,
        ),
        "reranker": trainer.TopKCandidateReranker(
            csi_dim=32, candidate_feature_dim=32, hidden_dim=32,
        ),
    }).train()


def _step(trainer, model, batch):
    torch.manual_seed(_SEED)
    opt = torch.optim.SGD(model.parameters(), lr=_LR, foreach=False)
    opt.zero_grad(set_to_none=True)
    embedding, tokens, features = trainer.encode_train_features(
        batch=batch, csi_forward=model["csi"], vision_forward=model["vision"],
        csi_token_source="global", candidate_strategy="vision_token", soft_label_sigma_m=0.75,
    )
    embedding, tokens = trainer.fuse_csi_power_by_target(
        csi_embedding=embedding, csi_tokens=tokens, batch=batch,
        power_fusion=model["power"], power_key="csi_power_db", power_target="global",
    )
    count = batch["candidate_valid_mask"].sum(dim=1)
    if (count < 10).any():
        raise ValueError("top-10 reranking requires at least 10 valid image tokens")
    loss, metrics = trainer.compute_loss_and_metrics(
        matcher=model["matcher"], reranker=model["reranker"], batch=batch,
        csi_embedding=embedding, csi_tokens=tokens, candidate_features=features,
        topk=10, offset_weight=0.2, rerank_weight=1.0, rerank_primary_weight=1.0,
        rerank_mixture_nll_weight=0.0, rerank_mixture_sigma_m=1.0,
        rerank_mixture_offset_gradient=True,
    )
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    loss.backward()
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    opt.step()
    losses = {key: metrics[key] for key in ("base_ce_loss", "base_offset_loss", "rerank_ce_loss")}
    forward = {
        "csi_embedding": embedding.detach(), "vision_features": features.detach(),
        "valid_candidates": count, "prediction": metrics["pred_xy"],
        "candidate_target_weights": batch["candidate_target_weights"],
    }
    return {
        "forward": forward, "loss": losses | {"total": loss.detach()},
        "gradients": grads,
        "after_sgd": {k: p.detach().clone() for k, p in model.named_parameters()},
    }


def _worker(vrl: Path):
    """Child interpreter uses VRL's existing environment for its TensorBoard import."""
    import importlib
    from unittest.mock import patch

    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("network disabled for model parity")

    sys.addaudithook(offline)
    sys.path[:0] = [str(vrl / "src"), str(vrl / "scripts")]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(_SEED)
    runs = {}
    with patch.object(torch, "load", side_effect=RuntimeError("weight loading disabled")):
        trainer = importlib.import_module(_TRAINER)
        model = _make_model(trainer)
        initial = deepcopy(model.state_dict())
        for branch in ("vrl", "merged"):
            with np.load(f"{branch}.npz", allow_pickle=False) as data:
                batch = {key: torch.from_numpy(data[key]) for key in _FIELDS}
            if (batch["csi_input"].shape != (2, 2, 32, 768)
                    or batch["image"].shape[:2] != (2, 1)
                    or max(batch["image"].shape[2:]) > _LIMIT):
                raise ValueError("unexpected input shape or pixel budget")
            model.load_state_dict(initial, strict=True)
            _compare(initial, model.state_dict(), exact=True)
            runs[branch] = _step(trainer, model, batch)
    first, second = runs["vrl"], runs["merged"]
    checks = {k: _compare(first[k], second[k]) for k in first}
    # Check the update itself to avoid hiding a sign error behind a large initial value.
    delta = {
        branch: {k: value - initial[k] for k, value in run["after_sgd"].items()}
        for branch, run in runs.items()
    }
    checks["sgd_delta"] = _compare(delta["vrl"], delta["merged"])
    changed = {}
    for branch, updates in delta.items():
        changed[branch] = {
            part: sum(bool(torch.count_nonzero(d)) for k, d in updates.items()
                      if k.startswith(part + ".")) for part in model
        }
        if not all(changed[branch][p] for p in ("vision", "csi", "matcher")):
            raise ValueError(f"missing encoder or matcher update: {branch}")
    files = {}
    for name, module in tuple(sys.modules.items()):
        if name == _TRAINER or name.split(".")[0] in {
            "vision_radio_loc", "vision_encoder", "csi_encoder",
        }:
            source = Path(module.__file__).resolve(strict=True).relative_to(vrl)
            files[str(source)] = hashlib.sha256((vrl / source).read_bytes()).hexdigest()
    report = {
        "torch": torch.__version__, "python": sys.version.split()[0],
        "trainer_sha256": files[f"scripts/{_TRAINER}.py"],
        "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "initial_sha256": _hash(initial), "lr": _LR, "seed": _SEED,
        "losses": {b: {k: float(v) for k, v in r["loss"].items()} for b, r in runs.items()},
        "valid_candidates": first["forward"]["valid_candidates"].tolist(),
        "updated_parameter_tensors": changed, "checks": checks,
        "no_gradient": sorted(first["after_sgd"].keys() - first["gradients"].keys()),
        "atol": _ATOL, "rtol": _RTOL,
    }
    Path("step.json").write_text(json.dumps(report, allow_nan=False))


def _size_guard(root, names):
    from PIL import Image

    for s in names:
        path = root / "assets" / s / "floorplan_1p60.png"
        if path.stat().st_size > 4 * 1024**2:
            raise ValueError("floorplan PNG exceeds byte budget")
        with Image.open(path) as image:
            if max(image.size) > _LIMIT:
                raise ValueError("floorplan exceeds pixel budget")


def _merged(batch, raw, assets, csi):
    images, meta = assets
    h, w = ((np.max([images[s].shape for s, _ in batch], axis=0) + 31) // 32) * 32
    pixels = np.zeros((len(batch), 1, h, w), dtype=np.float32)
    mask = np.zeros_like(pixels, dtype=bool)
    for j, (scene, _) in enumerate(batch):
        ih, iw = images[scene].shape
        pixels[j, 0, :ih, :iw] = images[scene]
        mask[j, 0, :ih, :iw] = True
    return {
        "image": torch.from_numpy(pixels), "valid_pixel_mask": torch.from_numpy(mask),
        "meter_per_pixel": torch.tensor([meta[s]["meter_per_pixel"] for s, _ in batch],
                                        dtype=torch.float32),
        "target_xy_m": torch.from_numpy(raw["target_xy"]),
        "bs_xy_m": torch.from_numpy(raw["bs"][:, :2]),
        "csi_input": csi.cfr_batch_to_energy_norm_complex(raw["cfr"], eps=1e-12),
        "csi_power_db": csi.cfr_batch_power_db(raw["cfr"], eps=1e-12),
    }


def _inputs(root, vrl, selected, work, stack):
    from torch.utils.data import DataLoader

    from ..io.envmimo_reference import check_scene
    from . import visionradioloc as pilot
    from .training_io import read_batch

    links, csi = pilot._consumer(vrl)
    source = pilot._source(vrl)
    sources, batches = pilot._open(stack, root, selected, check_scene, boundary=False)
    batch = batches[0][:2]
    names = sorted({s for s, _ in batch})
    _size_guard(root, names)
    assets = pilot._assets(root, names)
    records = links.build_scene_dataset_records(root, split="train", limit=4)
    slots = pilot._records(records, root, selected)
    plan = pilot._plan(batches, selected, sources, slots)
    path = work / "plan.json"
    path.write_text(json.dumps(plan, sort_keys=True))
    with closing(links.CfrLinkDataset(
        scene_dataset_root=root, split="train", scene_limit=4,
        link_index_path=path, cache_root=None, seed=_SEED, candidate_strategy="vision_token",
        include_image=True, include_csi_input=True, include_csi_power=True,
        csi_feature_mode="energy_norm_complex", csi_energy_norm_eps=1e-12,
    )) as ds:
        if (pilot._records(ds.records, root, selected) != slots or len(ds) != 128
                or not isinstance(ds.index, links.TensorLinkIndex)):
            raise ValueError("unexpected consumer index")
        actual = next(iter(DataLoader(ds, batch_sampler=[[0, 1]], num_workers=0,
                                      collate_fn=links.cfr_link_collate_fn)))
    raw, _, n = read_batch(sources, batch, merged=True)
    if n != 2 or raw["cfr"].shape != (2, 16, 2, 768):
        raise ValueError("expected two full CFR links")
    checks = {}
    pilot._compare(batch, raw, actual, selected=selected, slots=slots, assets=assets,
                   csi=csi, errors=checks, root=root)
    inputs = {k: actual[k] for k in _FIELDS}
    merged = _merged(batch, raw, assets, csi)
    comparison = _compare(inputs, merged)
    for branch, data in (("vrl", inputs), ("merged", merged)):
        np.savez(work / f"{branch}.npz", **{k: t.numpy() for k, t in data.items()})
    if source != pilot._source(vrl) or pilot._assets(root, names)[1] != assets[1]:
        raise ValueError("consumer source or assets changed")
    return {
        "consumer": source, "plan_sha256": pilot._digest(batches),
        "tensor_plan_sha256": pilot._digest(plan), "keys": batch,
        "global_link_id": actual["global_link_id"].tolist(),
        "raw_cfr_sha256": pilot._sha(raw["cfr"].tobytes()),
        "assets": assets[1], "padded_shape": list(actual["image"].shape),
        "input_check": comparison, "field_max_abs": checks,
    }


def _execute(work, vrl):
    env = dict(os.environ)
    env.update({k: "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                                  "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT", "HF_HUB_OFFLINE")})
    env.update(CUDA_VISIBLE_DEVICES="", XDG_CACHE_HOME=str(work), TORCH_HOME=str(work),
               MPLCONFIGDIR=str(work), TMPDIR=str(work))
    subprocess.run(
        [str(vrl / ".venv/bin/python"), "-I", "-B", str(Path(__file__).resolve()), str(vrl)],
        cwd=work, env=env, check=True, timeout=180,
    )
    return json.loads((work / "step.json").read_text())


def run(*, root: Path, reference: Path, factory: Path, pin: str, vrl: Path, output: Path):
    from ..io.envmimo_reference import verify_reference
    from . import visionradioloc as pilot

    root, reference, factory, vrl = (
        p.resolve(strict=True) for p in (root, reference, factory, vrl)
    )
    output = pilot._outside(output, [root, reference, factory, vrl, Path(__file__).parents[2]])
    _, inventory = verify_reference(reference, root, factory, pin, full=False)
    selected = pilot._select(root, inventory)
    output = pilot._outside(output, [root / "assets" / s for s in selected])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as name:
        work = Path(name)
        with ExitStack() as stack:
            evidence = _inputs(root, vrl, selected, work, stack)
        result = _execute(work, vrl)
        if pilot._source(vrl) != evidence["consumer"]:
            raise ValueError("VRL reader source changed")
        result.update({
            "schema": "sionnasim_vrl_step_v1", "reference_sha256": pin, "pilot": evidence,
            "scope": "Two CPU links. Random ResUNet, spectral_conv_pyramid, global power, "
                     "F3/H1v2 and top-10 reranking. No checkpoint, PCA, CrX3 or accuracy claim.",
        })
        report = work / "result.json"
        report.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
        os.link(report, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "factory", "vrl", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    if __package__:
        main()
    else:
        # Private worker, launched in an isolated VRL interpreter from the temporary directory.
        _worker(Path(sys.argv[1]))
