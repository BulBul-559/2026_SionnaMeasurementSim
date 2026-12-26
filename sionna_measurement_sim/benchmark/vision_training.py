"""One-process CPU or single-lease CUDA training for the VRL loader comparison.

Run inside the trusted VRL interpreter in an isolated benchmark worker. The
worker owns the process-wide PyTorch determinism settings for its lifetime.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from .vision_step import _FIELDS, _LIMIT, _LR, _SEED, _TRAINER, _hash, _make_model


@contextmanager
def _local_only():
    """Block downloads and checkpoint loading during import and random initialization."""
    with ExitStack() as stack:
        for name in (
            "socket.create_connection", "socket.socket.connect", "socket.getaddrinfo",
            "torch.load", "torch.hub.load_state_dict_from_url", "torch.hub.download_url_to_file",
        ):
            stack.enter_context(patch(name, side_effect=RuntimeError(f"{name} disabled")))
        yield


def _load(vrl: Path):
    scripts = vrl / "scripts"
    src = vrl / "src"
    sys.path[:0] = [str(src), str(scripts)]
    try:
        with _local_only():
            trainer = importlib.import_module(_TRAINER)
    finally:
        del sys.path[:2]
    source = Path(trainer.__file__).resolve(strict=True)
    if source != scripts / f"{_TRAINER}.py":
        raise ValueError("wrong training entry point")
    return trainer, hashlib.sha256(source.read_bytes()).hexdigest()


def _source_digest(vrl):
    files = {}
    for name, module in tuple(sys.modules.items()):
        package = name.split(".")[0]
        if package in {"vision_radio_loc", "vision_encoder", "csi_encoder"}:
            source = Path(module.__file__).resolve(strict=True)
            if not source.is_relative_to(vrl / "src" / package):
                raise ValueError(f"unexpected VRL import: {source}")
            files[str(source.relative_to(vrl))] = hashlib.sha256(source.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _size(batch):
    """Metadata checks only. No reduction or conversion of payload tensors here."""
    for key in _FIELDS:
        t = batch.get(key)
        dtype = torch.bool if key == "valid_pixel_mask" else torch.float32
        if (not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != dtype
                or t.requires_grad):
            raise ValueError(f"expected detached CPU {dtype} tensor: {key}")
    image = batch["image"]
    if (image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 1
            or batch["valid_pixel_mask"].shape != image.shape):
        raise ValueError("expected matching image and mask [B,1,H,W]")
    n, _, h, w = image.shape
    if max(h, w) > _LIMIT or h % 32 or w % 32 or (h // 16) * (w // 16) < 10:
        raise ValueError("invalid padded image dimensions or fewer than 10 candidate slots")
    for key, tail in (("csi_input", (2, 32, 768)), ("meter_per_pixel", ()),
                      ("csi_power_db", ()), ("target_xy_m", (2,)), ("bs_xy_m", (2,))):
        if batch[key].shape != (n, *tail):
            raise ValueError(f"invalid shape: {key}")
    return n


def _loss(trainer, model, batch):
    """Same VRL calls as vision_step, without retaining or copying diagnostics."""
    embedding, tokens, features = trainer.encode_train_features(
        batch=batch, csi_forward=model["csi"], vision_forward=model["vision"],
        csi_token_source="global", candidate_strategy="vision_token", soft_label_sigma_m=0.75,
    )
    embedding, tokens = trainer.fuse_csi_power_by_target(
        csi_embedding=embedding, csi_tokens=tokens, batch=batch,
        power_fusion=model["power"], power_key="csi_power_db", power_target="global",
    )
    loss, _ = trainer.compute_loss_and_metrics(
        matcher=model["matcher"], reranker=model["reranker"], batch=batch,
        csi_embedding=embedding, csi_tokens=tokens, candidate_features=features,
        topk=10, offset_weight=0.2, rerank_weight=1.0, rerank_primary_weight=1.0,
        rerank_mixture_nll_weight=0.0, rerank_mixture_sigma_m=1.0,
        rerank_mixture_offset_gradient=True,
    )
    return loss


def _event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


class Engine:
    """Reusable model. Call reset before each path, step per batch, then finish."""

    def __init__(self, vrl: Path, device: str):
        if device not in ("cpu", "cuda:0"):
            raise ValueError("expected cpu or cuda:0")
        self.device = torch.device(device)
        self._cuda = self.device.type == "cuda"
        if self._cuda:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            if torch.cuda.device_count() != 1:
                raise RuntimeError("expected one visible leased GPU")
            torch.backends.cudnn.benchmark = False
        self._vrl = Path(vrl).resolve(strict=True)
        self._trainer, self._trainer_sha = _load(self._vrl)
        self._seed = None
        self._active = False

    def synchronize(self) -> None:
        if self._cuda:
            torch.cuda.synchronize(self.device)

    def reset(self, seed: int = _SEED) -> None:
        """Restore the initial CPU snapshot and discard any previous pass or warmup."""
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected nonnegative signed 64-bit seed")
        self._active = False
        self.synchronize()
        torch.use_deterministic_algorithms(True)
        torch.random.default_generator.manual_seed(seed)
        if self._cuda:
            torch.cuda.manual_seed(seed)
        if self._seed != seed:
            with _local_only():
                model = _make_model(self._trainer)
            self._source_sha = _source_digest(self._vrl)
            self._initial = deepcopy(model.state_dict())
            self._initial_sha = _hash(self._initial)
            self._model = model.to(self.device)
            self._seed = seed
        else:
            self._model.load_state_dict(self._initial, strict=True)
        self._model.train()
        self._opt = torch.optim.SGD(self._model.parameters(), lr=_LR, foreach=False)
        self._opt.zero_grad(set_to_none=True)
        # Ensure identical random state even when model construction was skipped.
        torch.random.default_generator.manual_seed(seed)
        self._losses = []
        self._timings = []
        self._samples = 0
        self._input_bytes = 0
        self.synchronize()
        self._active = True

    def step(self, batch: dict) -> None:
        """Run on the current stream. Store only detached scalar losses and timers."""
        if not self._active:
            raise RuntimeError("reset required before training")
        if not self._losses:
            self._start = time.perf_counter_ns()
        # A partial/failed step cannot subsequently be published as a shorter pass.
        self._active = False
        n = _size(batch)
        self._input_bytes += sum(batch[k].numel() * batch[k].element_size() for k in _FIELDS)
        if self._cuda:
            begin = _event()
            inputs = {key: batch[key].to(self.device, non_blocking=True) for key in _FIELDS}
            ready = _event()
        else:
            inputs = {key: batch[key] for key in _FIELDS}
            begin = ready = time.perf_counter_ns()
        self._opt.zero_grad(set_to_none=True)
        loss = _loss(self._trainer, self._model, inputs)
        loss.backward()
        self._opt.step()
        end = _event() if self._cuda else time.perf_counter_ns()
        self._timings.append((begin, ready, end))
        self._losses.append(loss.detach())
        self._samples += n
        self._active = True

    def finish(self) -> dict:
        """Synchronize once, stop the clock, then copy and verify endpoint evidence."""
        if not self._active or not self._losses:
            raise RuntimeError("finish requires an active nonempty pass")
        self._active = False
        sync_start = time.perf_counter_ns()
        self.synchronize()
        stop = time.perf_counter_ns()
        if self._cuda:
            h2d = [a.elapsed_time(b) for a, b, _ in self._timings]
            train = [b.elapsed_time(c) for _, b, c in self._timings]
        else:
            h2d = [0.0] * len(self._timings)
            train = [(c - b) / 1e6 for _, b, c in self._timings]
        losses = torch.stack(self._losses).cpu()
        final = {k: t.cpu() for k, t in self._model.state_dict().items()}
        if (not torch.isfinite(losses).all()
                or not all(torch.isfinite(x).all() for x in final.values())):
            raise ValueError("non-finite training loss or final model")
        final_sha = _hash(final)
        if self._initial_sha == final_sha:
            raise ValueError("no parameter update")
        return {
            "device": str(self.device), "seed": self._seed, "lr": _LR,
            "steps": len(self._losses), "samples": self._samples, "input_bytes": self._input_bytes,
            "losses": losses.tolist(), "initial_sha256": self._initial_sha,
            "final_sha256": final_sha, "trainer_sha256": self._trainer_sha,
            "vrl_source_sha256": self._source_sha, "h2d_ms": h2d, "train_ms": train,
            "h2d_total_ms": sum(h2d), "train_total_ms": sum(train),
            "wall_ms": (stop - self._start) / 1e6, "sync_ms": (stop - sync_start) / 1e6,
            "clock": "cuda_event" if self._cuda else "perf_counter_ns",
            "timing_scope": "First step entry to final sync. Excludes first batch loading and "
                            "final hashes. VRL mask checks can synchronize the GPU implicitly.",
        }
