"""Cohort-local split checks using only source digests recorded by the producer."""

from __future__ import annotations

import posixpath

from sionna_measurement_sim.io.stage_store import digest


def _asset_key(inputs: dict[str, str], declared: str) -> str:
    """Match the producer's path, never paths or symlinks on the reader's host."""
    path = posixpath.normpath(declared)
    if path in inputs:
        return path
    # scene_input_digests uses resolved absolute paths. A spec may instead
    # contain a cwd-relative name or a path under a symlinked directory.
    # Require a unique suffix, starting with the most specific spelling.
    tail = path.lstrip("/")
    while tail:
        matches = [key for key in inputs if key.endswith("/" + tail)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            break
        tail = tail.partition("/")[2]
    raise ValueError(f"ambiguous or missing cross-split source path: {declared}")


def _geometry(inputs: dict[str, str], config: dict) -> str | None:
    """Identify a native XML and its dependencies independently of station labels."""
    scene = config.get("scene_file")
    label = config.get("label_file")
    if (
        not scene
        or not label
        or len(inputs) < 2
        or not any(k.lower().endswith(".xml") for k in inputs)
    ):
        # 4115 import records hashes of archives and a YAML configuration.
        # Other external producers may provide opaque asset names only.
        return None
    root = _asset_key(inputs, scene)
    points = _asset_key(inputs, label)
    if root == points:
        raise ValueError("scene and label cannot share a cross-split input")
    # Preserve which file occupies each dependency slot. A common scene.xml
    # template does not identify a room when its mesh files differ.
    base = posixpath.dirname(root)
    members = sorted(
        (posixpath.relpath(key, base), sha)
        for key, sha in inputs.items()
        if key not in {root, points}
    )
    return digest([inputs[root], members])


class SplitIdentity:
    """Enforce one split per source within the full plan, including relocated copies."""

    def __init__(self, scenes):
        self._multi = len({scene.split for scene in scenes}) > 1
        self._splits: dict[tuple[str, str], str] = {}

    def check(self, item, inputs: dict[str, str] | None, config: dict) -> None:
        if not self._multi:
            return
        if not inputs:
            raise ValueError("cannot establish cross-split source identity")
        keys = [("source assets", digest(sorted(inputs.values())))]
        geometry = _geometry(inputs, config)
        if geometry is not None:
            keys.append(("scene geometry", geometry))
        for key in keys:
            if self._splits.setdefault(key, item.split) != item.split:
                raise ValueError(f"cross-split copy of {key[0]}: {item.scene_id}")

    def check_recipe(self, item, recipe: dict) -> None:
        self.check(item, recipe.get("inputs"), recipe.get("spec", {}).get("input", {}))
