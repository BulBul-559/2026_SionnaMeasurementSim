"""Content-based producer provenance, including uncommitted code used in a run."""

from __future__ import annotations

import ast
import hashlib
import platform
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.util import resolve_name
from pathlib import Path

_PACKAGE = __package__.split(".")[0]
# A dynamic RT adapter need not appear in the static import graph.
_TRUTH_ENTRIES = ("app/simulate.py", "app/truth_*.py", "adapters/sionna_rt/**/*.py")

# A parent package is loaded on every submodule import. Keep the initializer itself,
# but avoid traversing these known, unused convenience exports unless the package is
# explicitly imported. New imports are followed by default.
_REEXPORTS = {
    "domain/__init__.py": {"domain/array.py", "domain/observation.py", "domain/results.py"},
    "postprocess/__init__.py": {
        "postprocess/cfr_scene_dataset.py",
        "postprocess/rt_label_scene_dataset.py",
    },
    "visualization/__init__.py": {"visualization/report.py"},
}


@lru_cache(maxsize=128)
def _imports(code: bytes, relative: Path) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Parse all scopes without importing RT. Cache by bytes, never path or mtime."""
    dependencies = []
    package = ".".join((_PACKAGE, *relative.parent.parts))
    tree = ast.parse(code, filename=str(relative))
    observation_only = {
        "io/stage_store.py": "_validate_parent",
        "io/stage_contract.py": "_validate_obs",
    }.get(relative.as_posix())
    if observation_only:
        # These lazy checks only run for observations. The shared file is
        # still hashed in full. A second import anywhere else remains visible.
        tree.body = [
            node
            for node in tree.body
            if not (isinstance(node, ast.FunctionDef) and node.name == observation_only)
        ]
    dynamic = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            dependencies.extend((alias.name, ()) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = resolve_name("." * node.level + (node.module or ""), package)
            dependencies.append((name, tuple(alias.name for alias in node.names)))
            if name == "importlib":
                dynamic.update(
                    a.asname for a in node.names if a.name == "import_module" and a.asname
                )
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if (isinstance(fn, ast.Name) and fn.id in dynamic) or (
            isinstance(fn, ast.Attribute) and fn.attr == "import_module"
        ):
            arg = node.args[0] if node.args else None
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                raise ValueError("truth producer requires a statically identifiable module name")
            anchor = package
            if arg.value.startswith("."):
                target = (
                    node.args[1]
                    if len(node.args) > 1
                    else next((kw.value for kw in node.keywords if kw.arg == "package"), None)
                )
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    anchor = target.value
                elif not (isinstance(target, ast.Name) and target.id == "__package__"):
                    raise ValueError("relative truth import requires an explicit package")
            dependencies.append((resolve_name(arg.value, anchor), ()))
    return tuple(
        (name, members)
        for name, members in dependencies
        if name == _PACKAGE or name.startswith(_PACKAGE + ".")
    )


def _module(root: Path, parts: tuple[str, ...]) -> Path:
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"invalid local module name: {parts}")
    path = root.joinpath(*parts)
    init = path / "__init__.py"
    return init if init.is_file() else path.with_suffix(".py")


def _truth_sources(root: Path) -> dict[Path, bytes]:
    """Trace direct, indirect and deferred local imports, including package initializers."""
    sources = {}
    pending = [(p, False) for pattern in _TRUTH_ENTRIES for p in root.glob(pattern)]
    if not pending:
        raise FileNotFoundError(f"missing truth producer sources in {root}")
    visited = set()
    while pending:
        path, implicit = pending.pop()
        if (path, implicit) in visited:
            continue
        visited.add((path, implicit))
        if path not in sources:
            sources[path] = path.read_bytes()
        relative = path.relative_to(root)
        for parent in relative.parents:
            init = root / parent / "__init__.py"
            if init != path and init.is_file():
                pending.append((init, True))

        skip = _REEXPORTS.get(relative.as_posix(), ()) if implicit else ()
        for name, members in _imports(sources[path], relative):
            parts = tuple(name.split(".")[1:])
            base = _module(root, parts)
            targets = [base]
            if base.name == "__init__.py":
                for member in members:
                    if member != "*":
                        child = _module(root, (*parts, member))
                        if child.is_file():
                            targets.append(child)
            for target in targets:
                if target != path and target.relative_to(root).as_posix() not in skip:
                    pending.append((target, False))
    return sources


def _sources(root: Path, stage: str) -> dict[Path, bytes]:
    if stage == "truth":
        return _truth_sources(root)
    shared = ["domain", "config", "io/stage_*.py", "io/h5_access.py", "io/manifest.py", "runtime"]
    scopes = {
        "obs": [
            "app/observe.py",
            "io/channel_source.py",
            "io/observation_replay.py",
            "io/observation_stream.py",
            "io/observation_checkpoint.py",
            "phy",
        ],
        "evaluation": ["app/evaluate.py", "io/channel_source.py", "postprocess/paired_report.py"],
    }
    sources = set()
    for pattern in shared + scopes[stage]:
        for path in root.glob(pattern):
            if path.is_dir():
                sources.update(path.rglob("*.py"))
            else:
                sources.add(path)
    return {path: path.read_bytes() for path in sources}


def producer(stage: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    sources = _sources(root, stage)
    digest = hashlib.sha256()
    for path, code in sorted(sources.items()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\x00")
        digest.update(hashlib.sha256(code).digest())
    versions = {"python": platform.python_version()}
    for library in (
        "sionna-measurement-sim",
        "numpy",
        "h5py",
        "pydantic",
        "sionna",
        "sionna-rt",
        "mitsuba",
        "drjit",
        "torch",
        *(("pyyaml",) if stage == "truth" else ()),
    ):
        try:
            versions[library] = version(library)
        except PackageNotFoundError:
            versions[library] = None
    return {"source_sha256": digest.hexdigest(), "source_scope": stage, "versions": versions}
