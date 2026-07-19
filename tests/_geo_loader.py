from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


def _package(name: str, path: Path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_geo_anchor_module(dfsfm_root: Path):
    """Load geo_anchor without executing DetectorFreeSfM's optional stack."""

    existing = sys.modules.get("src.sfm_runner.geo_anchor")
    if existing is not None:
        return existing

    dfsfm_root = Path(dfsfm_root).resolve()
    geo_path = dfsfm_root / "src" / "sfm_runner" / "geo_anchor.py"
    model_path = dfsfm_root / "src" / "utils" / "colmap" / "read_write_model.py"
    if not geo_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f"DetectorFreeSfM runtime not found at {dfsfm_root}")

    _package("src", dfsfm_root / "src")
    _package("src.utils", dfsfm_root / "src" / "utils")
    _package("src.utils.colmap", dfsfm_root / "src" / "utils" / "colmap")
    _load_module("src.utils.colmap.read_write_model", model_path)
    _package("src.sfm_runner", dfsfm_root / "src" / "sfm_runner")
    return _load_module("src.sfm_runner.geo_anchor", geo_path)
