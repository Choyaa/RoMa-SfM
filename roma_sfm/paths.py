from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _resolve_source_root(value: Path | str) -> Path:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not expanded.is_absolute():
        expanded = REPOSITORY_ROOT / expanded
    return expanded.resolve()


def load_config(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def ensure_romav2_on_path(romav2_root: Path | str) -> Path:
    """Legacy helper kept for older configs; prefer ensure_gim_on_path."""
    root = _resolve_source_root(romav2_root)
    src = root / "src"
    if not (src / "romav2").is_dir():
        raise FileNotFoundError(f"RoMaV2 package not found under {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return root


def ensure_gim_on_path(gim_root: Path | str) -> Path:
    """Add GIM repo root so `networks.roma` / `tools` import like demo.py."""
    root = _resolve_source_root(gim_root)
    if not (root / "networks" / "roma" / "roma.py").is_file():
        raise FileNotFoundError(f"GIM RoMa package not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def resolve_path(value: Path | str) -> Path:
    return _resolve_source_root(value)


def ensure_dfsfm_on_path(dfsfm_root: Path | str) -> Path:
    """DetectorFreeSfM imports as `src.*` from its repo root."""
    root = _resolve_source_root(dfsfm_root)
    if not (root / "src" / "sfm_runner" / "geo_anchor.py").is_file():
        raise FileNotFoundError(f"DetectorFreeSfM geo_anchor not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
