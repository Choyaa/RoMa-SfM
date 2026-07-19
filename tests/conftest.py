from __future__ import annotations

import os
from pathlib import Path

import pytest

from _geo_loader import load_geo_anchor_module


@pytest.fixture(scope="session")
def geo_anchor_module():
    """Load the minimal vendored geo-anchor runtime."""

    default_root = (
        Path(__file__).resolve().parents[1]
        / "third_party"
        / "DetectorFreeSfM"
    )
    dfsfm_root = Path(os.environ.get("DFSFM_ROOT", default_root)).resolve()
    if not (dfsfm_root / "src" / "sfm_runner" / "geo_anchor.py").is_file():
        pytest.skip(f"vendored DetectorFreeSfM runtime not found at {dfsfm_root}")
    return load_geo_anchor_module(dfsfm_root)
