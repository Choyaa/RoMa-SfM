from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from roma_sfm.pipeline import (
    _matching_manifest_payload,
    _validate_matching_bundle,
)


def test_manifest_fingerprints_same_named_image_changes(tmp_path: Path):
    image = tmp_path / "query.png"
    image.write_bytes(b"first")
    cfg = {
        "roma": {"setting": "mega1500", "num_matches": 2000},
        "matching": {"pair_mode": "hybrid", "query_neighbor_pairs": 2},
    }
    first = _matching_manifest_payload(
        cfg, [("query.png", "ref.png")], [image], "hybrid"
    )
    image.write_bytes(b"second-version")
    os.utime(image, None)
    second = _matching_manifest_payload(
        cfg, [("query.png", "ref.png")], [image], "hybrid"
    )
    assert first["image_hash"] != second["image_hash"]
    assert first["matcher_config_hash"] == second["matcher_config_hash"]


def test_strict_bundle_reports_missing_query_query_pair(tmp_path: Path):
    feature_path = tmp_path / "keypoints.h5"
    match_path = tmp_path / "matches.h5"
    keypoint_score_path = tmp_path / "keypoint_scores.h5"
    match_score_path = tmp_path / "match_scores.h5"
    names = ("query0.png", "query1.png", "ref.png")
    with h5py.File(feature_path, "w") as hfile, h5py.File(
        keypoint_score_path, "w"
    ) as score_hfile:
        hfile.attrs["format_version"] = 2
        hfile.attrs["colmap_coordinate_offset"] = 0.0
        for name in names:
            hfile.create_dataset(name, data=np.asarray([[1.25, 2.5]], dtype=np.float32))
            score_hfile.create_dataset(name, data=np.asarray([0.9], dtype=np.float32))
    with h5py.File(match_path, "w") as hfile, h5py.File(
        match_score_path, "w"
    ) as score_hfile:
        hfile.create_dataset(
            "query0.png ref.png", data=np.asarray([[0], [0]], dtype=np.int64)
        )
        score_hfile.create_dataset(
            "query0.png ref.png", data=np.asarray([0.9], dtype=np.float32)
        )

    pairs = [("query0.png", "ref.png"), ("query0.png", "query1.png")]
    with pytest.raises(ValueError, match="query-query matching is enabled"):
        _validate_matching_bundle(
            feature_path,
            match_path,
            keypoint_score_path,
            match_score_path,
            pairs,
            [tmp_path / name for name in names],
            expected_query_query_pairs={"query0.png query1.png"},
            require_confidence=True,
            require_schema_v2=True,
        )

    with h5py.File(match_path, "a") as hfile, h5py.File(
        match_score_path, "a"
    ) as score_hfile:
        hfile.create_dataset(
            "query0.png query1.png", data=np.asarray([[0], [0]], dtype=np.int64)
        )
        score_hfile.create_dataset(
            "query0.png query1.png", data=np.asarray([0.8], dtype=np.float32)
        )
    _validate_matching_bundle(
        feature_path,
        match_path,
        keypoint_score_path,
        match_score_path,
        pairs,
        [tmp_path / name for name in names],
        expected_query_query_pairs={"query0.png query1.png"},
        require_confidence=True,
        require_schema_v2=True,
    )
