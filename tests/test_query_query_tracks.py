from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np


def test_query_query_matches_propagate_one_multiframe_track(
    tmp_path: Path, geo_anchor_module
):
    geo = geo_anchor_module
    camera = geo.Camera(
        id=1,
        model="PINHOLE",
        width=100,
        height=100,
        params=np.asarray([100.0, 100.0, 50.0, 50.0]),
    )
    query_names = [f"q{index}.png" for index in range(7)]
    names = ["r0.png", "r1.png", *query_names]
    images = {
        image_id: geo.Image(
            id=image_id,
            qvec=np.asarray([1.0, 0.0, 0.0, 0.0]),
            tvec=np.zeros(3),
            camera_id=1,
            name=name,
            xys=np.zeros((0, 2), dtype=float),
            point3D_ids=np.empty(0, dtype=np.int64),
        )
        for image_id, name in enumerate(names, start=1)
    }
    references = {"r0.png", "r1.png"}

    def backproject_batch(_name, xys, _camera):
        xys = np.asarray(xys, dtype=float)
        xyz = np.column_stack(
            [
                (xys[:, 0] - 50.0) / 100.0 * 10.0,
                (xys[:, 1] - 50.0) / 100.0 * 10.0,
                np.full(len(xys), 10.0),
            ]
        )
        return xyz, np.ones(len(xys), dtype=bool)

    scene = SimpleNamespace(
        is_reference=lambda name: Path(name).name in references,
        backproject_reference_observations=backproject_batch,
        reference_transforms_local={name: np.eye(4) for name in references},
        link_min_ref_observations=2,
        link_max_ref_observations=8,
        max_multi_ref_anchor_dist=2.0,
        min_multi_ref_anchor_dist=0.1,
        adaptive_anchor_dist=True,
        anchor_pixel_tolerance=1.5,
        anchor_relative_depth_tolerance=0.001,
        anchor_fusion_max_nfev=5,
        anchor_uncertainty_floor_m=0.02,
        anchor_min_ba_weight=0.05,
        link_use_prior_reproj_filter=False,
        link_max_reproj_px=5.0,
        link_max_tracks_per_query=0,
        link_grid_rows=2,
        link_grid_cols=2,
        link_query_query=True,
        link_query_query_min_confidence=0.1,
        link_max_query_observations=16,
        fast_compact_observations=True,
    )

    features_path = tmp_path / "keypoints.h5"
    matches_path = tmp_path / "matches.h5"
    scores_path = tmp_path / "match_scores.h5"
    with h5py.File(features_path, "w") as h5:
        h5.attrs["colmap_coordinate_offset"] = 0.0
        for name in names:
            h5.create_dataset(name, data=np.asarray([[50.0, 50.0]], dtype=np.float32))
    # Put the only metric-anchored query at the lexical tail.  The previous
    # fixed four-pass implementation stopped before reaching q0; priority-BFS
    # must propagate the complete chain regardless of pair direction/order.
    pair_names = ["r0.png q6.png", "r1.png q6.png"] + [
        f"q{index}.png q{index + 1}.png" for index in range(6)
    ]
    with h5py.File(matches_path, "w") as h5, h5py.File(scores_path, "w") as scores_h5:
        for pair_name in pair_names:
            h5.create_dataset(pair_name, data=np.asarray([[0], [0]], dtype=np.int64))
            scores_h5.create_dataset(pair_name, data=np.asarray([0.9], dtype=np.float32))

    model_dir = tmp_path / "colmap_coarse" / "0"
    model_dir.mkdir(parents=True)
    geo.write_model({1: camera}, images, {}, model_dir, ext=".bin")
    linked, conflicts = geo.link_query_observations_from_matches(
        model_dir,
        scene,
        matches_path,
        features_path=features_path,
        match_scores_path=scores_path,
    )

    assert linked == 7
    assert conflicts == 0
    _, output_images, points = geo.read_model(model_dir, ext=".bin")
    assert len(points) == 1
    point = points[1]
    assert set(map(int, point.image_ids)) == set(range(1, 10))
    assert len(point.image_ids) == len(set(map(int, point.image_ids)))
    for image_id in range(1, 10):
        np.testing.assert_array_equal(output_images[image_id].point3D_ids, [1])

    quality_path = model_dir.parent / "geo_anchor_stats.h5"
    with h5py.File(quality_path, "r") as quality_h5:
        np.testing.assert_array_equal(quality_h5["point3D_id"][...], [1])
        np.testing.assert_array_equal(quality_h5["n_refs"][...], [2])
        np.testing.assert_array_equal(quality_h5["n_queries"][...], [7])
        np.testing.assert_allclose(quality_h5["confidence"][...], [0.9], atol=1e-6)
        np.testing.assert_allclose(
            quality_h5["query_confidence"][...], [0.9], atol=1e-6
        )
        # Confidence reaches the actual BA weight, which can be reduced further
        # by conditional covariance (these synthetic refs share one pose and
        # are intentionally weak geometry).
        ba_weight = float(quality_h5["ba_weight"][0])
        assert scene.anchor_min_ba_weight <= ba_weight < 0.9

    weight_fields = (model_dir.parent / "point3D_weights.txt").read_text().split()
    assert weight_fields[0] == "1"
    assert 0.0 < float(weight_fields[1]) <= 1.0
