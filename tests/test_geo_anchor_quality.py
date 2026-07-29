from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def _camera(geo, focal=1000.0):
    return geo.Camera(
        id=1,
        model="PINHOLE",
        width=100,
        height=100,
        params=np.asarray([focal, focal, 50.0, 50.0], dtype=float),
    )


def _fusion_scene(**overrides):
    values = dict(
        reference_transforms_local={"r0.png": np.eye(4), "r1.png": np.eye(4)},
        adaptive_anchor_dist=True,
        min_multi_ref_anchor_dist=0.1,
        max_multi_ref_anchor_dist=2.0,
        anchor_pixel_tolerance=1.5,
        anchor_relative_depth_tolerance=0.001,
        anchor_fusion_max_nfev=5,
        anchor_uncertainty_floor_m=0.02,
        anchor_min_ba_weight=0.05,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_old_and_new_keypoint_coordinate_offsets(tmp_path: Path, geo_anchor_module):
    geo = geo_anchor_module
    legacy_path = tmp_path / "legacy.h5"
    modern_path = tmp_path / "modern.h5"
    xy = np.asarray([[10.25, 20.75]], dtype=np.float32)

    with h5py.File(legacy_path, "w") as h5:
        h5.create_dataset("image.png", data=xy)
    with h5py.File(modern_path, "w") as h5:
        h5.attrs["colmap_coordinate_offset"] = 0.0
        h5.create_dataset("image.png", data=xy)

    with h5py.File(legacy_path, "r") as h5:
        np.testing.assert_allclose(
            geo._read_feature_keypoints(h5, "image.png"), xy + 0.5
        )
    with h5py.File(modern_path, "r") as h5:
        np.testing.assert_allclose(geo._read_feature_keypoints(h5, "image.png"), xy)


def test_adaptive_anchor_radius_clamps_to_configured_range(geo_anchor_module):
    geo = geo_anchor_module
    scene = _fusion_scene()
    camera = _camera(geo, focal=1000.0)

    def observation(depth):
        return geo._RefAnchorObservation(
            image_id=1,
            point2D_idx=0,
            image_name="r0.png",
            xy=np.asarray([50.0, 50.0]),
            camera=camera,
            xyz=np.asarray([0.0, 0.0, depth]),
            confidence=1.0,
        )

    assert geo._anchor_observation_radius(scene, observation(10.0)) == 0.1
    expected = np.sqrt(1.5**2 + 1.0**2)
    assert np.isclose(geo._anchor_observation_radius(scene, observation(1000.0)), expected)
    assert geo._anchor_observation_radius(scene, observation(5000.0)) == 2.0


def test_adaptive_threshold_uses_strict_first_schedule(geo_anchor_module):
    geo = geo_anchor_module
    scene = _fusion_scene(anchor_adaptive_growth=2.0)
    camera = _camera(geo, focal=100.0)
    observations = [
        geo._RefAnchorObservation(
            image_id=image_id,
            point2D_idx=0,
            image_name=image_name,
            xy=np.asarray([50.0 + 100.0 * x / 10.0, 50.0]),
            camera=camera,
            xyz=np.asarray([x, 0.0, 10.0]),
            confidence=1.0,
        )
        for image_id, image_name, x in (
            (1, "r0.png", 0.0),
            (2, "r1.png", 0.30),
        )
    ]

    np.testing.assert_allclose(
        geo._anchor_threshold_schedule(scene), [0.1, 0.2, 0.4, 0.8, 1.6, 2.0]
    )
    # Each anchor is 0.15 m from the equally weighted center, so 0.1 fails
    # and the first accepted stage is 0.2 m.
    assert np.isclose(geo._effective_anchor_distance(scene, observations), 0.2)


def test_two_reference_fusion_is_not_an_endpoint_and_covariance_is_psd(
    geo_anchor_module,
):
    geo = geo_anchor_module
    scene = _fusion_scene()
    camera = _camera(geo, focal=100.0)
    observations = [
        geo._RefAnchorObservation(
            image_id=1,
            point2D_idx=0,
            image_name="r0.png",
            xy=np.asarray([50.0, 50.0]),
            camera=camera,
            xyz=np.asarray([0.0, 0.0, 10.0]),
            confidence=1.0,
        ),
        geo._RefAnchorObservation(
            image_id=2,
            point2D_idx=0,
            image_name="r1.png",
            xy=np.asarray([55.0, 50.0]),
            camera=camera,
            xyz=np.asarray([0.5, 0.0, 10.0]),
            confidence=0.25,
        ),
    ]

    result = geo._fuse_depth_anchor(scene, observations)
    xyz = np.asarray(result["xyz"])
    covariance = np.asarray(result["covariance"])

    assert 0.0 < xyz[0] < 0.5
    assert np.isfinite(xyz).all()
    assert np.isfinite(covariance).all()
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-10)
    assert np.linalg.eigvalsh(covariance).min() >= scene.anchor_uncertainty_floor_m**2 - 1e-10
    assert result["n_refs"] == 2
    assert scene.anchor_min_ba_weight <= result["ba_weight"] <= 1.0


def test_normalized_pose_uses_local_xyz_and_xyz_euler(geo_anchor_module):
    geo = geo_anchor_module
    scene = geo.GeoAnchorScene.__new__(geo.GeoAnchorScene)
    scene.coordinate_system = "normalized"
    scene.origin = np.asarray([1.0, 2.0, 3.0])
    pose = np.asarray([5.0, 7.0, 11.0, 4.0, -12.0, 35.0])

    transform = scene.pose_to_local_transform(pose)
    np.testing.assert_allclose(transform[:3, 3], pose[:3] - scene.origin)
    np.testing.assert_allclose(
        transform[:3, :3],
        Rotation.from_euler("xyz", pose[3:6], degrees=True).as_matrix(),
    )
    np.testing.assert_allclose(scene._pose_to_local_transform(pose), transform)

    qvec, tvec = geo.c2w_to_colmap(transform)
    np.testing.assert_allclose(geo.colmap_to_c2w(qvec, tvec), transform, atol=1e-12)


def test_reference_brightness_mask_rejects_positive_background_depth(
    tmp_path: Path, geo_anchor_module
):
    geo = geo_anchor_module
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    image[2:] = 30
    assert cv2.imwrite(str(image_dir / "ref.png"), image)

    scene = geo.GeoAnchorScene.__new__(geo.GeoAnchorScene)
    scene.image_dir = str(image_dir)
    scene.min_depth = 0.1
    scene.max_depth = None
    scene.depth_qc_min_brightness = 10.0
    scene._depth_valid_mask_cache = {}
    scene._reference_brightness_cache = {}
    depth = np.ones((4, 5), dtype=np.float32)

    valid = scene._load_depth_valid_mask_cached("ref.png", depth)
    assert not valid[:2].any()
    assert valid[2:].all()
