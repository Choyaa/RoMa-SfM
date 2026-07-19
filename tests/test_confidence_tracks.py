from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np


ROMA_ROOT = Path(__file__).resolve().parents[1]
DETECTORFREE_ROOT = ROMA_ROOT / "third_party" / "DetectorFreeSfM"
sys.path.insert(0, str(ROMA_ROOT))
sys.path.insert(0, str(DETECTORFREE_ROOT))

from tests._geo_loader import load_geo_anchor_module  # noqa: E402
from roma_sfm.aggregate_matches import aggregate_and_save  # noqa: E402
from roma_sfm.prepare_scene import add_bounded_query_pairs, read_pairs  # noqa: E402
from third_party.Hierarchical_Localization.hloc.utils.io import (  # noqa: E402
    get_keypoint_coordinate_offset,
)

geo_anchor = load_geo_anchor_module(DETECTORFREE_ROOT)
Camera = geo_anchor.Camera
Image = geo_anchor.Image
read_model = geo_anchor.read_model
write_model = geo_anchor.write_model


class AggregateV2Test(unittest.TestCase):
    def test_subpixel_centroid_and_scores_stay_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image0 = root / "a.png"
            image1 = root / "b.png"
            key = f"{image0} {image1}"
            raw = {
                key: np.asarray(
                    [
                        [10.2, 20.2, 30.1, 40.1, 0.2],
                        [10.8, 20.6, 30.7, 40.5, 0.9],
                    ],
                    dtype=np.float64,
                )
            }
            aggregate_and_save(
                raw,
                [image0, image1],
                root / "keypoints.h5",
                root / "matches.h5",
                match_score_out=root / "match_scores.h5",
                keypoint_score_out=root / "keypoint_scores.h5",
                verbose=False,
            )
            with h5py.File(root / "keypoints.h5", "r") as hfile:
                self.assertEqual(int(hfile.attrs["format_version"]), 2)
                self.assertEqual(float(hfile.attrs["colmap_coordinate_offset"]), 0.0)
                expected = (0.2 * np.array([10.2, 20.2]) + 0.9 * np.array([10.8, 20.6])) / 1.1
                np.testing.assert_allclose(hfile["a.png"][0], expected, atol=1e-6)
            with h5py.File(root / "matches.h5", "r") as match_hfile, h5py.File(
                root / "match_scores.h5", "r"
            ) as score_hfile:
                pair_key = "a.png b.png"
                self.assertEqual(match_hfile[pair_key].shape, (2, 1))
                np.testing.assert_allclose(score_hfile[pair_key][...], [0.9])
            with h5py.File(root / "keypoint_scores.h5", "r") as hfile:
                np.testing.assert_allclose(hfile["a.png"][...], [0.9])

    def test_coordinate_metadata_preserves_legacy_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.h5"
            with h5py.File(path, "w") as hfile:
                hfile.create_dataset("legacy", data=np.asarray([[1.0, 2.0]]))
            with h5py.File(path, "r") as hfile:
                np.testing.assert_allclose(
                    geo_anchor._read_feature_keypoints(hfile, "legacy"), [[1.5, 2.5]]
                )
            self.assertEqual(get_keypoint_coordinate_offset(path), 0.5)
            with h5py.File(path, "a") as hfile:
                hfile.attrs["colmap_coordinate_offset"] = 0.0
            with h5py.File(path, "r") as hfile:
                np.testing.assert_allclose(
                    geo_anchor._read_feature_keypoints(hfile, "legacy"), [[1.0, 2.0]]
                )
            self.assertEqual(get_keypoint_coordinate_offset(path), 0.0)

    def test_bounded_query_pair_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            images = scene / "images"
            images.mkdir()
            for name in ["ref.png", "query_0.png", "query_1.png", "query_2.png"]:
                (images / name).touch()
            (scene / "reference_images.txt").write_text("ref.png\n")
            (scene / "pairs.txt").write_text(
                "query_0.png ref.png\nquery_1.png ref.png\nquery_2.png ref.png\n"
            )
            self.assertEqual(add_bounded_query_pairs(scene, 2), 3)
            pairs = read_pairs(scene / "pairs.txt")
            query_pairs = [pair for pair in pairs if "ref.png" not in pair]
            self.assertEqual(len(query_pairs), 3)
            self.assertEqual(add_bounded_query_pairs(scene, 2), 0)


def _scene_defaults(**overrides):
    values = dict(
        max_multi_ref_anchor_dist=2.0,
        min_multi_ref_anchor_dist=0.1,
        adaptive_anchor_dist=True,
        anchor_adaptive_growth=2.0,
        anchor_pixel_tolerance=1.5,
        anchor_relative_depth_tolerance=0.001,
        anchor_uncertainty_floor_m=0.02,
        anchor_fusion_max_nfev=5,
        anchor_min_ba_weight=0.05,
        link_min_ref_observations=2,
        link_max_ref_observations=8,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FusionTest(unittest.TestCase):
    def test_adaptive_schedule_and_two_ref_fusion(self):
        camera = Camera(1, "PINHOLE", 640, 480, np.array([1000, 1000, 320, 240]))
        scene = _scene_defaults(
            reference_transforms_local={"r1.png": np.eye(4), "r2.png": np.eye(4)}
        )
        self.assertEqual(geo_anchor._anchor_threshold_schedule(scene), [0.1, 0.2, 0.4, 0.8, 1.6, 2.0])
        observations = [
            geo_anchor._RefAnchorObservation(
                1, 0, "r1.png", np.array([320.0, 240.0]), camera,
                np.array([0.0, 0.0, 10.0]), 0.9
            ),
            geo_anchor._RefAnchorObservation(
                2, 0, "r2.png", np.array([330.0, 240.0]), camera,
                np.array([0.1, 0.0, 10.0]), 0.8
            ),
        ]
        fusion = geo_anchor._fuse_depth_anchor(scene, observations)
        self.assertGreater(fusion["xyz"][0], 0.0)
        self.assertLess(fusion["xyz"][0], 0.1)
        self.assertAlmostEqual(fusion["threshold_m"], 0.1)
        self.assertTrue(np.isfinite(fusion["covariance"]).all())
        self.assertGreaterEqual(np.linalg.eigvalsh(fusion["covariance"]).min(), -1e-8)
        self.assertGreater(fusion["ba_weight"], 0.0)
        self.assertLessEqual(fusion["ba_weight"], 1.0)

        relaxed = [
            observations[0],
            geo_anchor._RefAnchorObservation(
                2, 0, "r2.png", np.array([350.0, 240.0]), camera,
                np.array([0.3, 0.0, 10.0]), 0.8
            ),
        ]
        relaxed_fusion = geo_anchor._fuse_depth_anchor(scene, relaxed)
        self.assertAlmostEqual(relaxed_fusion["threshold_m"], 0.2)
        self.assertLess(relaxed_fusion["ba_weight"], fusion["ba_weight"])


class QueryQueryTrackTest(unittest.TestCase):
    class Scene(SimpleNamespace):
        def is_reference(self, name):
            return Path(name).name in self.reference_names

        def backproject_reference_observations(self, name, xys, camera):
            name = Path(name).name
            z = np.full(len(xys), 10.0)
            fx, fy, cx, cy = camera.params[:4]
            xyz = np.column_stack(
                (z * (xys[:, 0] - cx) / fx, z * (xys[:, 1] - cy) / fy, z)
            )
            return xyz, np.ones(len(xys), dtype=bool)

    def test_query_query_match_propagates_a_multi_ref_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "colmap_coarse"
            model = parent / "0"
            model.mkdir(parents=True)
            camera = Camera(1, "PINHOLE", 640, 480, np.array([1000, 1000, 320, 240]))
            names = ["r1.png", "r2.png", "q1.png", "q2.png"]
            images = {
                image_id: Image(
                    id=image_id,
                    qvec=np.array([1.0, 0.0, 0.0, 0.0]),
                    tvec=np.zeros(3),
                    camera_id=1,
                    name=name,
                    xys=np.zeros((0, 2)),
                    point3D_ids=np.zeros((0,), dtype=np.int64),
                )
                for image_id, name in enumerate(names, start=1)
            }
            write_model({1: camera}, images, {}, model, ext=".bin")

            features = Path(tmp) / "keypoints.h5"
            with h5py.File(features, "w") as hfile:
                hfile.attrs["colmap_coordinate_offset"] = 0.0
                for name, xy in {
                    "r1.png": [320.0, 240.0],
                    "r2.png": [325.0, 240.0],
                    "q1.png": [322.0, 240.0],
                    "q2.png": [323.0, 240.0],
                }.items():
                    hfile.create_dataset(name, data=np.asarray([xy], dtype=np.float32))
            matches = Path(tmp) / "matches.h5"
            scores = Path(tmp) / "match_scores.h5"
            pair_data = {
                "q1.png r1.png": np.asarray([[0], [0]], dtype=np.int64),
                "q1.png r2.png": np.asarray([[0], [0]], dtype=np.int64),
                "q1.png q2.png": np.asarray([[0], [0]], dtype=np.int64),
            }
            with h5py.File(matches, "w") as match_hfile, h5py.File(
                scores, "w"
            ) as score_hfile:
                for key, value in pair_data.items():
                    match_hfile.create_dataset(key, data=value)
                    score_hfile.create_dataset(key, data=np.asarray([0.9], dtype=np.float32))

            scene = self.Scene(**vars(_scene_defaults()))
            scene.reference_names = {"r1.png", "r2.png"}
            scene.reference_transforms_local = {
                "r1.png": np.eye(4), "r2.png": np.eye(4)
            }
            scene.link_use_prior_reproj_filter = False
            scene.link_max_reproj_px = 5.0
            scene.link_query_query = True
            scene.link_query_query_min_confidence = 0.1
            scene.link_max_query_observations = 16
            scene.link_max_tracks_per_query = 100
            scene.link_grid_rows = 2
            scene.link_grid_cols = 2
            scene.fast_compact_observations = True

            linked, dropped = geo_anchor.link_query_observations_from_matches(
                model,
                scene,
                matches,
                features_path=features,
                match_scores_path=scores,
            )
            self.assertEqual(linked, 2)
            self.assertEqual(dropped, 0)
            _, linked_images, points = read_model(model, ext=".bin")
            self.assertEqual(len(points), 1)
            point = next(iter(points.values()))
            track_names = {
                Path(linked_images[int(image_id)].name).name
                for image_id in point.image_ids
            }
            self.assertEqual(track_names, set(names))
            with h5py.File(parent / "geo_anchor_stats.h5", "r") as hfile:
                self.assertEqual(int(hfile["n_refs"][0]), 2)
                self.assertEqual(int(hfile["n_queries"][0]), 2)
                self.assertIn("query_confidence", hfile)
            geo_anchor._validate_anchor_quality_artifacts(model, points)


if __name__ == "__main__":
    unittest.main()
