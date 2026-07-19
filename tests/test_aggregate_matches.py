from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from roma_sfm.aggregate_matches import aggregate_and_save


def test_subpixel_aggregation_preserves_scores_and_h5_convention(tmp_path: Path):
    image0 = tmp_path / "query_0.png"
    image1 = tmp_path / "ref_0.png"
    pair_key = f"{image0} {image1}"
    raw = {
        pair_key: np.asarray(
            [
                [10.10, 20.20, 30.20, 40.10, 0.20],
                [10.90, 20.80, 30.80, 40.90, 0.80],
                [11.25, 21.50, 31.75, 41.25, 0.60],
            ],
            dtype=np.float64,
        )
    }
    keypoints_path = tmp_path / "keypoints.h5"
    matches_path = tmp_path / "matches.h5"
    keypoint_scores_path = tmp_path / "keypoint_scores.h5"
    match_scores_path = tmp_path / "match_scores.h5"

    aggregate_and_save(
        raw,
        [image0, image1],
        keypoints_path,
        matches_path,
        match_score_out=match_scores_path,
        keypoint_score_out=keypoint_scores_path,
        verbose=False,
    )

    expected_query_centroid = np.asarray(
        [
            (0.20 * 10.10 + 0.80 * 10.90) / 1.00,
            (0.20 * 20.20 + 0.80 * 20.80) / 1.00,
        ]
    )
    expected_ref_centroid = np.asarray(
        [
            (0.20 * 30.20 + 0.80 * 30.80) / 1.00,
            (0.20 * 40.10 + 0.80 * 40.90) / 1.00,
        ]
    )

    with h5py.File(keypoints_path, "r") as keypoints_h5:
        assert int(keypoints_h5.attrs["format_version"]) == 2
        assert keypoints_h5.attrs["coordinate_convention"] == "pixel_center_subpixel"
        assert float(keypoints_h5.attrs["colmap_coordinate_offset"]) == 0.0
        query_keypoints = keypoints_h5[image0.name][...]
        ref_keypoints = keypoints_h5[image1.name][...]

    # The twice-supported cell ranks first, and its actual float coordinate is
    # the confidence-weighted centroid rather than floor(xy) or floor(xy)+0.5.
    np.testing.assert_allclose(query_keypoints[0], expected_query_centroid, atol=1e-6)
    np.testing.assert_allclose(ref_keypoints[0], expected_ref_centroid, atol=1e-6)
    np.testing.assert_allclose(query_keypoints[1], [11.25, 21.50], atol=1e-6)
    np.testing.assert_allclose(ref_keypoints[1], [31.75, 41.25], atol=1e-6)

    h5_pair_key = f"{image0.name} {image1.name}"
    with h5py.File(matches_path, "r") as matches_h5, h5py.File(
        match_scores_path, "r"
    ) as scores_h5:
        matches = matches_h5[h5_pair_key][...]
        scores = scores_h5[h5_pair_key][...]

    # The duplicate feature edge is emitted exactly once with max confidence;
    # score i remains aligned to match column i.
    np.testing.assert_array_equal(matches, np.asarray([[0, 1], [0, 1]]))
    np.testing.assert_allclose(scores, [0.80, 0.60], atol=1e-7)
    assert matches.shape[1] == scores.shape[0]

    with h5py.File(keypoint_scores_path, "r") as keypoint_scores_h5:
        np.testing.assert_allclose(
            keypoint_scores_h5[image0.name][...], [0.80, 0.60], atol=1e-7
        )
        np.testing.assert_allclose(
            keypoint_scores_h5[image1.name][...], [0.80, 0.60], atol=1e-7
        )


def test_images_with_only_empty_pairs_still_have_aligned_h5_datasets(tmp_path: Path):
    image0 = tmp_path / "query_empty.png"
    image1 = tmp_path / "ref_empty.png"
    raw = {
        f"{image0} {image1}": np.empty((0, 5), dtype=np.float64),
    }
    keypoints_path = tmp_path / "keypoints.h5"
    matches_path = tmp_path / "matches.h5"
    keypoint_scores_path = tmp_path / "keypoint_scores.h5"
    match_scores_path = tmp_path / "match_scores.h5"

    aggregate_and_save(
        raw,
        [image0, image1],
        keypoints_path,
        matches_path,
        match_score_out=match_scores_path,
        keypoint_score_out=keypoint_scores_path,
        verbose=False,
    )

    pair_key = f"{image0.name} {image1.name}"
    with h5py.File(keypoints_path, "r") as keypoints_h5, h5py.File(
        keypoint_scores_path, "r"
    ) as keypoint_scores_h5, h5py.File(matches_path, "r") as matches_h5, h5py.File(
        match_scores_path, "r"
    ) as match_scores_h5:
        assert set(keypoints_h5.keys()) == {image0.name, image1.name}
        assert set(keypoint_scores_h5.keys()) == {image0.name, image1.name}
        assert keypoints_h5[image0.name].shape == (0, 2)
        assert keypoints_h5[image1.name].shape == (0, 2)
        assert keypoint_scores_h5[image0.name].shape == (0,)
        assert keypoint_scores_h5[image1.name].shape == (0,)
        assert matches_h5[pair_key].shape == (2, 0)
        assert match_scores_h5[pair_key].shape == (0,)
