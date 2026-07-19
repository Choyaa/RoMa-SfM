"""Aggregate pairwise RoMa matches into DetectorFreeSfM-compatible keypoints/matches.h5."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm


PAIR_SPLIT = " "


def _aggregate_subpixel_bins(
    coords: np.ndarray, scores: np.ndarray
) -> dict[tuple[int, int], tuple[np.ndarray, float, float]]:
    """Merge repeated observations without discarding their subpixel location.

    The integer cell remains the stable feature identity used to join the same
    image observation across independently matched pairs.  Unlike the legacy
    implementation, the stored keypoint is the confidence-weighted subpixel
    centroid rather than the lower integer corner of that cell.

    Returns ``cell -> (xy, max_confidence, accumulated_confidence)``.  The
    accumulated value preserves the old cross-pair support ranking, while the
    bounded max confidence is suitable for downstream weighting.
    """

    buckets: dict[tuple[int, int], list[float]] = {}
    for xy, score in zip(np.asarray(coords, dtype=float), np.asarray(scores, dtype=float)):
        if not np.isfinite(xy).all() or not np.isfinite(score):
            continue
        cell_xy = np.floor(xy).astype(np.int64)
        cell = (int(cell_xy[0]), int(cell_xy[1]))
        weight = max(float(score), 1e-6)
        if cell not in buckets:
            # weighted x/y sum, weight sum, max confidence
            buckets[cell] = [0.0, 0.0, 0.0, 0.0]
        state = buckets[cell]
        state[0] += weight * float(xy[0])
        state[1] += weight * float(xy[1])
        state[2] += weight
        state[3] = max(state[3], float(score))

    merged: dict[tuple[int, int], tuple[np.ndarray, float, float]] = {}
    for cell, (sum_x, sum_y, sum_weight, max_score) in buckets.items():
        merged[cell] = (
            np.asarray([sum_x / sum_weight, sum_y / sum_weight], dtype=np.float32),
            float(np.clip(max_score, 0.0, 1.0)),
            float(sum_weight),
        )
    return merged


def aggregate_and_save(
    raw_matches: dict[str, np.ndarray],
    image_paths: list[Path],
    feature_out: Path | str,
    match_out: Path | str,
    *,
    match_score_out: Path | str | None = None,
    keypoint_score_out: Path | str | None = None,
    verbose: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    raw_matches: key = 'abs0 abs1', value = (N,5) [x0,y0,x1,y1,conf]
    Writes:
      keypoints.h5: basename -> (M,2) subpixel pixel-centre coordinates
      matches.h5:   'name0 name1' -> (2,K) int indices
      match_scores.h5: same pair key -> (K,) RoMa confidence (optional)
      keypoint_scores.h5: basename -> (M,) max RoMa confidence (optional)

    New keypoint files carry ``colmap_coordinate_offset=0``.  Legacy files
    without this attribute retain the old DetectorFreeSfM ``+0.5`` reader
    behavior.
    """
    feature_out = Path(feature_out)
    match_out = Path(match_out)
    feature_out.parent.mkdir(parents=True, exist_ok=True)

    # Collect per-image observations
    name_to_obs: dict[str, list[np.ndarray]] = defaultdict(list)
    # Keep an explicit empty dataset for every scene image.  Otherwise an
    # image whose pairs all produced zero matches disappears from keypoints.h5
    # and the lazy geo-anchor reader fails before it can skip the empty edges.
    for image_path in image_paths:
        name_to_obs[Path(image_path).name]
    for key, arr in raw_matches.items():
        raw_name0, raw_name1 = key.split(PAIR_SPLIT, 1)
        name0, name1 = Path(raw_name0).name, Path(raw_name1).name
        name_to_obs[name0]
        name_to_obs[name1]
        if arr is None or len(arr) == 0:
            continue
        name_to_obs[name0].append(arr[:, [0, 1, 4]])
        name_to_obs[name1].append(arr[:, [2, 3, 4]])

    # Deduplicate keypoints by a stable integer cell, but retain a confidence-
    # weighted subpixel centroid for the actual COLMAP observation.
    keypoints: dict[
        str, dict[tuple[int, int], tuple[int, np.ndarray, float, float]]
    ] = {}
    for name, chunks in tqdm(name_to_obs.items(), desc="merge keypoints", disable=not verbose):
        stacked = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3))
        merged = _aggregate_subpixel_bins(stacked[:, :2], stacked[:, 2])
        kpt2record = {
            cell: (idx, xy, confidence, support_score)
            for idx, (cell, (xy, confidence, support_score)) in enumerate(
                sorted(merged.items(), key=lambda item: item[1][2], reverse=True)
            )
        }
        keypoints[name] = kpt2record

    # Convert matches to index pairs
    updated: dict[str, np.ndarray] = {}
    updated_scores: dict[str, np.ndarray] = {}
    for key, arr in tqdm(raw_matches.items(), desc="index matches", disable=not verbose):
        raw_name0, raw_name1 = key.split(PAIR_SPLIT, 1)
        name0, name1 = Path(raw_name0).name, Path(raw_name1).name
        if name0 not in keypoints or name1 not in keypoints:
            updated[key] = np.empty((0, 2), dtype=np.int64)
            updated_scores[key] = np.empty((0,), dtype=np.float32)
            continue
        k0, k1 = keypoints[name0], keypoints[name1]
        # A sampled pair can contain multiple rows that collapse to the same
        # feature IDs.  Keep the strongest confidence exactly once so scores
        # stay aligned with the match columns.
        best_pairs: dict[tuple[int, int], float] = {}
        for row in arr:
            p0_xy = np.floor(row[:2]).astype(np.int64)
            p1_xy = np.floor(row[2:4]).astype(np.int64)
            p0 = (int(p0_xy[0]), int(p0_xy[1]))
            p1 = (int(p1_xy[0]), int(p1_xy[1]))
            if p0 in k0 and p1 in k1:
                ids = (int(k0[p0][0]), int(k1[p1][0]))
                confidence = float(row[4]) if len(row) >= 5 else 1.0
                if not np.isfinite(confidence):
                    continue
                best_pairs[ids] = max(best_pairs.get(ids, -np.inf), confidence)
        if best_pairs:
            pair_items = list(best_pairs.items())
            updated[key] = np.asarray([ids for ids, _ in pair_items], dtype=np.int64)
            updated_scores[key] = np.asarray(
                [score for _, score in pair_items], dtype=np.float32
            )
        else:
            updated[key] = np.empty((0, 2), dtype=np.int64)
            updated_scores[key] = np.empty((0,), dtype=np.float32)

    # Final float keypoints arrays (pixel centers of bins)
    final_kpts: dict[str, np.ndarray] = {}
    final_kpt_scores: dict[str, np.ndarray] = {}
    for name, kpt2record in keypoints.items():
        if not kpt2record:
            final_kpts[name] = np.zeros((0, 2), dtype=np.float32)
            final_kpt_scores[name] = np.zeros((0,), dtype=np.float32)
            continue
        xy = np.zeros((len(kpt2record), 2), dtype=np.float32)
        scores = np.zeros((len(kpt2record),), dtype=np.float32)
        for _, (idx, subpixel_xy, confidence, _) in kpt2record.items():
            xy[idx] = subpixel_xy
            scores[idx] = confidence
        final_kpts[name] = xy
        final_kpt_scores[name] = scores

    # Rename keys to basenames for h5 (DFSFM convention)
    kpts_h5 = {Path(k).name: v for k, v in final_kpts.items()}
    kpt_scores_h5 = {Path(k).name: v for k, v in final_kpt_scores.items()}
    matches_h5: dict[str, np.ndarray] = {}
    match_scores_h5: dict[str, np.ndarray] = {}
    for key, mids in updated.items():
        n0, n1 = key.split(PAIR_SPLIT, 1)
        pair_key = f"{Path(n0).name}{PAIR_SPLIT}{Path(n1).name}"
        matches_h5[pair_key] = mids.T if len(mids) else np.empty((2, 0), dtype=np.int64)
        match_scores_h5[pair_key] = updated_scores[key]

    _save_h5(
        kpts_h5,
        feature_out,
        attrs={
            "format_version": 2,
            "coordinate_convention": "pixel_center_subpixel",
            "colmap_coordinate_offset": 0.0,
        },
    )
    _save_h5(matches_h5, match_out)
    if match_score_out is not None:
        _save_h5(
            match_scores_h5,
            Path(match_score_out),
            attrs={"format_version": 1, "aligned_with": Path(match_out).name},
        )
    if keypoint_score_out is not None:
        _save_h5(
            kpt_scores_h5,
            Path(keypoint_score_out),
            attrs={"format_version": 1, "aligned_with": Path(feature_out).name},
        )
    if verbose:
        print(f"wrote {feature_out} ({len(kpts_h5)} images)")
        print(f"wrote {match_out} ({len(matches_h5)} pairs)")
        if match_score_out is not None:
            print(f"wrote {match_score_out} ({len(match_scores_h5)} pairs)")
        if keypoint_score_out is not None:
            print(f"wrote {keypoint_score_out} ({len(kpt_scores_h5)} images)")
    return kpts_h5, matches_h5


def _save_h5(data: dict[str, np.ndarray], path: Path, attrs: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with h5py.File(temporary, "w") as f:
            for key, value in (attrs or {}).items():
                f.attrs[key] = value
            for k, v in data.items():
                # H5 keys cannot contain '/'; basenames are normally sufficient.
                f.create_dataset(k.replace("/", "+"), data=v)
            f.flush()
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
