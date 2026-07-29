"""End-to-end: GIM-RoMa match → geo-anchor (ref depth) → BA (no multiview)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

from .aggregate_matches import aggregate_and_save
from .ba_only import run_ba_only
from .paths import ensure_dfsfm_on_path, ensure_gim_on_path, load_config
from .prepare_scene import list_images, read_pairs, resolve_pair_paths
# match_gim_roma imported lazily (needs torch + GIM weights)


MATCHING_SCHEMA_VERSION = 2
AGGREGATION_SCHEMA = {
    "schema_version": MATCHING_SCHEMA_VERSION,
    "feature_identity": "floor_pixel_cell",
    "feature_coordinate": "confidence_weighted_subpixel_centroid",
    "duplicate_pair_policy": "maximum_confidence",
    "confidence_sidecars": True,
}


def _stable_json_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _matching_manifest_payload(cfg, pairs_names, image_paths, pair_mode):
    pair_names = [
        [Path(name0).name, Path(name1).name] for name0, name1 in pairs_names
    ]
    image_fingerprints = []
    for path_value in image_paths:
        path = Path(path_value)
        try:
            stat = path.stat()
        except OSError as exc:
            raise FileNotFoundError(
                f"cannot fingerprint matching image {path}: {exc}"
            ) from exc
        image_fingerprints.append(
            {
                "name": path.name,
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    matcher_config = dict(cfg.get("roma", {}))
    aggregation_config = {
        **AGGREGATION_SCHEMA,
        "config": cfg.get("matching", {}).get("aggregation", {}),
    }
    matcher_config_hash = _stable_json_hash(matcher_config)
    aggregation_config_hash = _stable_json_hash(aggregation_config)
    return {
        "schema_version": MATCHING_SCHEMA_VERSION,
        "expected_pairs_hash": _stable_json_hash(pair_names),
        "expected_pair_count": len(pair_names),
        "image_hash": _stable_json_hash(image_fingerprints),
        "image_fingerprints": image_fingerprints,
        "n_images": len(image_fingerprints),
        "matcher_config_hash": matcher_config_hash,
        "aggregation_config_hash": aggregation_config_hash,
        "matcher_aggregation_hash": _stable_json_hash(
            {
                "matcher": matcher_config_hash,
                "aggregation": aggregation_config_hash,
            }
        ),
        "matcher_config": matcher_config,
        "aggregation": aggregation_config,
        "pair_mode": pair_mode,
        "query_neighbor_pairs": cfg.get("matching", {}).get(
            "query_neighbor_pairs"
        ),
        "artifacts": {
            "keypoints": "keypoints.h5",
            "matches": "matches.h5",
            "keypoint_scores": "keypoint_scores.h5",
            "match_scores": "match_scores.h5",
        },
    }


def _read_json_if_present(path: Path):
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_json_atomic(path: Path, value: Any):
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _expected_pair_keys(pairs_names):
    return {
        f"{Path(name0).name} {Path(name1).name}" for name0, name1 in pairs_names
    }


def _validate_matching_bundle(
    feature_out,
    match_out,
    keypoint_score_out,
    match_score_out,
    pairs_names,
    image_paths,
    *,
    expected_query_query_pairs=(),
    require_confidence=True,
    require_schema_v2=True,
):
    """Validate exact pairs and score alignment; optionally allow legacy schema."""

    import h5py
    import numpy as np

    paths = (feature_out, match_out)
    if require_confidence:
        paths += (keypoint_score_out, match_score_out)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "confidence-aware matching bundle is incomplete; missing "
            f"{missing}. Run the matching stage again."
        )
    score_file_states = (
        keypoint_score_out.is_file(),
        match_score_out.is_file(),
    )
    if score_file_states[0] != score_file_states[1]:
        raise FileNotFoundError(
            "keypoint_scores.h5 and match_scores.h5 must either both exist or "
            "both be absent"
        )

    expected_pairs = _expected_pair_keys(pairs_names)
    with h5py.File(feature_out, "r") as features, h5py.File(
        match_out, "r"
    ) as matches:
        version = int(features.attrs.get("format_version", 0))
        offset = float(features.attrs.get("colmap_coordinate_offset", 0.5))
        if require_schema_v2 and (version < 2 or not np.isclose(offset, 0.0)):
            raise ValueError(
                "legacy keypoints.h5 would discard RoMa subpixel coordinates; "
                "run the matching stage again"
            )
        match_keys = set(matches.keys())
        if match_keys != expected_pairs:
            all_missing_pairs = expected_pairs - match_keys
            missing_query_query = sorted(
                all_missing_pairs & set(expected_query_query_pairs)
            )
            missing_pairs = sorted(
                all_missing_pairs - set(expected_query_query_pairs)
            )[:10]
            extra_pairs = sorted(match_keys - expected_pairs)[:10]
            query_query_hint = ""
            if missing_query_query:
                query_query_hint = (
                    " query-query matching is enabled but "
                    f"{len(missing_query_query)} neighbor pairs are missing, "
                    f"e.g. {missing_query_query[:10]}."
                )
            raise ValueError(
                "matches.h5 does not match the effective pair list "
                f"(missing={missing_pairs}, extra={extra_pairs})."
                f"{query_query_hint} Rematch."
            )

        expected_images = {Path(path).name for path in image_paths}
        feature_keys = set(features.keys())
        if feature_keys != expected_images:
            raise ValueError(
                "keypoints.h5 must contain one dataset for every scene image "
                f"(missing={sorted(expected_images - feature_keys)[:10]}, "
                f"extra={sorted(feature_keys - expected_images)[:10]})"
            )
        feature_counts = {}
        for key in sorted(feature_keys):
            coordinates = np.asarray(features[key][...])
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError(
                    f"invalid keypoint dataset shape for {key}: {coordinates.shape}"
                )
            if not np.isfinite(coordinates).all():
                raise ValueError(f"non-finite keypoint coordinates for {key}")
            feature_counts[key] = coordinates.shape[0]

        for key in sorted(match_keys):
            match_array = np.asarray(matches[key][...])
            if match_array.ndim != 2 or match_array.shape[0] != 2:
                raise ValueError(
                    f"invalid matches dataset shape for {key}: {match_array.shape}"
                )
            name0, name1 = key.split(" ", 1)
            if name0 not in feature_counts or name1 not in feature_counts:
                raise ValueError(f"match pair {key} refers to missing keypoints")
            if match_array.size:
                if np.any(match_array < 0):
                    raise ValueError(f"negative feature index in pair {key}")
                if np.any(match_array[0] >= feature_counts[name0]) or np.any(
                    match_array[1] >= feature_counts[name1]
                ):
                    raise ValueError(f"out-of-range feature index in pair {key}")

        if all(score_file_states):
            with h5py.File(keypoint_score_out, "r") as keypoint_scores, h5py.File(
                match_score_out, "r"
            ) as match_scores:
                score_keys = set(match_scores.keys())
                if score_keys != match_keys:
                    raise ValueError(
                        "match_scores.h5 keys are not exactly aligned with matches.h5"
                    )
                if set(keypoint_scores.keys()) != feature_keys:
                    raise ValueError(
                        "keypoint_scores.h5 keys are not exactly aligned with "
                        "keypoints.h5"
                    )
                for key in sorted(match_keys):
                    count = matches[key].shape[1]
                    scores = np.asarray(match_scores[key][...], dtype=float).reshape(-1)
                    if scores.shape[0] != count:
                        raise ValueError(f"match score length mismatch for {key}")
                    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(
                        scores > 1.0
                    ):
                        raise ValueError(f"invalid confidence values for pair {key}")
                for key in sorted(feature_keys):
                    scores = np.asarray(
                        keypoint_scores[key][...], dtype=float
                    ).reshape(-1)
                    if feature_counts[key] != scores.shape[0]:
                        raise ValueError(f"keypoint score length mismatch for {key}")
                    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(
                        scores > 1.0
                    ):
                        raise ValueError(f"invalid keypoint confidence for {key}")
        elif require_confidence:
            raise FileNotFoundError(
                "confidence-aware matching requires keypoint_scores.h5 and "
                "match_scores.h5; run matching again"
            )
        else:
            logger.warning(
                "using a legacy H5 bundle without confidence sidecars because "
                "matching.require_confidence=false"
            )


def _aggregate_atomically(
    raw,
    image_paths,
    feature_out,
    match_out,
    keypoint_score_out,
    match_score_out,
):
    destinations = (
        feature_out,
        match_out,
        keypoint_score_out,
        match_score_out,
    )
    temporary = tuple(
        path.with_name(f".{path.name}.tmp.{os.getpid()}") for path in destinations
    )
    try:
        aggregate_and_save(
            raw,
            image_paths,
            temporary[0],
            temporary[1],
            match_score_out=temporary[3],
            keypoint_score_out=temporary[2],
        )
        for source, destination in zip(temporary, destinations):
            os.replace(source, destination)
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


def _acquire_work_lock(work_dir: Path):
    """Hold an advisory lock so two runs cannot mutate the same work tree."""
    import fcntl

    lock_path = work_dir / ".roma_sfm.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.seek(0)
        holder = handle.read().strip() or "unknown process"
        handle.close()
        raise RuntimeError(
            f"Another RoMa-SfM run is already using {work_dir} ({holder}). "
            "Use a different --work or stop the existing run first."
        ) from exc
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()}\n")
    handle.flush()
    return handle


def _finalize_geo_coarse(
    *, model_dir, colmap_coarse, scene, img_list, feature_out, geo_anchor
):
    """Finalize a compact linker model before BA (safe to rerun after a crash)."""
    scene.write_metadata(str(colmap_coarse))
    if getattr(scene, "reference_only_tracks", True):
        geo_anchor.filter_reference_only_tracks(str(model_dir), scene)
    geo_anchor.restore_reference_cameras(str(model_dir), scene)
    fast_prevalidated = bool(
        getattr(scene, "use_prior_init", False)
        and getattr(scene, "skip_point_triangulation", False)
        and getattr(scene, "fast_lazy_ref_points", False)
    )
    if not fast_prevalidated:
        geo_anchor.inject_depth_anchors(
            str(model_dir),
            scene,
            fixed_points_path=str(colmap_coarse / "fixed_points3D.txt"),
        )
    scene.apply_query_priors(str(model_dir))
    scene.ensure_all_images_in_ba(
        str(model_dir), img_list, features_path=str(feature_out)
    )
    if fast_prevalidated:
        geo_anchor.validate_and_mark_fixed_geo_tracks(
            str(model_dir),
            scene,
            str(colmap_coarse / "fixed_points3D.txt"),
        )
    constraint_report = geo_anchor.analyze_ba_constraints(
        str(model_dir),
        scene,
        str(colmap_coarse / "ba_constraints_coarse.json"),
        min_obs_threshold=scene.ba_min_query_observations,
    )
    if (
        not constraint_report["ba_constraints_likely_sufficient"]
        and not getattr(scene, "allow_insufficient_constraints", False)
    ):
        raise RuntimeError(
            "Geo-anchor constraints are insufficient; refusing to run BA. "
            f"See {colmap_coarse / 'ba_constraints_coarse.json'}, or set "
            "geo_anchor.allow_insufficient_constraints=true to override."
        )
    scene.export_query_poses(
        str(model_dir),
        img_list,
        str(colmap_coarse / "query_poses_wgs84_euler.txt"),
    )


def run_pipeline(
    scene_dir: Path | str,
    work_dir: Path | str,
    config_path: Path | str,
    *,
    skip_match: bool = False,
    skip_sfm: bool = False,
    skip_ba: bool = False,
    resume_coarse: bool = False,
) -> dict[str, Any]:
    scene_dir = Path(scene_dir).resolve()
    work_dir = Path(work_dir).resolve()
    config_path = Path(config_path).resolve()
    cfg = load_config(config_path)
    if resume_coarse and skip_sfm:
        raise ValueError("resume_coarse and skip_sfm are mutually exclusive")

    gim_root = cfg["paths"].get("gim_root")
    if not gim_root:
        raise KeyError(
            "config paths.gim_root is required (expected third_party/gim)"
        )
    ensure_gim_on_path(gim_root)

    images_dir = scene_dir / "images"
    pairs_path = scene_dir / "pairs.txt"
    if not images_dir.is_dir():
        raise FileNotFoundError(images_dir)
    if not pairs_path.is_file():
        raise FileNotFoundError(pairs_path)

    work_dir.mkdir(parents=True, exist_ok=True)
    # Keep this local handle alive for the full function lifetime.  The OS
    # releases the advisory lock automatically on normal return or exception.
    _work_lock_handle = _acquire_work_lock(work_dir)
    # Snapshot the exact base/overridden config only after taking the work lock.
    # CLI overrides use a process-unique temporary file, so competing launches
    # cannot make the winning process read the loser's settings.
    (work_dir / "_runtime_config.yaml").write_text(
        config_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    feature_out = work_dir / "keypoints.h5"
    match_out = work_dir / "matches.h5"
    keypoint_score_out = work_dir / "keypoint_scores.h5"
    match_score_out = work_dir / "match_scores.h5"
    matching_manifest_path = work_dir / "matching_manifest.json"
    raw_cache = work_dir / "raw_matches_cache"
    raw_cache.mkdir(exist_ok=True)

    image_paths = list_images(images_dir)
    img_list = [str(p) for p in image_paths]
    matching_cfg = cfg.get("matching", {})
    pairs_names = read_pairs(pairs_path)
    pair_mode = str(matching_cfg.get("pair_mode", "hybrid")).lower()
    hybrid_aliases = {
        "hybrid",
        "query_ref_query_query",
        "query_ref+query_query",
    }
    ref_list_value = cfg.get("geo_anchor", {}).get(
        "reference_image_list", "reference_images.txt"
    )
    ref_list_path = Path(ref_list_value)
    if not ref_list_path.is_absolute():
        ref_list_path = scene_dir / ref_list_path
    reference_names = {
        Path(line.strip()).name
        for line in ref_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if pair_mode == "query_ref" or pair_mode in hybrid_aliases:
        before = len(pairs_names)
        if pair_mode == "query_ref":
            pairs_names = [
                pair
                for pair in pairs_names
                if (Path(pair[0]).name in reference_names)
                != (Path(pair[1]).name in reference_names)
            ]
        else:
            # The scene's pairs.txt is the authority for the bounded temporal
            # neighborhood.  Hybrid mode only removes ref-ref pairs; it never
            # expands to an uncontrolled query-query all-to-all graph.
            pairs_names = [
                pair
                for pair in pairs_names
                if not (
                    Path(pair[0]).name in reference_names
                    and Path(pair[1]).name in reference_names
                )
            ]
        logger.info(
            f"matching.pair_mode={pair_mode}: retained {len(pairs_names)}/{before} "
            "pairs from pairs.txt"
        )
    elif pair_mode != "all":
        raise ValueError(f"unsupported matching.pair_mode={pair_mode!r}")
    require_query_query = bool(matching_cfg.get("require_query_query", False))
    max_pairs = int(matching_cfg.get("max_pairs", 0) or 0)
    if max_pairs > 0:
        if pair_mode in hybrid_aliases and require_query_query:
            query_query_pairs = [
                pair
                for pair in pairs_names
                if Path(pair[0]).name not in reference_names
                and Path(pair[1]).name not in reference_names
            ]
            other_pairs = [
                pair
                for pair in pairs_names
                if not (
                    Path(pair[0]).name not in reference_names
                    and Path(pair[1]).name not in reference_names
                )
            ]
            query_query_budget = min(
                len(query_query_pairs), max(1, max_pairs // 4)
            )
            other_budget = max(0, max_pairs - query_query_budget)
            pairs_names = (
                other_pairs[:other_budget]
                + query_query_pairs[:query_query_budget]
            )
        else:
            pairs_names = pairs_names[:max_pairs]
        logger.warning(f"matching.max_pairs={max_pairs} → using {len(pairs_names)} pairs")
    pair_paths = resolve_pair_paths(images_dir, pairs_names)
    # H5 keys are based on resolved scene basenames, so the manifest and strict
    # cache validation must use the same effective list.
    pairs_names = [(path0.name, path1.name) for path0, path1 in pair_paths]
    pair_keys_in_order = [f"{name0} {name1}" for name0, name1 in pairs_names]
    if not pair_keys_in_order:
        raise ValueError("the effective matching pair list is empty")
    if len(pair_keys_in_order) != len(set(pair_keys_in_order)):
        raise ValueError(
            "pairs.txt contains duplicate oriented pairs; deduplicate it before matching"
        )
    img_pairs = [f"{a} {b}" for a, b in pair_paths]
    expected_query_query_pairs = {
        f"{name0} {name1}"
        for name0, name1 in pairs_names
        if name0 not in reference_names and name1 not in reference_names
    }
    if pair_mode in hybrid_aliases and require_query_query and not expected_query_query_pairs:
        raise ValueError(
            "matching.pair_mode=hybrid requires neighboring query-query pairs, "
            "but pairs.txt contains none after filtering. Regenerate the scene "
            "with query_neighbor_pairs >= 1 (AirZoo default: 2)."
        )
    require_confidence = bool(matching_cfg.get("require_confidence", False))
    require_schema_v2 = bool(
        matching_cfg.get("require_schema_v2", require_confidence)
    )
    require_manifest = bool(
        matching_cfg.get("require_manifest", require_schema_v2)
    )
    expected_manifest = _matching_manifest_payload(
        cfg, pairs_names, image_paths, pair_mode
    )
    existing_manifest = _read_json_if_present(matching_manifest_path)

    # ---------- matching ----------
    if not skip_match:
        resume = bool(cfg.get("matching", {}).get("resume", True))
        complete_bundle = all(
            path.is_file()
            for path in (
                feature_out,
                match_out,
                keypoint_score_out,
                match_score_out,
            )
        )
        reuse_aggregate = False
        if resume and complete_bundle and existing_manifest == expected_manifest:
            try:
                _validate_matching_bundle(
                    feature_out,
                    match_out,
                    keypoint_score_out,
                    match_score_out,
                    pairs_names,
                    image_paths,
                    expected_query_query_pairs=expected_query_query_pairs,
                    require_confidence=True,
                    require_schema_v2=True,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "matching manifest is current but its H5 bundle failed "
                    f"validation; rebuilding it: {exc}"
                )
            else:
                reuse_aggregate = True
        if reuse_aggregate:
            logger.info(
                "matching manifest and four H5 outputs are current; reusing them"
            )
        else:
            from .match_gim_roma import build_matcher_from_cfg, match_pair_list

            if complete_bundle:
                logger.warning(
                    "matching outputs are stale or legacy; rebuilding H5 from "
                    "compatible raw caches and matching only missing pairs"
                )
            old_matcher_hash = (
                existing_manifest.get("matcher_config_hash")
                if existing_manifest is not None
                else None
            )
            old_image_hash = (
                existing_manifest.get("image_hash")
                if existing_manifest is not None
                else None
            )
            allow_untracked_raw_cache = bool(
                matching_cfg.get("allow_untracked_raw_cache", False)
            )
            reuse_raw_cache = resume and (
                (
                    old_matcher_hash == expected_manifest["matcher_config_hash"]
                    and old_image_hash == expected_manifest["image_hash"]
                )
                or (existing_manifest is None and allow_untracked_raw_cache)
            )
            if resume and existing_manifest is None and allow_untracked_raw_cache:
                logger.warning(
                    "explicitly adopting untracked legacy raw .npy caches once; "
                    "the new manifest will pin their effective matcher configuration"
                )
            elif resume and existing_manifest is None:
                logger.warning(
                    "raw .npy caches have no trusted matcher manifest and will not "
                    "be reused; set matching.allow_untracked_raw_cache=true only "
                    "after manually auditing their confidence semantics"
                )
            elif resume and not reuse_raw_cache:
                logger.warning(
                    "GIM-RoMa matcher configuration or image fingerprints changed; "
                    "invalidating all raw pair caches"
                )

            # Match in chunks and resume compatible per-pair NPY files.  A
            # changed pair list (e.g. newly added query-query neighbors) only
            # computes the missing pairs.
            raw: dict[str, Any] = {}
            todo = []
            for p0, p1 in pair_paths:
                # Use scene basename (query_/ref_), not resolve().name — symlinks
                # may point at Train/query/0_0.png and strip the prefix.
                cache_name = f"{p0.name}__{p1.name}.npy"
                cache_p = raw_cache / cache_name
                key = f"{p0} {p1}"
                if reuse_raw_cache and cache_p.is_file():
                    import numpy as np

                    try:
                        cached = np.load(cache_p, allow_pickle=False)
                        if cached.ndim != 2 or cached.shape[1] < 5:
                            raise ValueError(
                                f"expected (N,>=5), got {cached.shape}"
                            )
                    except (OSError, ValueError) as exc:
                        logger.warning(
                            f"raw GIM-RoMa cache is corrupt/incompatible; rematching "
                            f"{p0.name} {p1.name}: {exc}"
                        )
                        todo.append((p0, p1))
                    else:
                        raw[key] = cached
                else:
                    todo.append((p0, p1))
            logger.info(
                f"GIM-RoMa: {len(todo)} pairs to match "
                f"({len(pair_paths) - len(todo)} cached)"
            )
            if todo:
                import numpy as np

                matcher = build_matcher_from_cfg(cfg.get("roma", {}))

                def _persist(key, arr):
                    n0, n1 = key.split(" ", 1)
                    cache_p = raw_cache / f"{Path(n0).name}__{Path(n1).name}.npy"
                    temporary = cache_p.with_name(
                        cache_p.name + f".tmp.{os.getpid()}"
                    )
                    with temporary.open("wb") as handle:
                        np.save(handle, arr)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary, cache_p)

                chunk = match_pair_list(matcher, todo, show_progress=True, on_pair=_persist)
                raw.update(chunk)
            _aggregate_atomically(
                raw,
                image_paths,
                feature_out,
                match_out,
                keypoint_score_out,
                match_score_out,
            )
            _validate_matching_bundle(
                feature_out,
                match_out,
                keypoint_score_out,
                match_score_out,
                pairs_names,
                image_paths,
                expected_query_query_pairs=expected_query_query_pairs,
                require_confidence=True,
                require_schema_v2=True,
            )
            _write_json_atomic(matching_manifest_path, expected_manifest)
    else:
        if existing_manifest is not None and existing_manifest != expected_manifest:
            raise ValueError(
                "skip_match requested but matching_manifest.json does not match "
                "the effective image/pair/matcher/aggregation configuration; "
                "run matching again"
            )
        if existing_manifest is None and require_manifest:
            raise ValueError(
                "skip_match requires a matching_manifest.json for this config; "
                "run the matching stage once to pin images, pairs, RoMa settings, "
                "aggregation schema, and confidence sidecars"
            )
        if existing_manifest is None:
            logger.warning(
                "skip_match is adopting a legacy bundle without "
                "matching_manifest.json; exact H5 pair/schema checks still apply"
            )
        _validate_matching_bundle(
            feature_out,
            match_out,
            keypoint_score_out,
            match_score_out,
            pairs_names,
            image_paths,
            expected_query_query_pairs=expected_query_query_pairs,
            require_confidence=require_confidence,
            require_schema_v2=require_schema_v2,
        )

    if skip_sfm and skip_ba:
        results = {
            "scene_dir": str(scene_dir),
            "work_dir": str(work_dir),
            "keypoints": str(feature_out),
            "matches": str(match_out),
            "keypoint_scores": str(keypoint_score_out)
            if keypoint_score_out.is_file()
            else None,
            "match_scores": str(match_score_out) if match_score_out.is_file() else None,
            "matching_manifest": str(matching_manifest_path),
            "note": "match-only (skip_sfm + skip_ba)",
        }
        (work_dir / "run_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info(f"match-only done → {work_dir}")
        return results

    # ---------- geo-anchor + BA need DetectorFreeSfM ----------
    ensure_dfsfm_on_path(cfg["paths"]["dfsfm_root"])
    from src.sfm_runner import geo_anchor
    from src.sfm_runner.coarse_sfm_runner import (
        _setup_compact_database_from_geo_tracks,
        coarse_SfM_runner,
    )

    colmap_coarse = work_dir / "colmap_coarse"
    geo_cfg = dict(cfg["geo_anchor"])
    geo_cfg["enable"] = True
    scene = geo_anchor.load_scene(str(scene_dir), geo_cfg)

    model_dir = colmap_coarse / "0"
    if not skip_sfm:

        if resume_coarse:
            required = [
                model_dir / "cameras.bin",
                model_dir / "images.bin",
                model_dir / "points3D.bin",
                colmap_coarse / "database.db",
            ]
            missing = [str(path) for path in required if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "resume_coarse requires a completed compact linker model; "
                    f"missing: {missing}"
                )
            logger.warning(
                "Resuming from existing compact coarse model; skip matching/linker "
                "and rerun geo-anchor finalization before BA."
            )
        else:
            colmap_cfgs = dict(cfg.get("colmap", {}))
            # Coarse geo-anchor init: freeze K (depth back-projection assumes fixed ref/query K).
            # Final BA below uses cfg["colmap"] as-is so no_refine_intrinsics=false enables
            # joint query pose + shared intrinsics optimization.
            colmap_cfgs["no_refine_intrinsics"] = True

            if colmap_coarse.exists():
                import shutil

                shutil.rmtree(colmap_coarse)

            coarse_SfM_runner(
                img_list=img_list,
                img_pairs=img_pairs,
                work_dir=str(work_dir),
                feature_out=str(feature_out),
                match_out=str(match_out),
                match_scores_path=str(match_score_out)
                if match_score_out.is_file()
                else None,
                colmap_coarse_dir=str(colmap_coarse),
                colmap_debug=True,
                colmap_configs=colmap_cfgs,
                triangulation_mode=False,
                geo_anchor_scene=scene,
                verbose=True,
            )

        _finalize_geo_coarse(
            model_dir=model_dir,
            colmap_coarse=colmap_coarse,
            scene=scene,
            img_list=img_list,
            feature_out=feature_out,
            geo_anchor=geo_anchor,
        )
        if bool(getattr(scene, "fast_compact_observations", False)):
            _setup_compact_database_from_geo_tracks(
                model_dir,
                colmap_coarse / "database.db",
                scene,
            )
    else:
        if not model_dir.is_dir():
            raise FileNotFoundError(f"skip_sfm set but missing {model_dir}")

    # ---------- BA only ----------
    colmap_ba = work_dir / "colmap_ba"
    results = {
        "scene_dir": str(scene_dir),
        "work_dir": str(work_dir),
        "keypoints": str(feature_out),
        "matches": str(match_out),
        "keypoint_scores": str(keypoint_score_out)
        if keypoint_score_out.is_file()
        else None,
        "match_scores": str(match_score_out) if match_score_out.is_file() else None,
        "matching_manifest": str(matching_manifest_path),
        "colmap_coarse": str(colmap_coarse),
    }
    if cfg.get("ba", {}).get("enable", True) and not skip_ba:
        ba_cfg = dict(cfg.get("ba", {}))
        run_ba_only(
            coarse_model_dir=model_dir,
            coarse_parent_dir=colmap_coarse,
            output_dir=colmap_ba,
            image_list=img_list,
            colmap_configs=dict(cfg.get("colmap", {})),
            filter_threshold=float(ba_cfg.get("filter_threshold", 2.5)),
            no_filter_pts=bool(ba_cfg.get("no_filter_pts", False)),
            verbose=bool(ba_cfg.get("verbose", True)),
            use_point_weights=bool(
                getattr(scene, "use_anchor_ba_weights", True)
            ),
        )
        # export poses from BA model (flat dir of cameras/images/points)
        scene.export_query_poses(
            str(colmap_ba), img_list, str(colmap_ba / "query_poses_wgs84_euler.txt")
        )
        scene.export_query_intrinsics(
            str(colmap_ba), img_list, str(colmap_ba / "query_intrinsics.txt")
        )
        if getattr(scene, "clamp_query_roll_zero_enabled", False):
            scene.clamp_query_roll_zero(str(colmap_ba))
            scene.export_query_poses(
                str(colmap_ba), img_list, str(colmap_ba / "query_poses_wgs84_euler.txt")
            )
        geo_anchor.analyze_ba_constraints(
            str(colmap_ba),
            scene,
            str(colmap_ba / "ba_constraints_ba.json"),
            min_obs_threshold=scene.ba_min_query_observations,
        )
        results["colmap_ba"] = str(colmap_ba)
        results["query_poses"] = str(colmap_ba / "query_poses_wgs84_euler.txt")
        for result_key, artifact_name in (
            ("anchor_stats", "geo_anchor_stats.h5"),
            ("anchor_stats_summary", "geo_anchor_stats_summary.json"),
            ("point3D_weights", "point3D_weights.txt"),
        ):
            artifact_path = colmap_ba / artifact_name
            if artifact_path.is_file():
                results[result_key] = str(artifact_path)
    else:
        results["query_poses"] = str(colmap_coarse / "query_poses_wgs84_euler.txt")

    (work_dir / "run_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(f"done. summary → {work_dir / 'run_summary.json'}")
    return results
