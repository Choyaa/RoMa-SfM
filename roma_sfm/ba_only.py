"""Bundle-adjust geo-anchor model without MultiviewMatcher keypoint refine."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

from loguru import logger


def _read_fixed_point_ids(path: Path) -> set[int]:
    point_ids: set[int] = set()
    for line_number, raw_line in enumerate(path.read_text().splitlines(), 1):
        fields = raw_line.split()
        if not fields:
            continue
        if len(fields) != 1:
            raise ValueError(
                f"invalid fixed point line {line_number} in {path}: {raw_line!r}"
            )
        try:
            point_id = int(fields[0])
        except ValueError as exc:
            raise ValueError(
                f"invalid point ID at line {line_number} in {path}: {fields[0]!r}"
            ) from exc
        if point_id <= 0:
            raise ValueError(
                f"point ID must be positive at line {line_number} in {path}"
            )
        if point_id in point_ids:
            raise ValueError(f"duplicate point ID {point_id} in {path}")
        point_ids.add(point_id)
    return point_ids


def _validate_point_weights(fixed_path: Path, weights_path: Path) -> None:
    fixed_ids = _read_fixed_point_ids(fixed_path)
    if not fixed_ids:
        raise ValueError(f"no fixed point IDs found in {fixed_path}")

    weighted_ids: set[int] = set()
    for line_number, raw_line in enumerate(weights_path.read_text().splitlines(), 1):
        fields = raw_line.split()
        if not fields:
            continue
        if len(fields) != 2:
            raise ValueError(
                f"expected '<point3D_id> <weight>' at line {line_number} "
                f"in {weights_path}: {raw_line!r}"
            )
        try:
            point_id = int(fields[0])
            weight = float(fields[1])
        except ValueError as exc:
            raise ValueError(
                f"invalid point weight at line {line_number} in {weights_path}"
            ) from exc
        if point_id <= 0:
            raise ValueError(
                f"point ID must be positive at line {line_number} "
                f"in {weights_path}"
            )
        if point_id in weighted_ids:
            raise ValueError(
                f"duplicate point weight for ID {point_id} in {weights_path}"
            )
        if not math.isfinite(weight) or not 0.0 < weight <= 1.0:
            raise ValueError(
                f"weight for point {point_id} must be finite and in (0, 1], got {weight}"
            )
        weighted_ids.add(point_id)

    if weighted_ids != fixed_ids:
        missing = sorted(fixed_ids - weighted_ids)
        extra = sorted(weighted_ids - fixed_ids)
        raise ValueError(
            "point-weight IDs must exactly match fixed-point IDs; "
            f"missing={missing[:10]} ({len(missing)}), "
            f"extra={extra[:10]} ({len(extra)})"
        )


def run_ba_only(
    *,
    coarse_model_dir: Path,
    coarse_parent_dir: Path,
    output_dir: Path,
    image_list: list[str],
    colmap_configs: dict | None = None,
    filter_threshold: float = 2.5,
    no_filter_pts: bool = False,
    verbose: bool = True,
    use_point_weights: bool = True,
) -> Path:
    """
    coarse_model_dir: .../colmap_coarse/0  (after inject_depth_anchors)
    coarse_parent_dir: .../colmap_coarse   (has database.db, fixed_*.txt)
    output_dir: .../colmap_ba
    """
    from src.sfm_runner import sfm_model_geometry_refiner

    coarse_model_dir = Path(coarse_model_dir)
    coarse_parent_dir = Path(coarse_parent_dir)
    output_dir = Path(output_dir)

    work = output_dir.parent / "temp_ba_input"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    model_dst = work / "model"
    shutil.copytree(coarse_model_dir, model_dst)

    db_src = coarse_parent_dir / "database.db"
    if db_src.is_file():
        shutil.copy2(db_src, work / "database.db")
    else:
        logger.warning(f"no database.db at {db_src}; BA may fail")

    input_artifacts = ["fixed_images.txt", "fixed_points3D.txt"]
    if use_point_weights:
        input_artifacts.append("point3D_weights.txt")
    for name in input_artifacts:
        src = coarse_parent_dir / name
        if src.is_file():
            shutil.copy2(src, work / name)

    fixed_points_path = work / "fixed_points3D.txt"
    point_weights_path = work / "point3D_weights.txt"
    if use_point_weights and (
        not fixed_points_path.is_file() or not point_weights_path.is_file()
    ):
        raise FileNotFoundError(
            "weighted geo-anchor BA requires both fixed_points3D.txt and "
            f"point3D_weights.txt under {coarse_parent_dir}"
        )
    if use_point_weights and point_weights_path.is_file():
        if not fixed_points_path.is_file():
            raise ValueError(
                f"{point_weights_path} exists but {fixed_points_path} is missing"
            )
        _validate_point_weights(fixed_points_path, point_weights_path)

    # Image folder for COLMAP (symlinks)
    img_dir = work / "images"
    img_dir.mkdir()
    for p in image_list:
        src = Path(p)
        dst = img_dir / src.name
        if not dst.exists():
            dst.symlink_to(src.resolve())

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    ok = sfm_model_geometry_refiner.main(
        str(work),
        str(output_dir),
        no_filter_pts=no_filter_pts,
        colmap_configs=colmap_configs or {},
        image_path=str(img_dir),
        verbose=verbose,
        refine_3D_pts_only=False,
        filter_threshold=float(filter_threshold),
        use_pba=False,
        fixed_points3D_path=str(fixed_points_path)
        if fixed_points_path.is_file()
        else None,
        point3D_weights_path=str(point_weights_path)
        if use_point_weights and point_weights_path.is_file()
        else None,
        fix_existing_images=True,
    )
    if not ok:
        raise RuntimeError(f"BA failed; see logs under {output_dir}")
    # Keep the final model self-describing: downstream evaluation should not
    # need to hunt in colmap_coarse for the exact fixed IDs, weights, or
    # conditional covariance used by this BA run.
    output_artifacts = [
        "fixed_images.txt",
        "fixed_points3D.txt",
        "geo_anchor_stats.h5",
        "geo_anchor_stats_summary.json",
    ]
    if use_point_weights:
        output_artifacts.append("point3D_weights.txt")
    for name in output_artifacts:
        source = coarse_parent_dir / name
        if source.is_file():
            shutil.copy2(source, output_dir / name)
    if not bool((colmap_configs or {}).get("keep_temp_ba_input", False)):
        shutil.rmtree(work, ignore_errors=True)
    logger.info(f"BA done → {output_dir}")
    return output_dir
