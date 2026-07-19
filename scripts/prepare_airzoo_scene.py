#!/usr/bin/env python3
"""Convert an AirZoo trajectory into RoMa-SfM's internal scene layout.

Public input layout:
  input/query/<name>.png
  input/ref/<name>.png
  input/ref/<name>.npy
  input/ref.txt
  input/intrinsics_meta.json

``ref.txt`` is intentionally shared: rows for reference images are accurate
fixed poses, while rows for query images are initialization priors.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
INTRINSIC_KEYS = ("width", "height", "fx", "fy", "cx", "cy")


def natural_key(path: Path | str) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", Path(path).name)
    ]


def frame_id(name: str) -> int | None:
    match = re.match(r"(\d+)", Path(name).stem)
    return int(match.group(1)) if match else None


def read_pose_table(path: Path) -> dict[str, tuple[float, ...]]:
    poses: dict[str, tuple[float, ...]] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) != 7:
            raise ValueError(
                f"{path}:{line_number}: expected name + 6 values, got {len(tokens)} fields"
            )
        name = Path(tokens[0]).name
        if name in poses:
            raise ValueError(f"{path}:{line_number}: duplicate pose name {name!r}")
        values = tuple(float(value) for value in tokens[1:])
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}:{line_number}: non-finite pose for {name!r}")
        poses[name] = values
    if not poses:
        raise ValueError(f"pose table is empty: {path}")
    return poses


def read_intrinsics(input_dir: Path) -> dict[str, object]:
    preferred = input_dir / "intrinsics_meta.json"
    legacy = input_dir / "optimized_intrinsics.json"
    path = preferred if preferred.is_file() else legacy
    if not path.is_file():
        raise FileNotFoundError(
            f"required intrinsics file not found: {preferred} "
            f"(legacy fallback also missing: {legacy})"
        )
    meta = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in INTRINSIC_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{path} is missing fields: {missing}")
    canonical = dict(meta)
    canonical["width"] = int(meta["width"])
    canonical["height"] = int(meta["height"])
    for key in ("fx", "fy", "cx", "cy"):
        canonical[key] = float(meta[key])
    values = [float(canonical[key]) for key in ("fx", "fy", "cx", "cy")]
    if (
        canonical["width"] <= 0
        or canonical["height"] <= 0
        or canonical["fx"] <= 0
        or canonical["fy"] <= 0
        or not all(math.isfinite(value) for value in values)
    ):
        raise ValueError(f"invalid intrinsics in {path}: {canonical}")
    canonical["source_file"] = path.name
    return canonical


def list_images(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )


def pose_distance_m(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    lon1, lat1, alt1 = a[:3]
    lon2, lat2, alt2 = b[:3]
    lat0 = math.radians((lat1 + lat2) * 0.5)
    dx = (lon1 - lon2) * 111_320.0 * math.cos(lat0)
    dy = (lat1 - lat2) * 111_320.0
    dz = alt1 - alt2
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def rel_symlink(src: Path, dst: Path) -> None:
    dst.symlink_to(os.path.relpath(src.resolve(), start=dst.parent.resolve()))


def prepare_scene(
    input_dir: Path,
    output_dir: Path,
    *,
    topk_ref: int = 30,
    query_neighbors: int = 2,
    ref_stride: int = 1,
    copy_files: bool = False,
    overwrite: bool = False,
) -> dict[str, int]:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    query_dir, ref_dir = input_dir / "query", input_dir / "ref"
    pose_path = input_dir / "ref.txt"
    for path, label in ((query_dir, "query directory"), (ref_dir, "ref directory")):
        if not path.is_dir():
            raise FileNotFoundError(f"required {label} not found: {path}")
    if not pose_path.is_file():
        raise FileNotFoundError(f"required shared pose table not found: {pose_path}")
    if topk_ref <= 0 or query_neighbors < 0 or ref_stride <= 0:
        raise ValueError("topk_ref/ref_stride must be positive and query_neighbors non-negative")

    poses = read_pose_table(pose_path)
    intrinsics = read_intrinsics(input_dir)
    queries = list_images(query_dir)
    all_refs = list_images(ref_dir)
    refs = [
        path
        for index, path in enumerate(all_refs)
        if ((frame_id(path.name) if frame_id(path.name) is not None else index) % ref_stride == 0)
    ]
    if not queries:
        raise ValueError(f"no query images found in {query_dir}")
    if not refs:
        raise ValueError(f"no reference images found in {ref_dir}")

    duplicate_query_names = len({path.name for path in queries}) != len(queries)
    duplicate_ref_names = len({path.name for path in refs}) != len(refs)
    if duplicate_query_names or duplicate_ref_names:
        raise ValueError("duplicate case-sensitive image basenames are not supported")
    missing_query_poses = [path.name for path in queries if path.name not in poses]
    missing_ref_poses = [path.name for path in refs if path.name not in poses]
    missing_depths = [str(path.with_suffix(".npy")) for path in refs if not path.with_suffix(".npy").is_file()]
    errors: list[str] = []
    if missing_query_poses:
        errors.append(f"query images missing from ref.txt: {missing_query_poses[:10]} ({len(missing_query_poses)})")
    if missing_ref_poses:
        errors.append(f"ref images missing from ref.txt: {missing_ref_poses[:10]} ({len(missing_ref_poses)})")
    if missing_depths:
        errors.append(f"ref images missing same-stem .npy: {missing_depths[:10]} ({len(missing_depths)})")
    if errors:
        raise ValueError("input consistency check failed:\n  - " + "\n  - ".join(errors))

    expected_size = (int(intrinsics["width"]), int(intrinsics["height"]))
    bad_sizes: list[str] = []
    for path in [*queries, *refs]:
        with Image.open(path) as image:
            if image.size != expected_size:
                bad_sizes.append(f"{path}: {image.size}")
    bad_depths: list[str] = []
    expected_depth_shape = (expected_size[1], expected_size[0])
    for path in refs:
        depth_path = path.with_suffix(".npy")
        depth = np.load(depth_path, mmap_mode="r", allow_pickle=False)
        if depth.shape != expected_depth_shape or not np.issubdtype(depth.dtype, np.number):
            bad_depths.append(f"{depth_path}: shape={depth.shape}, dtype={depth.dtype}")
    if bad_sizes or bad_depths:
        details = []
        if bad_sizes:
            details.append(f"RGB size differs from {expected_size}: {bad_sizes[:10]}")
        if bad_depths:
            details.append(f"depth must be numeric HxW={expected_depth_shape}: {bad_depths[:10]}")
        raise ValueError("input dimension check failed:\n  - " + "\n  - ".join(details))

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output already exists (use --overwrite): {output_dir}")
        shutil.rmtree(output_dir)
    temporary = output_dir.with_name(f".{output_dir.name}.tmp.{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    try:
        for folder in ("images", "depths"):
            (temporary / folder).mkdir(parents=True, exist_ok=True)

        def transfer(src: Path, dst: Path) -> None:
            shutil.copy2(src, dst) if copy_files else rel_symlink(src, dst)

        reference_names: list[str] = []
        query_names: list[str] = []
        for path in refs:
            name = f"ref_{path.name}"
            transfer(path, temporary / "images" / name)
            transfer(path.with_suffix(".npy"), temporary / "depths" / f"{Path(name).stem}.npy")
            reference_names.append(name)
        for path in queries:
            name = f"query_{path.name}"
            transfer(path, temporary / "images" / name)
            query_names.append(name)

        def pose_line(prefix: str, name: str) -> str:
            original = name.removeprefix(prefix)
            return f"{name} " + " ".join(f"{value:.17g}" for value in poses[original]) + "\n"

        (temporary / "reference_images.txt").write_text("\n".join(reference_names) + "\n", encoding="utf-8")
        (temporary / "query_images.txt").write_text("\n".join(query_names) + "\n", encoding="utf-8")
        (temporary / "reference_poses.txt").write_text(
            "".join(pose_line("ref_", name) for name in reference_names), encoding="utf-8"
        )
        (temporary / "query_prior_poses.txt").write_text(
            "".join(pose_line("query_", name) for name in query_names), encoding="utf-8"
        )

        pairs: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add_pair(a: str, b: str) -> None:
            key = tuple(sorted((a, b)))
            if a != b and key not in seen:
                seen.add(key)
                pairs.append((a, b))

        ordered_queries = sorted(query_names, key=natural_key)
        for index, name in enumerate(ordered_queries):
            for neighbor in ordered_queries[index + 1 : index + 1 + query_neighbors]:
                add_pair(name, neighbor)

        ref_items = [
            (name, frame_id(name.removeprefix("ref_")), poses[name.removeprefix("ref_")])
            for name in reference_names
        ]
        numeric_refs = all(item[1] is not None for item in ref_items)
        for name in query_names:
            original = name.removeprefix("query_")
            q_frame = frame_id(original)
            if q_frame is not None and numeric_refs:
                candidates = sorted(ref_items, key=lambda item: (abs(item[1] - q_frame), item[0]))
            else:
                candidates = sorted(ref_items, key=lambda item: (pose_distance_m(poses[original], item[2]), item[0]))
            for ref_name, _, _ in candidates[: min(topk_ref, len(candidates))]:
                add_pair(name, ref_name)

        (temporary / "pairs.txt").write_text(
            "".join(f"{a} {b}\n" for a, b in pairs), encoding="utf-8"
        )
        (temporary / "intrinsics_meta.json").write_text(
            json.dumps(intrinsics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (temporary / "PREPARED_FROM.txt").write_text(str(input_dir) + "\n", encoding="utf-8")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, output_dir)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    n_qq = sum(a.startswith("query_") and b.startswith("query_") for a, b in pairs)
    stats = {"queries": len(query_names), "references": len(reference_names), "query_ref_pairs": len(pairs) - n_qq, "query_query_pairs": n_qq}
    print(f"prepared scene: {output_dir}")
    print(" ".join(f"{key}={value}" for key, value in stats.items()))
    print(f"intrinsics_source={intrinsics['source_file']} size={expected_size}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="AirZoo trajectory directory")
    parser.add_argument("--output", type=Path, required=True, help="generated internal scene")
    parser.add_argument("--topk-ref", type=int, default=30)
    parser.add_argument("--query-neighbors", type=int, default=2)
    parser.add_argument("--ref-stride", type=int, default=1)
    parser.add_argument("--copy", action="store_true", help="copy RGB/depth instead of relative symlinks")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare_scene(
        args.input,
        args.output,
        topk_ref=args.topk_ref,
        query_neighbors=args.query_neighbors,
        ref_stride=args.ref_stride,
        copy_files=args.copy,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
