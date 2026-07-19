"""Prepare / load an AirZoo-style geo-anchor scene for RoMa-SfM."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(name).name)]


def read_pairs(pairs_path: Path) -> list[tuple[str, str]]:
    pairs = []
    seen = set()
    for line_number, line in enumerate(
        pairs_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) != 2:
            raise ValueError(
                f"{pairs_path}:{line_number}: expected exactly two image names"
            )
        a, b = tokens
        if a == b:
            raise ValueError(f"{pairs_path}:{line_number}: self-pair is invalid: {a}")
        canonical = tuple(sorted((a, b)))
        if canonical in seen:
            raise ValueError(
                f"{pairs_path}:{line_number}: duplicate/reversed pair: {a} {b}"
            )
        seen.add(canonical)
        pairs.append((a, b))
    return pairs


def list_images(images_dir: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg"}
    imgs = [p for p in images_dir.iterdir() if p.suffix.lower() in exts]
    return sorted(imgs, key=lambda p: natural_key(p.name))


def resolve_pair_paths(images_dir: Path, pairs: list[tuple[str, str]]) -> list[tuple[Path, Path]]:
    name_to_path = {p.name: p for p in list_images(images_dir)}
    out = []
    missing = []
    for a, b in pairs:
        if a not in name_to_path or b not in name_to_path:
            missing.append((a, b))
        else:
            out.append((name_to_path[a], name_to_path[b]))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} pairs reference missing images in {images_dir}; "
            f"examples: {missing[:10]}"
        )
    return out


def add_bounded_query_pairs(scene_dir: Path, neighbor_count: int = 2) -> int:
    """Add deterministic temporal q-q edges without creating an all-to-all graph."""

    scene_dir = Path(scene_dir)
    neighbor_count = int(neighbor_count)
    if neighbor_count < 0:
        raise ValueError("neighbor_count must be non-negative")
    if neighbor_count == 0:
        return 0
    reference_names = {
        Path(line.strip()).name
        for line in (scene_dir / "reference_images.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    image_names = [path.name for path in list_images(scene_dir / "images")]
    query_names = [name for name in image_names if name not in reference_names]
    pairs_path = scene_dir / "pairs.txt"
    pairs = read_pairs(pairs_path)
    seen = {tuple(sorted(pair)) for pair in pairs}
    added = 0
    for index, name0 in enumerate(query_names):
        for distance in range(1, neighbor_count + 1):
            if index + distance >= len(query_names):
                break
            pair = (name0, query_names[index + distance])
            canonical = tuple(sorted(pair))
            if canonical in seen:
                continue
            pairs.append(pair)
            seen.add(canonical)
            added += 1
    if added:
        # pairs.txt may be a symlink into the DetectorFreeSfM scene. Replace
        # only the RoMa-SfM-side link; never mutate the source scene.
        if pairs_path.is_symlink():
            pairs_path.unlink()
        pairs_path.write_text(
            "".join(f"{name0} {name1}\n" for name0, name1 in pairs),
            encoding="utf-8",
        )
    return added


def link_or_copy_existing_dfsfm_scene(src_scene: Path, dst_scene: Path, *, copy_images: bool = False):
    """Reuse an already-prepared DetectorFreeSfM scene (images, depths, poses, pairs)."""
    src_scene = Path(src_scene)
    dst_scene = Path(dst_scene)
    dst_scene.mkdir(parents=True, exist_ok=True)
    required = [
        "images",
        "depths",
        "pairs.txt",
        "reference_images.txt",
        "reference_poses.txt",
        "query_prior_poses.txt",
        "intrinsics_meta.json",
    ]
    for name in required:
        src = src_scene / name
        if not src.exists():
            raise FileNotFoundError(f"missing {src}")
        dst = dst_scene / name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            if copy_images:
                shutil.copytree(src, dst)
            else:
                dst.symlink_to(src.resolve())
        else:
            if copy_images:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src.resolve())

    # optional
    for name in ("origin.txt", "poses_wgs84", "query_images.txt"):
        src = src_scene / name
        if not src.exists():
            continue
        dst = dst_scene / name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if src.is_dir():
            dst.symlink_to(src.resolve())
        else:
            dst.symlink_to(src.resolve())

    meta = {
        "source_scene": str(src_scene.resolve()),
        "intrinsics": json.loads((dst_scene / "intrinsics_meta.json").read_text()),
    }
    (dst_scene / "roma_sfm_scene.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"linked scene → {dst_scene}")
    return dst_scene
