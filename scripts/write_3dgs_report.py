#!/usr/bin/env python3
"""Validate Gaussian Splatting metrics and write a compact quality report."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="text report path")
    args = parser.parse_args()

    results_path = args.model / "results.json"
    per_view_path = args.model / "per_view.json"
    scene_meta_path = args.scene / "scene_meta.json"
    for path in (results_path, per_view_path, scene_meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"required 3DGS evaluation file missing: {path}")

    key = f"ours_{args.iterations}"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    metrics = results.get(key)
    if not isinstance(metrics, dict):
        raise ValueError(f"{results_path} does not contain {key!r}")
    clean: dict[str, float] = {}
    for name in ("PSNR", "SSIM", "LPIPS"):
        value = float(metrics[name])
        if not math.isfinite(value):
            raise ValueError(f"non-finite {key}.{name}: {value}")
        clean[name] = value

    per_view = json.loads(per_view_path.read_text(encoding="utf-8")).get(key)
    if not isinstance(per_view, dict):
        raise ValueError(f"{per_view_path} does not contain {key!r}")
    name_sets = [set(per_view.get(metric, {})) for metric in ("PSNR", "SSIM", "LPIPS")]
    if not name_sets[0] or any(names != name_sets[0] for names in name_sets[1:]):
        raise ValueError("per-view metric image sets are empty or inconsistent")

    scene_meta = json.loads(scene_meta_path.read_text(encoding="utf-8"))
    n_images = scene_meta.get("n_images")
    if not isinstance(n_images, int) or n_images <= 0:
        raise ValueError(f"invalid scene_meta.n_images: {n_images!r}")
    expected_test_views = (n_images + 7) // 8
    if len(name_sets[0]) != expected_test_views:
        raise ValueError(
            f"test-view count {len(name_sets[0])} != ceil({n_images}/8)={expected_test_views}"
        )
    if scene_meta.get("poses_fixed") is not True:
        raise ValueError("scene_meta does not certify poses_fixed=true")
    point_cloud = args.model / "point_cloud" / f"iteration_{args.iterations}" / "point_cloud.ply"
    if not point_cloud.is_file() or point_cloud.stat().st_size == 0:
        raise FileNotFoundError(f"final 3DGS point cloud missing or empty: {point_cloud}")

    payload = {
        "status": "complete",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "iterations": args.iterations,
        "metrics": clean,
        "n_test_views": len(name_sets[0]),
        "n_images": n_images,
        "poses_fixed": scene_meta.get("poses_fixed"),
        "pose_source": scene_meta.get("poses"),
        "intrinsics_source": scene_meta.get("intrinsics"),
        "sfm_work": str(args.work.resolve()),
        "scene": str(args.scene.resolve()),
        "model": str(args.model.resolve()),
        "results": str(results_path.resolve()),
        "per_view": str(per_view_path.resolve()),
        "point_cloud": str(point_cloud.resolve()),
    }
    text = "\n".join(
        [
            "RoMa-SfM + fixed-pose 3DGS quality report",
            "==========================================",
            "status      : complete",
            f"iterations  : {args.iterations}",
            f"images      : {payload['n_images']}",
            f"test views  : {payload['n_test_views']}",
            f"poses fixed : {payload['poses_fixed']}",
            f"PSNR        : {clean['PSNR']:.7f}",
            f"SSIM        : {clean['SSIM']:.7f}",
            f"LPIPS       : {clean['LPIPS']:.7f}",
            f"pose source : {payload['pose_source']}",
            f"model       : {payload['model']}",
            f"renders     : {payload['model']}/test/{key}/renders",
            f"results     : {payload['results']}",
        ]
    ) + "\n"
    atomic_write(args.output, text)
    atomic_write(args.output.with_suffix(".json"), json.dumps(payload, indent=2) + "\n")
    print(text, end="")
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()
