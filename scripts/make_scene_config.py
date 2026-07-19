#!/usr/bin/env python3
"""Create a scene-specific YAML by injecting intrinsics_meta.json."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.base.read_text(encoding="utf-8"))
    meta_path = args.scene / "intrinsics_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = ("width", "height", "fx", "fy", "cx", "cy")
    missing = [key for key in required if key not in meta]
    if missing:
        raise ValueError(f"{meta_path} is missing {missing}")

    width, height = int(meta["width"]), int(meta["height"])
    fx, fy, cx, cy = (float(meta[key]) for key in ("fx", "fy", "cx", "cy"))
    if width <= 0 or height <= 0 or not all(
        math.isfinite(value) for value in (fx, fy, cx, cy)
    ) or fx <= 0 or fy <= 0:
        raise ValueError(f"invalid intrinsics in {meta_path}: {meta}")

    geo = config.setdefault("geo_anchor", {})
    geo["reference_width"] = width
    geo["reference_height"] = height
    geo["reference_K"] = [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".tmp.{os.getpid()}")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    os.replace(temporary, args.output)
    print(f"scene config: {args.output}")


if __name__ == "__main__":
    main()
