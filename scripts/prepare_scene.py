#!/usr/bin/env python3
"""Link an existing DetectorFreeSfM AirZoo scene into RoMa-SfM work space."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from roma_sfm.prepare_scene import (
    add_bounded_query_pairs,
    link_or_copy_existing_dfsfm_scene,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src-scene",
        type=Path,
        required=True,
        help="Prepared DFSFM scene, e.g. .../SfM_dataset/AirZooYoutube/DJI_...",
    )
    ap.add_argument("--dst-scene", type=Path, required=True, help="Output scene dir under RoMa-SfM")
    ap.add_argument("--copy", action="store_true", help="Copy instead of symlink")
    ap.add_argument(
        "--query-neighbor-pairs",
        type=int,
        default=2,
        help="Add q-q pairs to the next N temporal queries (default: 2; 0 disables)",
    )
    args = ap.parse_args()
    link_or_copy_existing_dfsfm_scene(args.src_scene, args.dst_scene, copy_images=args.copy)
    added = add_bounded_query_pairs(args.dst_scene, args.query_neighbor_pairs)
    print(f"prepared {args.dst_scene}: added {added} bounded query-query pairs")


if __name__ == "__main__":
    main()
