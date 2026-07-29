"""Command-line entry point for RoMa-SfM."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GIM-RoMa fine matching -> depth geo-anchors -> weighted COLMAP BA"
    )
    parser.add_argument(
        "--scene",
        type=Path,
        required=True,
        help="Scene directory (images/, depths/, pairs.txt, ...)",
    )
    parser.add_argument("--work", type=Path, required=True, help="Output work directory")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Pipeline YAML (default in a source checkout: {DEFAULT_CONFIG})",
    )
    parser.add_argument("--skip-match", action="store_true")
    parser.add_argument("--skip-sfm", action="store_true")
    parser.add_argument("--skip-ba", action="store_true")
    parser.add_argument(
        "--resume-coarse",
        action="store_true",
        help="Resume from an existing compact colmap_coarse/0 before BA",
    )
    parser.add_argument(
        "--fixed-query-intrinsics",
        action="store_true",
        help="A/B option: keep query intrinsics fixed during BA",
    )
    principal_point_group = parser.add_mutually_exclusive_group()
    principal_point_group.add_argument(
        "--fixed-principal-point",
        action="store_true",
        help="A/B option: refine focal/distortion but keep query cx/cy fixed",
    )
    principal_point_group.add_argument(
        "--free-principal-point",
        action="store_true",
        help="A/B option: also refine shared query cx/cy during BA",
    )
    parser.add_argument(
        "--quiet-ba",
        action="store_true",
        help="Capture verbose COLMAP output in the BA output log",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Override matching.max_pairs for smoke tests",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.config.is_file():
        raise SystemExit(
            f"configuration file not found: {args.config}\n"
            "Run from a RoMa-SfM source checkout or pass --config explicitly."
        )

    # Keep --help and parser inspection independent of optional CUDA/SfM
    # runtime imports.  This is also friendlier to the split environments.
    from .pipeline import run_pipeline

    temporary_config_path: Path | None = None
    config_path = args.config
    if (
        args.max_pairs is not None
        or args.fixed_query_intrinsics
        or args.fixed_principal_point
        or args.free_principal_point
        or args.quiet_ba
    ):
        import yaml

        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if args.max_pairs is not None:
            cfg.setdefault("matching", {})["max_pairs"] = int(args.max_pairs)
        if args.fixed_query_intrinsics:
            cfg.setdefault("colmap", {})["no_refine_intrinsics"] = True
            cfg.setdefault("colmap", {})["ba_refine_principal_point"] = False
        elif args.fixed_principal_point:
            cfg.setdefault("colmap", {})["no_refine_intrinsics"] = False
            cfg.setdefault("colmap", {})["ba_refine_principal_point"] = False
        elif args.free_principal_point:
            cfg.setdefault("colmap", {})["no_refine_intrinsics"] = False
            cfg.setdefault("colmap", {})["ba_refine_principal_point"] = True
        if args.quiet_ba:
            cfg.setdefault("ba", {})["verbose"] = False
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix="roma_sfm_config_",
            suffix=".yaml",
            encoding="utf-8",
            delete=False,
        ) as handle:
            yaml.safe_dump(cfg, handle)
            temporary_config_path = Path(handle.name)
        config_path = temporary_config_path

    try:
        run_pipeline(
            args.scene,
            args.work,
            config_path,
            skip_match=args.skip_match,
            skip_sfm=args.skip_sfm,
            skip_ba=args.skip_ba,
            resume_coarse=args.resume_coarse,
        )
    finally:
        if temporary_config_path is not None:
            temporary_config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
