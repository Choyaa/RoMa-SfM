"""COLMAP bundle-adjustment flags for intrinsics (fx, fy, cx, cy, distortion)."""


def should_refine_intrinsics(colmap_configs) -> bool:
    if colmap_configs is None:
        return False
    return colmap_configs.get("no_refine_intrinsics") is not True


def should_refine_principal_point(colmap_configs) -> bool:
    """cx/cy refinement; only when focal/distortion are also refined."""
    if not should_refine_intrinsics(colmap_configs):
        return False
    return bool(colmap_configs.get("ba_refine_principal_point", False))


def append_mapper_ba_intrinsic_cli(cmd, colmap_configs, *, refine_3d_pts_only: bool = False):
    """Append --Mapper.ba_refine_* flags to a COLMAP CLI command list."""
    if refine_3d_pts_only or (
        colmap_configs is not None and colmap_configs.get("no_refine_intrinsics") is True
    ):
        cmd += [
            "--Mapper.ba_refine_focal_length",
            "0",
            "--Mapper.ba_refine_extra_params",
            "0",
            "--Mapper.ba_refine_principal_point",
            "0",
        ]
        return cmd

    if should_refine_principal_point(colmap_configs):
        cmd += ["--Mapper.ba_refine_principal_point", "1"]
    return cmd


def pycolmap_intrinsic_ba_options(colmap_configs) -> dict:
    """Keyword args for pycolmap.IncrementalMapperOptions intrinsics refinement."""
    no_refine = colmap_configs is not None and colmap_configs.get("no_refine_intrinsics") is True
    return {
        "ba_refine_focal_length": not no_refine,
        "ba_refine_extra_params": not no_refine,
        "ba_refine_principal_point": should_refine_principal_point(colmap_configs),
    }
