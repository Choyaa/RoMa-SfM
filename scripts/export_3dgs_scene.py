#!/usr/bin/env python3
"""Export fixed WGS84 or normalized xyz+Euler poses to a 3DGS COLMAP scene.

Creates:
  <out>/images/          symlinks to RGB
  <out>/sparse/0/cameras.txt
  <out>/sparse/0/images.txt
  <out>/sparse/0/points3D.txt   (random AABB, or SfM points Sim3-aligned via --sfm-model)
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as SciR


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def strip_pose_prefix(name: str) -> str:
    for pfx in ("query_", "ref_"):
        if name.startswith(pfx):
            return name[len(pfx) :]
    return name


def normalize_image_name(name: str) -> str:
    name = Path(name).name
    name = strip_pose_prefix(name)
    if not name.lower().endswith((".png", ".jpg", ".jpeg")):
        name = name + ".png"
    return name


def load_pose_txt(path: Path) -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        t = line.split()
        if len(t) < 7:
            continue
        name = normalize_image_name(t[0])
        names.append(name)
        rows.append([float(v) for v in t[1:7]])
    order = sorted(range(len(names)), key=lambda i: natural_key(names[i]))
    names = [names[i] for i in order]
    poses = np.asarray([rows[i] for i in order], dtype=np.float64)
    return names, poses


def load_intrinsics(
    path: Path | None, width: int, height: int
) -> tuple[int, int, float, float, float, float]:
    if path is None:
        # rough default ~60deg HFOV
        fx = fy = 0.7 * width
        cx, cy = width * 0.5, height * 0.5
        return width, height, fx, fy, cx, cy
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return (
            int(data["width"]),
            int(data["height"]),
            float(data["fx"]),
            float(data["fy"]),
            float(data["cx"]),
            float(data["cy"]),
        )

    calibrations: set[tuple[int, int, float, float, float, float]] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        tokens = raw.split()
        if len(tokens) < 8:
            raise ValueError(f"{path}:{line_number}: invalid query intrinsics row")
        model = tokens[1].upper()
        if model not in {"PINHOLE", "OPENCV"}:
            raise ValueError(f"{path}:{line_number}: unsupported camera model {model}")
        calibrations.add(
            (
                int(tokens[2]), int(tokens[3]),
                float(tokens[4]), float(tokens[5]), float(tokens[6]), float(tokens[7]),
            )
        )
    if len(calibrations) != 1:
        raise ValueError(
            f"3DGS exporter requires one shared calibration; found {len(calibrations)} in {path}"
        )
    return next(iter(calibrations))


def wgs84_to_enu(poses: np.ndarray, lon0: float, lat0: float, alt0: float) -> np.ndarray:
    lons, lats, alts = poses[:, 0], poses[:, 1], poses[:, 2]
    lat_rad = np.radians((lats + lat0) * 0.5)
    x = (lons - lon0) * 111_320.0 * np.cos(lat_rad)
    y = (lats - lat0) * 110_540.0
    z = alts - alt0
    return np.stack([x, y, z], axis=1)


def euler_to_R_c2w_opencv(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """PiLoT / TargetLoc convention → OpenCV camera-to-world."""
    R_e = SciR.from_euler("xyz", [pitch, roll, yaw], degrees=True).as_matrix()
    R = R_e.copy()
    R[:, 1] *= -1.0
    R[:, 2] *= -1.0
    return R


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """COLMAP qvec = [qw, qx, qy, qz]."""
    q = SciR.from_matrix(R).as_quat()  # x, y, z, w
    qvec = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    if qvec[0] < 0:
        qvec *= -1.0
    return qvec


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = qvec
    return SciR.from_quat([qx, qy, qz, qw]).as_matrix()


def pose_to_w2c(
    pose6: np.ndarray,
    center: np.ndarray,
    coordinate_system: str = "ecef",
) -> tuple[np.ndarray, np.ndarray]:
    if coordinate_system == "normalized":
        R_c2w = SciR.from_euler("xyz", pose6[3:6], degrees=True).as_matrix()
    else:
        _, _, _, roll, pitch, yaw = pose6
        R_c2w = euler_to_R_c2w_opencv(roll, pitch, yaw)
    c2w = np.eye(4)
    c2w[:3, :3] = R_c2w
    c2w[:3, 3] = center
    w2c = np.linalg.inv(c2w)
    return w2c[:3, :3], w2c[:3, 3]


def write_cameras_txt(path: Path, width: int, height: int, fx: float, fy: float, cx: float, cy: float):
    path.write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"1 PINHOLE {width} {height} {fx:.8f} {fy:.8f} {cx:.8f} {cy:.8f}\n",
        encoding="utf-8",
    )


def write_images_txt(
    path: Path,
    names: list[str],
    poses: np.ndarray,
    centers: np.ndarray,
    coordinate_system: str = "ecef",
):
    lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for i, (name, pose, c) in enumerate(zip(names, poses, centers), start=1):
        R_w2c, t_w2c = pose_to_w2c(pose, c, coordinate_system)
        q = rotmat2qvec(R_w2c)
        lines.append(
            f"{i} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} "
            f"{t_w2c[0]:.8f} {t_w2c[1]:.8f} {t_w2c[2]:.8f} 1 {name}"
        )
        lines.append("")  # empty POINTS2D line
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_points3d_xyz_rgb(path: Path, xyz: np.ndarray, rgb: np.ndarray):
    lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    for i in range(len(xyz)):
        x, y, z = xyz[i]
        r, g, b = rgb[i]
        lines.append(f"{i + 1} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 1.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_random_points3d(path: Path, centers: np.ndarray, n_pts: int = 100_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    lo = centers.min(axis=0) - 5.0
    hi = centers.max(axis=0) + 5.0
    # expand downward a bit (scene below drone)
    lo[2] -= 40.0
    hi[2] += 5.0
    xyz = rng.uniform(lo, hi, size=(n_pts, 3))
    rgb = rng.integers(0, 256, size=(n_pts, 3), dtype=np.int64)
    write_points3d_xyz_rgb(path, xyz, rgb)


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Sim3: dst ≈ s * R @ src + t. Returns (s, R, t)."""
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    var_s = (xs ** 2).sum() / n
    cov = (xs.T @ xd) / n
    u, sing, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1.0
    r = vt.T @ np.diag(d) @ u.T
    s = float(np.trace(np.diag(sing) @ np.diag(d)) / var_s)
    t = mu_d - s * r @ mu_s
    return s, r, t


def apply_sim3(xyz: np.ndarray, s: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (s * (r @ xyz.T).T) + t


def read_colmap_image_centers(images_txt: Path, prefer_prefix: str = "query_") -> dict[str, np.ndarray]:
    """Map normalized image name -> camera center in COLMAP world.

    If both query_/ref_ exist, keep prefer_prefix when set.
    """
    centers: dict[str, np.ndarray] = {}
    src_of: dict[str, str] = {}
    lines = images_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line or line.startswith("#"):
            i += 1
            continue
        parts = line.split()
        if len(parts) < 10:
            i += 1
            continue
        qvec = np.asarray([float(x) for x in parts[1:5]], dtype=np.float64)
        tvec = np.asarray([float(x) for x in parts[5:8]], dtype=np.float64)
        raw_name = parts[9]
        r_w2c = qvec_to_rotmat(qvec)
        c = -r_w2c.T @ tvec
        key = normalize_image_name(raw_name)
        take = key not in centers
        if not take and prefer_prefix:
            prev = src_of[key]
            if (not prev.startswith(prefer_prefix)) and raw_name.startswith(prefer_prefix):
                take = True
        if take:
            centers[key] = c
            src_of[key] = raw_name
        i += 2  # skip POINTS2D line
    return centers


def read_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz_list: list[tuple[float, float, float]] = []
    rgb_list: list[tuple[int, int, int]] = []
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(8)  # point3D_id
            xyz_list.append(struct.unpack("<ddd", f.read(24)))
            rgb_list.append(struct.unpack("<BBB", f.read(3)))
            f.read(8)  # error
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * track_len)
    return np.asarray(xyz_list, dtype=np.float64), np.asarray(rgb_list, dtype=np.int64)


def read_points3d_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz_list: list[list[float]] = []
    rgb_list: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        xyz_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        rgb_list.append([int(parts[4]), int(parts[5]), int(parts[6])])
    return np.asarray(xyz_list, dtype=np.float64), np.asarray(rgb_list, dtype=np.int64)


def load_sfm_points(model_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    bin_path = model_dir / "points3D.bin"
    txt_path = model_dir / "points3D.txt"
    if bin_path.is_file():
        return read_points3d_bin(bin_path)
    if txt_path.is_file():
        return read_points3d_txt(txt_path)
    raise FileNotFoundError(f"no points3D.bin/txt under {model_dir}")


def align_sfm_points_to_centers(
    model_dir: Path,
    target_names: list[str],
    target_centers: np.ndarray,
    prefer_prefix: str = "query_",
    max_points: int = 0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    images_txt = model_dir / "images.txt"
    if not images_txt.is_file():
        raise FileNotFoundError(f"missing {images_txt}")

    sfm_centers = read_colmap_image_centers(images_txt, prefer_prefix=prefer_prefix)
    name_to_idx = {n: i for i, n in enumerate(target_names)}
    common = [n for n in target_names if n in sfm_centers]
    if len(common) < 3:
        raise RuntimeError(
            f"need >=3 overlapping cameras for Sim3; got {len(common)} "
            f"(sfm={len(sfm_centers)}, target={len(target_names)})"
        )

    src = np.stack([sfm_centers[n] for n in common], axis=0)
    dst = np.stack([target_centers[name_to_idx[n]] for n in common], axis=0)
    s, r, t = umeyama_similarity(src, dst)
    aligned = apply_sim3(src, s, r, t)
    err = np.linalg.norm(aligned - dst, axis=1)
    rmse = float(np.sqrt((err ** 2).mean()))
    med = float(np.median(err))

    xyz, rgb = load_sfm_points(model_dir)
    xyz = apply_sim3(xyz, s, r, t)
    if max_points and len(xyz) > max_points:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(xyz), size=max_points, replace=False)
        pick.sort()
        xyz = xyz[pick]
        rgb = rgb[pick]

    meta = {
        "sfm_model": str(model_dir),
        "n_align_cameras": len(common),
        "sim3_scale": s,
        "sim3_R": r.tolist(),
        "sim3_t": t.tolist(),
        "align_rmse_m": rmse,
        "align_median_m": med,
        "align_p95_m": float(np.percentile(err, 95)),
        "n_points": int(len(xyz)),
    }
    print(
        f"SfM Sim3 alignment: n_cam={len(common)} scale={s:.6f} "
        f"RMSE={rmse:.3f}m med={med:.3f}m → {len(xyz)} points"
    )
    if rmse > 2.0:
        print(
            f"WARNING: Sim3 camera RMSE={rmse:.2f}m is high; "
            "poses may not match this SfM model (e.g. weak GT). "
            "Point init may still help, but geometry can be off."
        )
    return xyz, rgb, meta


def clear_stale_point_files(sparse: Path):
    """3DGS prefers points3D.ply if present; remove stale bin/ply after rewrite."""
    for name in ("points3D.ply", "points3D.bin"):
        p = sparse / name
        if p.is_file() or p.is_symlink():
            p.unlink()


def resolve_image(image_dir: Path, name: str) -> Path | None:
    src = image_dir / name
    if src.is_file():
        return src
    cands = list(image_dir.glob(Path(name).stem + ".*"))
    return cands[0] if cands else None


def filter_existing_images(
    image_dir: Path, names: list[str], poses: np.ndarray
) -> tuple[list[str], np.ndarray]:
    keep_names: list[str] = []
    keep_idx: list[int] = []
    missing: list[str] = []
    for i, name in enumerate(names):
        src = resolve_image(image_dir, name)
        if src is None:
            missing.append(name)
            continue
        keep_names.append(src.name)
        keep_idx.append(i)
    if missing:
        print(f"skip {len(missing)} poses without images, e.g. {missing[:5]}")
    if not keep_names:
        raise FileNotFoundError(f"no pose images found under {image_dir}")
    return keep_names, poses[np.asarray(keep_idx)]


def link_images(image_dir: Path, names: list[str], out_images: Path):
    out_images.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = resolve_image(image_dir, name)
        if src is None:
            raise FileNotFoundError(f"missing image {name} in {image_dir}")
        dst = out_images / src.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--poses", type=Path, required=True,
        help="name lon lat alt roll pitch yaw, or name x y z euler_x euler_y euler_z",
    )
    ap.add_argument("--images", type=Path, required=True, help="RGB folder")
    ap.add_argument("--out", type=Path, required=True, help="output scene root")
    ap.add_argument(
        "--intrinsics", type=Path, default=None,
        help="intrinsics_meta.json or RoMa-SfM query_intrinsics.txt",
    )
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument(
        "--coordinate-system",
        choices=("ecef", "wgs84", "normalized"),
        default="ecef",
        help="ecef/wgs84 input rows are WGS84 poses; normalized rows are local COLMAP c2w",
    )
    ap.add_argument("--num-points", type=int, default=100_000, help="random init count if no --sfm-model")
    ap.add_argument("--max-frames", type=int, default=0, help="0=all; else subsample evenly")
    ap.add_argument(
        "--sfm-model",
        type=Path,
        default=None,
        help="COLMAP model dir (images.txt + points3D.bin/txt); Sim3-align points into pose ENU",
    )
    ap.add_argument(
        "--sfm-prefer-prefix",
        type=str,
        default="query_",
        help="when ref_/query_ both exist, prefer this prefix for Sim3 (empty=first seen)",
    )
    ap.add_argument(
        "--max-sfm-points",
        type=int,
        default=0,
        help="subsample SfM points after align (0=keep all)",
    )
    args = ap.parse_args()

    names, poses = load_pose_txt(args.poses)
    names, poses = filter_existing_images(args.images, names, poses)
    if args.max_frames and args.max_frames < len(names):
        idx = np.linspace(0, len(names) - 1, args.max_frames, dtype=int)
        idx = sorted(set(idx.tolist()))
        names = [names[i] for i in idx]
        poses = poses[idx]

    with Image.open(resolve_image(args.images, names[0])) as sample:
        image_width, image_height = sample.size
    width, height, fx, fy, cx, cy = load_intrinsics(
        args.intrinsics, image_width, image_height
    )
    if (width, height) != (image_width, image_height):
        raise ValueError(
            f"intrinsics size {(width, height)} != RGB size {(image_width, image_height)}"
        )
    coordinate_system = "ecef" if args.coordinate_system == "wgs84" else args.coordinate_system
    origin = np.asarray(poses[0, :3], dtype=np.float64)
    if coordinate_system == "normalized":
        centers = np.asarray(poses[:, :3], dtype=np.float64).copy()
    else:
        centers = wgs84_to_enu(poses, *origin)

    sparse = args.out / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    link_images(args.images, names, args.out / "images")
    write_cameras_txt(sparse / "cameras.txt", args.width, args.height, fx, fy, cx, cy)
    write_images_txt(
        sparse / "images.txt", names, poses, centers,
        coordinate_system=coordinate_system,
    )

    clear_stale_point_files(sparse)
    points_meta: dict | None = None
    if args.sfm_model is not None:
        xyz, rgb, points_meta = align_sfm_points_to_centers(
            args.sfm_model,
            names,
            centers,
            prefer_prefix=args.sfm_prefer_prefix,
            max_points=args.max_sfm_points,
        )
        write_points3d_xyz_rgb(sparse / "points3D.txt", xyz, rgb)
        init_kind = "sfm_sim3"
    else:
        write_random_points3d(sparse / "points3D.txt", centers, n_pts=args.num_points)
        init_kind = "random"

    meta = {
        "coordinate_system": coordinate_system,
        "n_images": len(names),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "poses": str(args.poses),
        "images": str(args.images),
        "intrinsics": str(args.intrinsics) if args.intrinsics else None,
        "poses_fixed": True,
        "point_init": init_kind,
    }
    if coordinate_system == "normalized":
        meta["origin_xyz"] = origin.tolist()
    else:
        meta["origin_wgs84"] = origin.tolist()
    if points_meta is not None:
        meta["sfm_align"] = points_meta
    (args.out / "scene_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    n_pts = points_meta["n_points"] if points_meta else args.num_points
    print(f"wrote {args.out}  ({len(names)} images, fx={fx:.2f}, points={n_pts}, init={init_kind})")


if __name__ == "__main__":
    main()
