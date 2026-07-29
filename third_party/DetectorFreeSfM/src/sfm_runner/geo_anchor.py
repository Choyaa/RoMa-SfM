import json
import heapq
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import os.path as osp
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import h5py
import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation as Rotation

from src.utils.colmap.read_write_model import (
    Camera,
    Image,
    Point3D,
    qvec2rotmat,
    read_model,
    rotmat2qvec,
    write_model,
)


REFERENCE_K = np.array([[1348.0, 0.0, 960.0], [0.0, 1348.0, 540.0], [0.0, 0.0, 1.0]])
REFERENCE_SIZE = (1920, 1080)
MAX_ADAPTIVE_ANCHOR_DISTANCE_M = 2.0


@dataclass(frozen=True)
class _RefAnchorObservation:
    image_id: int
    point2D_idx: int
    image_name: str
    xy: np.ndarray
    camera: Camera
    xyz: np.ndarray
    confidence: float = 1.0


@dataclass
class _FastGeoTrack:
    refs: dict[int, _RefAnchorObservation] = field(default_factory=dict)
    queries: dict[int, int] = field(default_factory=dict)
    query_scores: dict[int, float] = field(default_factory=dict)


def is_enabled(cfg):
    return cfg is not None and bool(_cfg_get(cfg, "enable", False))


def _natural_sort_key(name):
    stem = osp.basename(name)
    if stem.startswith("query_"):
        stem = stem[len("query_") :]
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", stem)]


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _read_feature_keypoints(hfile, key):
    """Read feature coordinates using the convention declared by the H5 file.

    Legacy DetectorFreeSfM/RoMa-SfM files stored integer pixel corners and
    relied on readers adding 0.5.  Format-v2 RoMa-SfM files store confidence-
    weighted subpixel pixel-centre coordinates directly and declare an offset
    of zero.  Missing metadata intentionally preserves the legacy behavior.
    """

    offset = float(hfile.attrs.get("colmap_coordinate_offset", 0.5))
    return np.asarray(hfile[key][...], dtype=float) + offset


def _as_path(scene_dir, value, default):
    value = default if value is None else value
    if osp.isabs(value):
        return value
    return osp.join(scene_dir, value)


def wgs84_to_ecef(pos):
    import pyproj

    lon, lat, height = map(float, pos)
    transformer = pyproj.Transformer.from_crs(
        "EPSG:4326",
        {"proj": "geocent", "ellps": "WGS84", "datum": "WGS84"},
        always_xy=True,
    )
    return np.array(transformer.transform(lon, lat, height, radians=False), dtype=float)


def ecef_to_wgs84(pos):
    import pyproj

    x, y, z = map(float, pos)
    transformer = pyproj.Transformer.from_crs(
        {"proj": "geocent", "ellps": "WGS84", "datum": "WGS84"},
        "EPSG:4326",
        always_xy=True,
    )
    return np.array(transformer.transform(x, y, z, radians=False), dtype=float)


def rotation_enu_in_ecef(lon, lat):
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    up = np.array(
        [
            np.cos(lon_rad) * np.cos(lat_rad),
            np.sin(lon_rad) * np.cos(lat_rad),
            np.sin(lat_rad),
        ],
        dtype=float,
    )
    east = np.array([-np.sin(lon_rad), np.cos(lon_rad), 0.0], dtype=float)
    north = np.cross(up, east)
    rot = np.zeros((3, 3), dtype=float)
    rot[:, 0] = east
    rot[:, 1] = north
    rot[:, 2] = up
    return rot


def wgs84_euler_to_c2w_ecef(pose6):
    lon, lat, alt, roll, pitch, yaw = map(float, pose6)
    rot_pose_in_enu = Rotation.from_euler(
        "xyz", [pitch, roll, yaw], degrees=True
    ).as_matrix()
    rot = rotation_enu_in_ecef(lon, lat) @ rot_pose_in_enu
    rot[:, 1:3] *= -1
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rot
    transform[:3, 3] = wgs84_to_ecef([lon, lat, alt])
    return transform


def c2w_ecef_to_wgs84_euler(transform):
    rot_c2w = transform[:3, :3].copy()
    t_c2w = transform[:3, 3]
    lon, lat, alt = ecef_to_wgs84(t_c2w)
    rot_c2w[:, 1:3] *= -1
    rot_pose_in_enu = rotation_enu_in_ecef(lon, lat).T @ rot_c2w
    pitch, roll, yaw = Rotation.from_matrix(rot_pose_in_enu).as_euler(
        "xyz", degrees=True
    )
    return np.array([lon, lat, alt, roll, pitch, yaw], dtype=float)


def c2w_to_colmap(transform_c2w):
    rot_w2c = transform_c2w[:3, :3].T
    t_w2c = -rot_w2c @ transform_c2w[:3, 3]
    return rotmat2qvec(rot_w2c).reshape(4), t_w2c.reshape(3)


def colmap_to_c2w(qvec, tvec):
    rot_w2c = qvec2rotmat(qvec)
    rot_c2w = rot_w2c.T
    t_c2w = -rot_c2w @ tvec
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rot_c2w
    transform[:3, 3] = t_c2w
    return transform


def scale_reference_k(width, height, reference_k=None, reference_size=None):
    reference_k = REFERENCE_K if reference_k is None else np.array(reference_k, dtype=float)
    ref_w, ref_h = REFERENCE_SIZE if reference_size is None else reference_size
    scale_x = float(width) / float(ref_w)
    scale_y = float(height) / float(ref_h)
    k = reference_k.copy()
    k[0, 0] *= scale_x
    k[0, 2] *= scale_x
    k[1, 1] *= scale_y
    k[1, 2] *= scale_y
    return k


def pinhole_params_from_k(k):
    return np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], dtype=float)


class GeoAnchorScene:
    def __init__(self, scene_dir, cfg):
        self.scene_dir = scene_dir
        self.cfg = cfg
        self.reference_image_list_path = _as_path(
            scene_dir, _cfg_get(cfg, "reference_image_list", None), "reference_images.txt"
        )
        self.reference_pose_dir = _as_path(
            scene_dir, _cfg_get(cfg, "reference_pose_dir", None), "poses_wgs84"
        )
        self.reference_poses_path = _as_path(
            scene_dir, _cfg_get(cfg, "reference_poses_path", None), "reference_poses.txt"
        )
        self.query_prior_poses_path = _as_path(
            scene_dir, _cfg_get(cfg, "query_prior_poses_path", None), "query_prior_poses.txt"
        )
        self.image_dir = _as_path(scene_dir, _cfg_get(cfg, "image_dir", None), "images")
        self.depth_dir = _as_path(scene_dir, _cfg_get(cfg, "depth_dir", None), "depths")
        self.origin_path = _as_path(scene_dir, _cfg_get(cfg, "origin_path", None), "origin.txt")
        self.coordinate_system = str(_cfg_get(cfg, "coordinate_system", "ecef")).lower()
        if self.coordinate_system not in {"ecef", "normalized"}:
            raise ValueError(
                f"unsupported geo-anchor coordinate_system={self.coordinate_system!r}; "
                "expected 'ecef' or 'normalized'"
            )
        self.reference_k = np.array(_cfg_get(cfg, "reference_K", REFERENCE_K), dtype=float)
        self.reference_width = int(_cfg_get(cfg, "reference_width", REFERENCE_SIZE[0]))
        self.reference_height = int(_cfg_get(cfg, "reference_height", REFERENCE_SIZE[1]))
        self.query_camera_model = str(_cfg_get(cfg, "query_camera_model", "PINHOLE")).upper()
        self.share_query_camera = bool(_cfg_get(cfg, "share_query_camera", True))
        self.query_initial_distortion = np.array(
            _cfg_get(cfg, "query_initial_distortion", [0.0, 0.0, 0.0, 0.0]),
            dtype=float,
        )
        self.depth_scale = float(_cfg_get(cfg, "depth_scale", 1.0))
        self.min_depth = float(_cfg_get(cfg, "min_depth", 1e-6))
        max_depth = _cfg_get(cfg, "max_depth", None)
        self.max_depth = None if max_depth is None else float(max_depth)
        self.depth_qc_enable = bool(_cfg_get(cfg, "depth_qc_enable", True))
        self.depth_qc_patch_radius = int(_cfg_get(cfg, "depth_qc_patch_radius", 2))
        self.depth_qc_min_valid_neighbors = int(
            _cfg_get(cfg, "depth_qc_min_valid_neighbors", 5)
        )
        max_depth_local_ratio = _cfg_get(cfg, "max_depth_local_ratio", 0.15)
        self.max_depth_local_ratio = (
            None if max_depth_local_ratio is None else float(max_depth_local_ratio)
        )
        max_depth_local_abs = _cfg_get(cfg, "max_depth_local_abs", 30.0)
        self.max_depth_local_abs = (
            None if max_depth_local_abs is None else float(max_depth_local_abs)
        )
        max_depth_bilinear_ratio = _cfg_get(cfg, "max_depth_bilinear_ratio", 0.12)
        self.max_depth_bilinear_ratio = (
            None
            if max_depth_bilinear_ratio is None
            else float(max_depth_bilinear_ratio)
        )
        depth_qc_edge_margin_px = _cfg_get(cfg, "depth_qc_edge_margin_px", 8)
        self.depth_qc_edge_margin_px = (
            None if depth_qc_edge_margin_px is None else int(depth_qc_edge_margin_px)
        )
        self.depth_qc_require_valid_patch = bool(
            _cfg_get(cfg, "depth_qc_require_valid_patch", True)
        )
        depth_qc_min_brightness = _cfg_get(cfg, "depth_qc_min_brightness", None)
        self.depth_qc_min_brightness = (
            None
            if depth_qc_min_brightness is None
            else float(depth_qc_min_brightness)
        )
        if (
            self.depth_qc_min_brightness is not None
            and self.depth_qc_min_brightness < 0.0
        ):
            raise ValueError("depth_qc_min_brightness must be >= 0 or null")
        max_multi_ref_anchor_dist = _cfg_get(
            cfg, "max_multi_ref_anchor_dist", MAX_ADAPTIVE_ANCHOR_DISTANCE_M
        )
        self.max_multi_ref_anchor_dist = (
            None
            if max_multi_ref_anchor_dist is None
            else float(max_multi_ref_anchor_dist)
        )
        self.adaptive_anchor_dist = bool(
            _cfg_get(cfg, "adaptive_anchor_dist", True)
        )
        self.min_multi_ref_anchor_dist = float(
            _cfg_get(cfg, "min_multi_ref_anchor_dist", 0.1)
        )
        if self.min_multi_ref_anchor_dist < 0.1:
            raise ValueError(
                "min_multi_ref_anchor_dist must be >= 0.1 m for adaptive anchors"
            )
        if (
            self.max_multi_ref_anchor_dist is not None
            and self.max_multi_ref_anchor_dist > MAX_ADAPTIVE_ANCHOR_DISTANCE_M
        ):
            raise ValueError(
                "max_multi_ref_anchor_dist has a hard safety cap of "
                f"{MAX_ADAPTIVE_ANCHOR_DISTANCE_M} m, got "
                f"{self.max_multi_ref_anchor_dist}"
            )
        if (
            self.max_multi_ref_anchor_dist is not None
            and self.max_multi_ref_anchor_dist < self.min_multi_ref_anchor_dist
        ):
            raise ValueError(
                "max_multi_ref_anchor_dist must be >= min_multi_ref_anchor_dist"
            )
        self.anchor_pixel_tolerance = max(
            0.0, float(_cfg_get(cfg, "anchor_pixel_tolerance", 1.5))
        )
        self.anchor_relative_depth_tolerance = max(
            0.0,
            float(_cfg_get(cfg, "anchor_relative_depth_tolerance", 0.001)),
        )
        self.anchor_adaptive_growth = max(
            1.01, float(_cfg_get(cfg, "anchor_adaptive_growth", 2.0))
        )
        self.anchor_fusion_robust_loss = str(
            _cfg_get(cfg, "anchor_fusion_robust_loss", "soft_l1")
        ).lower()
        if self.anchor_fusion_robust_loss not in {
            "linear",
            "huber",
            "soft_l1",
            "cauchy",
        }:
            raise ValueError(
                "anchor_fusion_robust_loss must be one of "
                "linear|huber|soft_l1|cauchy"
            )
        self.anchor_fusion_max_nfev = max(
            1, int(_cfg_get(cfg, "anchor_fusion_max_nfev", 5))
        )
        self.use_anchor_ba_weights = bool(
            _cfg_get(cfg, "use_anchor_ba_weights", True)
        )
        self.anchor_min_ba_weight = float(
            np.clip(_cfg_get(cfg, "anchor_min_ba_weight", 0.05), 1e-6, 1.0)
        )
        self.anchor_uncertainty_floor_m = max(
            1e-6, float(_cfg_get(cfg, "anchor_uncertainty_floor_m", 0.02))
        )
        self.drop_unanchored_points = bool(_cfg_get(cfg, "drop_unanchored_points", True))
        self._depth_cache = {}
        self._depth_valid_mask_cache = {}
        self._reference_brightness_cache = {}
        self.clamp_query_roll_zero_enabled = bool(
            _cfg_get(cfg, "clamp_query_roll_zero", False)
        )
        self.use_prior_init = bool(_cfg_get(cfg, "use_prior_init", True))
        self.skip_point_triangulation = bool(
            _cfg_get(cfg, "skip_point_triangulation", False)
        )
        self.reference_only_tracks = bool(_cfg_get(cfg, "reference_only_tracks", True))
        self.link_max_reproj_px = float(_cfg_get(cfg, "link_max_reproj_px", 5.0))
        self.link_use_prior_reproj_filter = bool(
            _cfg_get(cfg, "link_use_prior_reproj_filter", False)
        )
        self.link_query_query = bool(_cfg_get(cfg, "link_query_query", True))
        self.link_query_query_min_confidence = float(
            np.clip(
                _cfg_get(cfg, "link_query_query_min_confidence", 0.1),
                0.0,
                1.0,
            )
        )
        self.link_query_query_max_matches_per_pair = max(
            0,
            int(_cfg_get(cfg, "link_query_query_max_matches_per_pair", 500)),
        )
        self.link_max_query_observations = max(
            1, int(_cfg_get(cfg, "link_max_query_observations", 16))
        )
        self.link_min_ref_observations = max(
            2, int(_cfg_get(cfg, "link_min_ref_observations", 2))
        )
        self.link_max_ref_observations = max(
            self.link_min_ref_observations,
            int(_cfg_get(cfg, "link_max_ref_observations", 8)),
        )
        self.link_max_tracks_per_query = max(
            0, int(_cfg_get(cfg, "link_max_tracks_per_query", 2000))
        )
        self.link_workers = max(1, int(_cfg_get(cfg, "link_workers", 1)))
        self.link_grid_rows = max(1, int(_cfg_get(cfg, "link_grid_rows", 12)))
        self.link_grid_cols = max(1, int(_cfg_get(cfg, "link_grid_cols", 16)))
        self.fast_lazy_ref_points = bool(_cfg_get(cfg, "fast_lazy_ref_points", True))
        self.fast_compact_observations = bool(
            _cfg_get(cfg, "fast_compact_observations", True)
        )
        self.fast_build_database = bool(_cfg_get(cfg, "fast_build_database", False))
        self.allow_insufficient_constraints = bool(
            _cfg_get(cfg, "allow_insufficient_constraints", False)
        )
        self.ba_min_query_observations = max(
            1, int(_cfg_get(cfg, "ba_min_query_observations", 30))
        )

        self.reference_names = self._load_reference_names()
        self.reference_poses = self._load_reference_poses()
        self.query_prior_poses = self._load_query_prior_poses()
        self.origin = self._load_or_make_origin()
        self.reference_transforms_local = {
            name: self._pose_to_local_transform(pose)
            for name, pose in self.reference_poses.items()
        }

    def _pose_for_query_init(self, pose6):
        """Copy prior pose; optionally force roll=0 (drone body/gimbal assumption)."""
        pose = np.asarray(pose6, dtype=float).copy()
        if self.clamp_query_roll_zero_enabled:
            pose[3] = 0.0
        return pose

    def _load_reference_names(self):
        if not osp.exists(self.reference_image_list_path):
            raise FileNotFoundError(self.reference_image_list_path)
        with open(self.reference_image_list_path, "r") as f:
            names = [line.strip() for line in f.readlines() if line.strip()]
        return set(osp.basename(name) for name in names)

    def _load_reference_poses(self):
        poses = {}
        if osp.exists(self.reference_poses_path):
            with open(self.reference_poses_path, "r") as f:
                for line in f.readlines():
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    tokens = line.split()
                    if len(tokens) == 6:
                        raise ValueError(
                            "reference_poses.txt rows must include image name plus 6 pose values"
                        )
                    name = osp.basename(tokens[0])
                    poses[name] = np.array(tokens[1:7], dtype=float)
        for name in self.reference_names:
            if name in poses:
                continue
            stem = osp.splitext(name)[0]
            pose_path = osp.join(self.reference_pose_dir, f"{stem}.txt")
            if not osp.exists(pose_path):
                raise FileNotFoundError(f"Missing WGS84 pose for reference image {name}")
            poses[name] = np.loadtxt(pose_path).reshape(-1)[:6].astype(float)
        return poses

    def _load_query_prior_poses(self):
        poses = {}
        if not osp.exists(self.query_prior_poses_path):
            return poses
        with open(self.query_prior_poses_path, "r") as f:
            for line in f.readlines():
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                tokens = line.split()
                name = osp.basename(tokens[0])
                poses[name] = np.array(tokens[1:7], dtype=float)
        return poses

    def _load_or_make_origin(self):
        if self.coordinate_system == "normalized":
            if osp.exists(self.origin_path):
                return np.loadtxt(self.origin_path).reshape(3).astype(float)
            return np.zeros(3, dtype=float)
        if osp.exists(self.origin_path):
            return np.loadtxt(self.origin_path).reshape(3).astype(float)
        first_name = sorted(self.reference_names)[0]
        return wgs84_to_ecef(self.reference_poses[first_name][:3])

    def _pose_to_local_transform(self, pose):
        if self.coordinate_system == "normalized":
            transform = np.eye(4, dtype=float)
            # normalized CityGaussian poses are local xyz + xyz Euler angles;
            # unlike ECEF poses, the translation must not be interpreted as
            # longitude/latitude/altitude.
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.asarray(pose[3:6], dtype=float), degrees=True
            ).as_matrix()
            transform[:3, 3] = np.asarray(pose[:3], dtype=float)
            transform[:3, 3] -= self.origin
            return transform
        transform = wgs84_euler_to_c2w_ecef(pose)
        transform[:3, 3] -= self.origin
        return transform

    def is_reference(self, image_name):
        return osp.basename(image_name) in self.reference_names

    def _camera_from_k(self, camera_id, width, height, k, model):
        # RoMa/depth coordinates use OpenCV's integer pixel-centre convention,
        # while imported COLMAP observations are shifted by +0.5.  Shift the
        # principal point as well so projection and observation coordinates
        # remain in the same convention.  Depth sampling below still uses
        # ``xy_colmap - 0.5``.
        k = np.asarray(k, dtype=float).copy()
        k[0, 2] += 0.5
        k[1, 2] += 0.5
        if model == "PINHOLE":
            return Camera(
                id=camera_id,
                model="PINHOLE",
                width=width,
                height=height,
                params=pinhole_params_from_k(k),
            )
        if model == "OPENCV":
            return Camera(
                id=camera_id,
                model="OPENCV",
                width=width,
                height=height,
                params=np.array(
                    [
                        k[0, 0],
                        k[1, 1],
                        k[0, 2],
                        k[1, 2],
                        *self.query_initial_distortion[:4],
                    ],
                    dtype=float,
                ),
            )
        raise NotImplementedError(f"Unsupported geo-anchor camera model: {model}")

    def get_camera(self, image_path, camera_id):
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(image_path)
        height, width = image.shape[:2]
        if self.is_reference(image_path):
            k = self.reference_k
            model = "PINHOLE"
        else:
            k = scale_reference_k(
                width,
                height,
                self.reference_k,
                (self.reference_width, self.reference_height),
            )
            model = self.query_camera_model
        return self._camera_from_k(camera_id, width, height, k, model)

    def write_intrinsics(self, image_list, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        camera_groups = []
        for image_path in image_list:
            name = osp.basename(image_path)
            camera = self.get_camera(image_path, 1)
            stem = osp.splitext(name)[0]
            with open(osp.join(output_dir, f"{stem}.txt"), "w") as f:
                f.write("# COLMAP_CAMERA\n")
                params = " ".join(str(float(v)) for v in camera.params)
                f.write(f"{camera.model} {camera.width} {camera.height} {params}\n")
            if self.is_reference(name) or not self.share_query_camera:
                camera_groups.append((name, f"image:{name}"))
            else:
                camera_groups.append((name, "query:shared"))
        with open(osp.join(output_dir, "camera_groups.txt"), "w") as f:
            for name, group in camera_groups:
                f.write(f"{name} {group}\n")

    def build_reference_model(self, image_list, image_ids, output_dir, features_path=None):
        cameras = {}
        images = {}
        points3D = {}
        keypoints = {}
        if features_path is not None:
            with h5py.File(str(features_path), "r") as hfile:
                for name in self.reference_names:
                    if name in hfile:
                        keypoints[name] = _read_feature_keypoints(hfile, name)
        next_point3D_id = 1
        for image_path in image_list:
            name = osp.basename(image_path)
            if name not in self.reference_names:
                continue
            image_id = image_ids[name]
            camera = self.get_camera(image_path, image_id)
            cameras[camera.id] = camera
            qvec, tvec = c2w_to_colmap(self.reference_transforms_local[name])
            xys = keypoints.get(name, np.zeros((0, 2), dtype=float))
            point3D_ids = np.full(xys.shape[0], -1, dtype=int)
            for point2D_idx, xy in enumerate(xys):
                xyz = self.backproject_reference_observation(name, xy, camera)
                if xyz is None:
                    continue
                point3D_ids[point2D_idx] = next_point3D_id
                points3D[next_point3D_id] = Point3D(
                    id=next_point3D_id,
                    xyz=xyz,
                    rgb=np.array([0, 0, 0], dtype=np.uint8),
                    error=0.0,
                    image_ids=np.array([image_id], dtype=int),
                    point2D_idxs=np.array([point2D_idx], dtype=int),
                )
                next_point3D_id += 1
            images[image_id] = Image(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera.id,
                name=name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        write_model(cameras, images, points3D, output_dir, ext=".bin")
        write_model(cameras, images, points3D, output_dir, ext=".txt")

    def build_prior_init_model(self, image_list, image_ids, output_dir, features_path=None):
        """Initial COLMAP model: all ref/query images at known poses; ref keypoints get depth 3D."""
        cameras = {}
        images = {}
        points3D = {}
        keypoints = {}
        # In lazy fast mode the linker reads feature coordinates directly from
        # HDF5.  Keeping every RoMa keypoint in this temporary model used to
        # turn images.bin into a multi-GB file that was immediately read back
        # and compacted.  Pose/camera-only images are sufficient here.
        create_ref_singletons = not (
            self.skip_point_triangulation and self.fast_lazy_ref_points
        )
        if features_path is not None and create_ref_singletons:
            with h5py.File(str(features_path), "r") as hfile:
                for image_path in image_list:
                    name = osp.basename(image_path)
                    h5_key = name
                    if h5_key not in hfile and name.startswith("query_"):
                        h5_key = name[len("query_") :]
                    if h5_key not in hfile and name.startswith("ref_"):
                        h5_key = name[len("ref_") :]
                    if h5_key in hfile:
                        keypoints[name] = _read_feature_keypoints(hfile, h5_key)

        next_point3D_id = 1
        query_camera = None
        for image_path in image_list:
            name = osp.basename(image_path)
            image_id = image_ids[name]
            if self.is_reference(name) or not self.share_query_camera:
                camera = self.get_camera(image_path, image_id)
                cameras[camera.id] = camera
            else:
                if query_camera is None:
                    query_camera = self.get_camera(image_path, image_id)
                    cameras[query_camera.id] = query_camera
                camera = query_camera

            # In fast geo-anchor mode the pair matcher, not COLMAP triangulation,
            # builds the tracks.  Do not materialize one Point3D per reference
            # keypoint here: the linker below lazily creates only query-visible,
            # multi-reference-consistent tracks.
            if self.is_reference(name):
                qvec, tvec = c2w_to_colmap(self.reference_transforms_local[name])
            else:
                prior_key = name
                if prior_key not in self.query_prior_poses and name.startswith("query_"):
                    prior_key = name[len("query_") :]
                if prior_key not in self.query_prior_poses:
                    raise FileNotFoundError(f"Missing query prior pose for {name}")
                qvec, tvec = c2w_to_colmap(
                    self.pose_to_local_transform(
                        self._pose_for_query_init(self.query_prior_poses[prior_key])
                    )
                )

            xys = keypoints.get(name, np.zeros((0, 2), dtype=float))
            point3D_ids = np.full(xys.shape[0], -1, dtype=int)
            if self.is_reference(name) and create_ref_singletons:
                for point2D_idx, xy in enumerate(xys):
                    xyz = self.backproject_reference_observation(name, xy, camera)
                    if xyz is None:
                        continue
                    point3D_ids[point2D_idx] = next_point3D_id
                    points3D[next_point3D_id] = Point3D(
                        id=next_point3D_id,
                        xyz=xyz,
                        rgb=np.array([0, 0, 0], dtype=np.uint8),
                        error=0.0,
                        image_ids=np.array([image_id], dtype=int),
                        point2D_idxs=np.array([point2D_idx], dtype=int),
                    )
                    next_point3D_id += 1

            images[image_id] = Image(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera.id,
                name=name,
                xys=xys,
                point3D_ids=point3D_ids,
            )

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        write_model(cameras, images, points3D, output_dir, ext=".bin")
        # The lazy full-scene model can still contain many unassigned RoMa 2D
        # observations.  Avoid a multi-GB temporary text dump; the linker writes
        # compact bin+txt models after retaining accepted tracks only.
        if create_ref_singletons:
            write_model(cameras, images, points3D, output_dir, ext=".txt")
        logger.info(
            f"Built prior-init model with {len(images)} images "
            f"({len(self.reference_names)} ref, {len(images) - len(self.reference_names)} query) "
            f"and {len(points3D)} prebuilt ref depth anchors"
            f"{' (lazy fast-track construction)' if not create_ref_singletons else ''}."
        )

    def _load_depth(self, image_name):
        stem = osp.splitext(osp.basename(image_name))[0]
        candidates = [
            osp.join(self.depth_dir, f"{stem}.npy"),
            osp.join(self.depth_dir, f"{stem}.h5"),
            osp.join(self.depth_dir, f"{stem}.png"),
            osp.join(self.depth_dir, f"{stem}.tif"),
            osp.join(self.depth_dir, f"{stem}.tiff"),
        ]
        for path in candidates:
            if not osp.exists(path):
                continue
            if path.endswith(".npy"):
                return np.load(path).astype(np.float32) * self.depth_scale
            if path.endswith(".h5"):
                with h5py.File(path, "r") as f:
                    key = "depth" if "depth" in f else list(f.keys())[0]
                    return f[key].__array__().astype(np.float32) * self.depth_scale
            depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if depth is None:
                raise FileNotFoundError(path)
            return depth.astype(np.float32) * self.depth_scale
        raise FileNotFoundError(f"Missing depth for reference image {image_name}")

    def _load_depth_cached(self, image_name):
        key = osp.basename(image_name)
        if key not in self._depth_cache:
            self._depth_cache[key] = self._load_depth(image_name)
        return self._depth_cache[key]

    def _load_depth_valid_mask_cached(self, image_name, depth):
        key = osp.basename(image_name)
        if key not in self._depth_valid_mask_cache:
            valid = self._depth_valid_mask(depth)
            if self.depth_qc_min_brightness is not None:
                brightness = self._load_reference_brightness_cached(image_name, depth.shape)
                valid &= brightness > self.depth_qc_min_brightness
            self._depth_valid_mask_cache[key] = valid
        return self._depth_valid_mask_cache[key]

    def _load_reference_brightness_cached(self, image_name, depth_shape):
        """Return mean RGB intensity used to reject empty rendered background.

        CityGaussian can emit finite positive depth for near-black sky / empty
        Gaussian pixels.  Depth-only QC therefore cannot distinguish those
        samples from real geometry.  This mirrors PiLoT CityGaussian's
        ``black_bg_thresh`` rule and is deliberately opt-in so ordinary camera
        images and existing ECEF scenes are unaffected.
        """
        key = osp.basename(image_name)
        if key not in self._reference_brightness_cache:
            path = osp.join(self.image_dir, key)
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(
                    f"Missing reference RGB image for background depth QC: {path}"
                )
            if image.shape[:2] != tuple(depth_shape):
                raise ValueError(
                    "Reference RGB/depth size mismatch for "
                    f"{key}: image={image.shape[:2]}, depth={tuple(depth_shape)}"
                )
            self._reference_brightness_cache[key] = image.astype(np.float32).mean(
                axis=2
            )
        return self._reference_brightness_cache[key]

    def _depth_valid_mask(self, depth):
        valid = np.isfinite(depth) & (depth > self.min_depth)
        if self.max_depth is not None:
            valid &= depth <= self.max_depth
        return valid

    def _passes_depth_qc(self, depth, x, y, value, bilinear_patch, valid=None):
        if not self.depth_qc_enable:
            return True

        if valid is None:
            valid = self._depth_valid_mask(depth)
        radius = self.depth_qc_patch_radius
        xi, yi = int(round(x)), int(round(y))
        y0, y1 = max(0, yi - radius), min(depth.shape[0], yi + radius + 1)
        x0, x1 = max(0, xi - radius), min(depth.shape[1], xi + radius + 1)
        local_patch = depth[y0:y1, x0:x1]
        local_valid = valid[y0:y1, x0:x1]
        n_valid = int(np.count_nonzero(local_valid))
        if n_valid < self.depth_qc_min_valid_neighbors:
            return False

        local_values = local_patch[local_valid]
        median_depth = float(np.median(local_values))
        if self.max_depth_local_abs is not None:
            if abs(value - median_depth) > self.max_depth_local_abs:
                return False
        if self.max_depth_local_ratio is not None and median_depth > 0:
            if abs(value - median_depth) / median_depth > self.max_depth_local_ratio:
                return False

        if self.max_depth_bilinear_ratio is not None:
            bilinear_valid = bilinear_patch[self._depth_valid_mask(bilinear_patch)]
            if bilinear_valid.size < 2:
                return False
            min_depth = float(np.min(bilinear_valid))
            max_depth = float(np.max(bilinear_valid))
            if min_depth <= 0:
                return False
            if max_depth / min_depth - 1.0 > self.max_depth_bilinear_ratio:
                return False

        return True

    def _inside_depth_edge_margin(self, x: float, y: float, depth_shape: tuple[int, int]) -> bool:
        """Reject samples too close to the depth map border (often invalid / padded)."""
        margin = self.depth_qc_edge_margin_px
        if margin is None or margin <= 0:
            return True
        h, w = depth_shape
        return margin <= x < (w - 1 - margin) and margin <= y < (h - 1 - margin)

    def sample_depth(self, image_name, xy):
        depth = self._load_depth_cached(image_name)
        valid_mask = self._load_depth_valid_mask_cached(image_name, depth)
        x, y = float(xy[0]) - 0.5, float(xy[1]) - 0.5
        if x < 0 or y < 0 or x >= depth.shape[1] - 1 or y >= depth.shape[0] - 1:
            return None
        if not self._inside_depth_edge_margin(x, y, depth.shape):
            return None
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        dx, dy = x - x0, y - y0
        patch = depth[y0 : y0 + 2, x0 : x0 + 2]
        if patch.shape != (2, 2):
            return None
        if self.depth_qc_require_valid_patch:
            if not np.all(valid_mask[y0 : y0 + 2, x0 : x0 + 2]):
                return None
        value = (
            patch[0, 0] * (1 - dx) * (1 - dy)
            + patch[0, 1] * dx * (1 - dy)
            + patch[1, 0] * (1 - dx) * dy
            + patch[1, 1] * dx * dy
        )
        if not np.isfinite(value) or value <= self.min_depth:
            return None
        if self.max_depth is not None and value > self.max_depth:
            return None
        if not self._passes_depth_qc(
            depth, x, y, float(value), patch, valid=valid_mask
        ):
            return None
        return float(value)

    def backproject_reference_observation(self, image_name, xy, camera):
        depth = self.sample_depth(image_name, xy)
        if depth is None:
            return None
        fx, fy, cx, cy = camera.params
        pixel = np.array([(xy[0] - cx) / fx, (xy[1] - cy) / fy, 1.0])
        point_cam = depth * pixel
        transform = self.reference_transforms_local[osp.basename(image_name)]
        return transform[:3, :3] @ point_cam + transform[:3, 3]

    def backproject_reference_observations(self, image_name, xys, camera):
        """Vectorized equivalent of ``backproject_reference_observation``.

        The multi-ref linker evaluates millions of candidate reference
        observations.  Doing the same 2x2 interpolation and 5x5 depth-QC
        work one Python call at a time dominates full-scene runtime.  This
        routine preserves the scalar acceptance tests, but evaluates all
        observations from one q-ref pair with NumPy.

        Returns an ``(N, 3)`` array (undefined rows are NaN) and an ``(N,)``
        validity mask.
        """
        xys = np.asarray(xys, dtype=float).reshape(-1, 2)
        n = len(xys)
        xyz = np.full((n, 3), np.nan, dtype=float)
        accepted = np.zeros(n, dtype=bool)
        if n == 0:
            return xyz, accepted

        depth = self._load_depth_cached(image_name)
        depth_valid = self._load_depth_valid_mask_cached(image_name, depth)
        height, width = depth.shape
        x = xys[:, 0] - 0.5
        y = xys[:, 1] - 0.5
        candidate = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0.0)
            & (y >= 0.0)
            & (x < width - 1)
            & (y < height - 1)
        )
        margin = self.depth_qc_edge_margin_px
        if margin is not None and margin > 0:
            candidate &= (
                (x >= margin)
                & (x < width - 1 - margin)
                & (y >= margin)
                & (y < height - 1 - margin)
            )
        rows = np.flatnonzero(candidate)
        if rows.size == 0:
            return xyz, accepted

        xs = x[rows]
        ys = y[rows]
        x0 = np.floor(xs).astype(np.int64)
        y0 = np.floor(ys).astype(np.int64)
        dx = xs - x0
        dy = ys - y0
        patch = np.column_stack(
            (
                depth[y0, x0],
                depth[y0, x0 + 1],
                depth[y0 + 1, x0],
                depth[y0 + 1, x0 + 1],
            )
        )
        patch_valid = np.column_stack(
            (
                depth_valid[y0, x0],
                depth_valid[y0, x0 + 1],
                depth_valid[y0 + 1, x0],
                depth_valid[y0 + 1, x0 + 1],
            )
        )
        values = (
            patch[:, 0] * (1.0 - dx) * (1.0 - dy)
            + patch[:, 1] * dx * (1.0 - dy)
            + patch[:, 2] * (1.0 - dx) * dy
            + patch[:, 3] * dx * dy
        )
        keep = np.isfinite(values) & (values > self.min_depth)
        if self.max_depth is not None:
            keep &= values <= self.max_depth
        if self.depth_qc_require_valid_patch:
            keep &= np.all(patch_valid, axis=1)

        if self.depth_qc_enable:
            # The edge-margin normally makes all windows full-sized.  Retain
            # exact scalar behavior for custom configs that allow samples too
            # close to a border for the configured local-QC radius.
            radius = self.depth_qc_patch_radius
            xi = np.rint(xs).astype(np.int64)
            yi = np.rint(ys).astype(np.int64)
            full_window = (
                (xi - radius >= 0)
                & (xi + radius < width)
                & (yi - radius >= 0)
                & (yi + radius < height)
            )
            full_rows = np.flatnonzero(full_window)
            if full_rows.size:
                offsets = np.arange(-radius, radius + 1, dtype=np.int64)
                local_y = yi[full_rows, None, None] + offsets[None, :, None]
                local_x = xi[full_rows, None, None] + offsets[None, None, :]
                local_values = depth[local_y, local_x].reshape(len(full_rows), -1)
                local_valid = depth_valid[local_y, local_x].reshape(
                    len(full_rows), -1
                )
                n_valid = np.count_nonzero(local_valid, axis=1)
                local_keep = n_valid >= self.depth_qc_min_valid_neighbors
                eval_rows = np.flatnonzero(local_keep)
                if eval_rows.size:
                    masked_values = np.where(
                        local_valid[eval_rows], local_values[eval_rows], np.nan
                    )
                    median_depth = np.nanmedian(masked_values, axis=1)
                    sample_values = values[full_rows[eval_rows]]
                    if self.max_depth_local_abs is not None:
                        local_keep[eval_rows] &= (
                            np.abs(sample_values - median_depth)
                            <= self.max_depth_local_abs
                        )
                    if self.max_depth_local_ratio is not None:
                        positive = median_depth > 0.0
                        ratio_ok = np.zeros(len(eval_rows), dtype=bool)
                        ratio_ok[positive] = (
                            np.abs(sample_values[positive] - median_depth[positive])
                            / median_depth[positive]
                            <= self.max_depth_local_ratio
                        )
                        local_keep[eval_rows] &= ratio_ok
                keep[full_rows] &= local_keep

            partial_rows = np.flatnonzero(~full_window)
            for local_row in partial_rows:
                if not keep[local_row]:
                    continue
                scalar_patch = patch[local_row].reshape(2, 2)
                if not self._passes_depth_qc(
                    depth,
                    float(xs[local_row]),
                    float(ys[local_row]),
                    float(values[local_row]),
                    scalar_patch,
                    valid=depth_valid,
                ):
                    keep[local_row] = False

            if self.max_depth_bilinear_ratio is not None:
                n_bilinear_valid = np.count_nonzero(patch_valid, axis=1)
                min_patch = np.min(
                    np.where(patch_valid, patch, np.inf), axis=1
                )
                max_patch = np.max(
                    np.where(patch_valid, patch, -np.inf), axis=1
                )
                keep &= (
                    (n_bilinear_valid >= 2)
                    & (min_patch > 0.0)
                    & (max_patch / min_patch - 1.0 <= self.max_depth_bilinear_ratio)
                )

        kept_local = np.flatnonzero(keep)
        if kept_local.size == 0:
            return xyz, accepted
        kept_rows = rows[kept_local]
        kept_values = values[kept_local]
        fx, fy, cx, cy = camera.params[:4]
        point_cam = np.column_stack(
            (
                kept_values * (xys[kept_rows, 0] - cx) / fx,
                kept_values * (xys[kept_rows, 1] - cy) / fy,
                kept_values,
            )
        )
        transform = self.reference_transforms_local[osp.basename(image_name)]
        xyz[kept_rows] = point_cam @ transform[:3, :3].T + transform[:3, 3]
        accepted[kept_rows] = True
        return xyz, accepted

    def project_reference_point(self, image_name, xyz, camera):
        transform = self.reference_transforms_local[osp.basename(image_name)]
        xyz_cam = transform[:3, :3].T @ (xyz - transform[:3, 3])
        if xyz_cam[2] <= 0:
            return None
        fx, fy, cx, cy = camera.params[:4]
        return np.array(
            [
                fx * xyz_cam[0] / xyz_cam[2] + cx,
                fy * xyz_cam[1] / xyz_cam[2] + cy,
            ],
            dtype=float,
        )

    def pose_to_local_transform(self, pose):
        if self.coordinate_system == "normalized":
            transform = np.eye(4, dtype=float)
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.asarray(pose[3:6], dtype=float), degrees=True
            ).as_matrix()
            transform[:3, 3] = np.asarray(pose[:3], dtype=float) - self.origin
            return transform
        transform = wgs84_euler_to_c2w_ecef(pose)
        transform[:3, 3] -= self.origin
        return transform

    def _query_prior_key(self, image_name):
        if image_name in self.query_prior_poses:
            return image_name
        if image_name.startswith("query_"):
            stripped = image_name[len("query_") :]
            if stripped in self.query_prior_poses:
                return stripped
        return image_name

    def apply_query_priors(self, model_dir):
        if len(self.query_prior_poses) == 0:
            return
        cameras, images, points3D = read_model(model_dir, ext=".bin")
        updated = 0
        for image_id, image in list(images.items()):
            image_name = osp.basename(image.name)
            if image_name in self.reference_names:
                continue
            prior_key = self._query_prior_key(image_name)
            if prior_key not in self.query_prior_poses:
                continue
            qvec, tvec = c2w_to_colmap(
                self.pose_to_local_transform(
                    self._pose_for_query_init(self.query_prior_poses[prior_key])
                )
            )
            images[image_id] = Image(
                id=image.id,
                qvec=qvec,
                tvec=tvec,
                camera_id=image.camera_id,
                name=image.name,
                xys=image.xys,
                point3D_ids=image.point3D_ids,
            )
            updated += 1
        write_model(cameras, images, points3D, model_dir, ext=".bin")
        write_model(cameras, images, points3D, model_dir, ext=".txt")
        logger.info(
            f"Applied query pose priors to {updated} registered images"
            f"{' (roll forced to 0)' if self.clamp_query_roll_zero_enabled else ''}."
        )

    def ensure_all_images_in_ba(self, model_dir, image_list, features_path=None):
        """Keep every expected image in the model so BA covers the full query set."""
        n_pruned = prune_stale_colmap_images(model_dir, image_list)
        cameras, images, points3D = read_model(model_dir, ext=".bin")
        expected = {osp.basename(path): path for path in image_list}
        present = {osp.basename(image.name) for image in images.values()}
        missing = sorted(set(expected) - present)
        if len(missing) == 0:
            if n_pruned:
                logger.info(
                    f"All {len(expected)} images are present in COLMAP model for BA "
                    f"(pruned {n_pruned} stale images)."
                )
            else:
                logger.info(f"All {len(expected)} images are present in COLMAP model for BA.")
            return n_pruned

        keypoints = {}
        if features_path is not None:
            with h5py.File(str(features_path), "r") as hfile:
                for name in missing:
                    h5_key = name
                    if h5_key not in hfile and name.startswith("query_"):
                        h5_key = name[len("query_") :]
                    if h5_key not in hfile and name.startswith("ref_"):
                        h5_key = name[len("ref_") :]
                    if h5_key in hfile:
                        keypoints[name] = _read_feature_keypoints(hfile, h5_key)

        next_image_id = max(images.keys()) + 1 if len(images) > 0 else 1
        query_camera = None
        for camera in cameras.values():
            if camera.model == self.query_camera_model:
                query_camera = camera
                break

        for name in missing:
            image_path = expected[name]
            if self.is_reference(name) or not self.share_query_camera:
                camera = self.get_camera(image_path, next_image_id)
                cameras[camera.id] = camera
                camera_id = camera.id
            else:
                if query_camera is None:
                    query_camera = self.get_camera(image_path, next_image_id)
                    cameras[query_camera.id] = query_camera
                camera_id = query_camera.id

            if self.is_reference(name):
                qvec, tvec = c2w_to_colmap(self.reference_transforms_local[name])
            else:
                prior_key = self._query_prior_key(name)
                if prior_key not in self.query_prior_poses:
                    raise FileNotFoundError(f"Missing query prior pose for {name}")
                qvec, tvec = c2w_to_colmap(
                    self.pose_to_local_transform(
                        self._pose_for_query_init(self.query_prior_poses[prior_key])
                    )
                )

            xys = keypoints.get(name, np.zeros((0, 2), dtype=float))
            images[next_image_id] = Image(
                id=next_image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=name,
                xys=xys,
                point3D_ids=np.full(xys.shape[0], -1, dtype=int),
            )
            next_image_id += 1

        write_model(cameras, images, points3D, model_dir, ext=".bin")
        write_model(cameras, images, points3D, model_dir, ext=".txt")
        logger.warning(
            f"Added {len(missing)} missing images into COLMAP model so they still join BA."
        )
        return len(missing)

    def clamp_query_roll_zero(self, model_dir):
        if not self.clamp_query_roll_zero_enabled:
            return
        cameras, images, points3D = read_model(model_dir, ext=".bin")
        updated = 0
        for image_id, image in list(images.items()):
            image_name = osp.basename(image.name)
            if image_name in self.reference_names:
                continue
            transform = colmap_to_c2w(image.qvec, image.tvec)
            transform[:3, 3] += self.origin
            if self.coordinate_system == "normalized":
                pose = np.concatenate(
                    [transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)]
                )
                pose[3] = 0.0
            else:
                pose = c2w_ecef_to_wgs84_euler(transform)
                pose[3] = 0.0
            qvec, tvec = c2w_to_colmap(self.pose_to_local_transform(pose))
            images[image_id] = Image(
                id=image.id,
                qvec=qvec,
                tvec=tvec,
                camera_id=image.camera_id,
                name=image.name,
                xys=image.xys,
                point3D_ids=image.point3D_ids,
            )
            updated += 1
        write_model(cameras, images, points3D, model_dir, ext=".bin")
        write_model(cameras, images, points3D, model_dir, ext=".txt")
        logger.info(f"Clamped query roll to zero for {updated} images.")

    def write_metadata(self, output_dir):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        np.savetxt(osp.join(output_dir, "geo_origin.txt"), self.origin)
        with open(osp.join(output_dir, "geo_reference_images.txt"), "w") as f:
            for name in sorted(self.reference_names):
                f.write(f"{name}\n")
        with open(osp.join(output_dir, "fixed_images.txt"), "w") as f:
            for name in sorted(self.reference_names):
                f.write(f"{name}\n")
        with open(osp.join(output_dir, "geo_anchor_meta.json"), "w") as f:
            json.dump(
                {
                    "reference_images": sorted(self.reference_names),
                    "origin": self.origin.tolist(),
                },
                f,
                indent=2,
            )

    def export_query_poses(self, model_dir, image_list, output_path):
        _, images, _ = read_model(model_dir, ext=".bin")
        image_names = {osp.basename(path) for path in image_list}
        rows = []
        for image in images.values():
            name = osp.basename(image.name)
            if name not in image_names or name in self.reference_names:
                continue
            transform = colmap_to_c2w(image.qvec, image.tvec)
            transform[:3, 3] += self.origin
            if self.coordinate_system == "normalized":
                pose6 = np.concatenate(
                    [transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_euler("xyz", degrees=True)]
                )
            else:
                pose6 = c2w_ecef_to_wgs84_euler(transform)
            rows.append((name, pose6))
        with open(output_path, "w") as f:
            for name, pose6 in sorted(rows, key=lambda item: _natural_sort_key(item[0])):
                f.write(name + " " + " ".join(f"{v:.12f}" for v in pose6) + "\n")
        return rows

    def export_query_intrinsics(self, model_dir, image_list, output_path):
        cameras, images, _ = read_model(model_dir, ext=".bin")
        image_names = {osp.basename(path) for path in image_list}
        rows = []
        for image in images.values():
            name = osp.basename(image.name)
            if name not in image_names or name in self.reference_names:
                continue
            camera = cameras[image.camera_id]
            rows.append((name, camera))
        with open(output_path, "w") as f:
            for name, camera in sorted(rows, key=lambda item: _natural_sort_key(item[0])):
                params = " ".join(f"{v:.12f}" for v in camera.params)
                f.write(f"{name} {camera.model} {camera.width} {camera.height} {params}\n")
        return rows


def load_scene(scene_dir, cfg):
    return GeoAnchorScene(scene_dir, cfg)


def _clear_points_from_images(images, removed_ids):
    for image_id, image in list(images.items()):
        point3D_ids = image.point3D_ids.copy()
        changed = False
        for idx, point_id in enumerate(point3D_ids):
            if int(point_id) in removed_ids:
                point3D_ids[idx] = -1
                changed = True
        if changed:
            images[image_id] = Image(
                id=image.id,
                qvec=image.qvec,
                tvec=image.tvec,
                camera_id=image.camera_id,
                name=image.name,
                xys=image.xys,
                point3D_ids=point3D_ids,
            )


def _anchor_observation_parts(observation):
    if isinstance(observation, _RefAnchorObservation):
        return (
            observation.image_name,
            np.asarray(observation.xy, dtype=float),
            observation.camera,
            np.asarray(observation.xyz, dtype=float),
            float(observation.confidence),
        )
    if len(observation) < 4:
        raise ValueError(f"invalid anchor observation: {observation!r}")
    confidence = float(observation[4]) if len(observation) >= 5 else 1.0
    return (
        observation[0],
        np.asarray(observation[1], dtype=float),
        observation[2],
        np.asarray(observation[3], dtype=float),
        confidence,
    )


def _anchor_depth_and_pixel_scale(scene, observation):
    image_name, _, camera, xyz, _ = _anchor_observation_parts(observation)
    transform = scene.reference_transforms_local[osp.basename(image_name)]
    point_cam = transform[:3, :3].T @ (xyz - transform[:3, 3])
    depth = float(point_cam[2])
    params = np.asarray(camera.params, dtype=float)
    focal = float(np.mean(params[:2])) if len(params) >= 2 else float(params[0])
    if not np.isfinite(depth) or depth <= 0.0 or not np.isfinite(focal) or focal <= 0.0:
        return None
    return depth, depth / focal


def _anchor_observation_radius(scene, observation):
    maximum = getattr(scene, "max_multi_ref_anchor_dist", None)
    if maximum is None:
        return np.inf
    maximum = float(maximum)
    minimum = float(getattr(scene, "min_multi_ref_anchor_dist", 0.1))
    if maximum < minimum:
        raise ValueError(
            "max_multi_ref_anchor_dist must be >= min_multi_ref_anchor_dist, "
            f"got {maximum} < {minimum}"
        )
    if not bool(getattr(scene, "adaptive_anchor_dist", True)):
        return maximum
    depth_scale = _anchor_depth_and_pixel_scale(scene, observation)
    if depth_scale is None:
        return minimum
    depth, metres_per_pixel = depth_scale
    pixel_term = (
        float(getattr(scene, "anchor_pixel_tolerance", 1.5))
        * metres_per_pixel
    )
    depth_term = (
        float(getattr(scene, "anchor_relative_depth_tolerance", 0.001)) * depth
    )
    radius = np.sqrt(pixel_term**2 + depth_term**2)
    return float(np.clip(radius, minimum, maximum))


def _effective_anchor_distance(scene, observations):
    """Return the first staged radius that makes all observations consistent.

    Adaptive mode is deliberately strict-first: 0.1 m (configurable), then a
    geometric progression, with the configured maximum (2 m by default) as a
    hard ceiling.  This is different from simply accepting every track at the
    maximum threshold.
    """

    maximum = getattr(scene, "max_multi_ref_anchor_dist", None)
    if maximum is None:
        return None
    if not observations:
        return float(getattr(scene, "min_multi_ref_anchor_dist", 0.1))
    if not bool(getattr(scene, "adaptive_anchor_dist", True)):
        return float(maximum)
    anchors = np.asarray(
        [_anchor_observation_parts(observation)[3] for observation in observations],
        dtype=float,
    )
    confidences = np.asarray(
        [
            max(_anchor_observation_parts(observation)[4], 1e-4)
            for observation in observations
        ],
        dtype=float,
    )
    weighting_radii = np.asarray(
        [_anchor_observation_radius(scene, observation) for observation in observations],
        dtype=float,
    )
    center = _initial_fused_anchor(anchors, confidences, weighting_radii)
    residuals = np.linalg.norm(anchors - center, axis=1)
    for threshold in _anchor_threshold_schedule(scene):
        if np.all(residuals <= threshold):
            return float(threshold)
    return float(maximum)


def _anchor_threshold_schedule(scene):
    maximum = getattr(scene, "max_multi_ref_anchor_dist", None)
    if maximum is None:
        return [np.inf]
    maximum = float(maximum)
    minimum = max(0.0, float(getattr(scene, "min_multi_ref_anchor_dist", 0.1)))
    if maximum < minimum:
        raise ValueError(
            "max_multi_ref_anchor_dist must be >= min_multi_ref_anchor_dist, "
            f"got {maximum} < {minimum}"
        )
    if not bool(getattr(scene, "adaptive_anchor_dist", True)) or np.isclose(
        minimum, maximum
    ):
        return [maximum]
    growth = max(1.01, float(getattr(scene, "anchor_adaptive_growth", 2.0)))
    thresholds = [minimum]
    while thresholds[-1] * growth < maximum * (1.0 - 1e-12):
        thresholds.append(thresholds[-1] * growth)
    if not np.isclose(thresholds[-1], maximum):
        thresholds.append(maximum)
    return thresholds


def _weighted_geometric_median(points, weights, max_iterations=32, tolerance=1e-7):
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    weights = np.maximum(weights, 1e-8)
    current = np.average(points, axis=0, weights=weights)
    for _ in range(max_iterations):
        distances = np.linalg.norm(points - current, axis=1)
        coincident = distances <= tolerance
        if np.any(coincident):
            candidate = np.average(
                points[coincident], axis=0, weights=weights[coincident]
            )
        else:
            reweighted = weights / np.maximum(distances, tolerance)
            candidate = np.average(points, axis=0, weights=reweighted)
        if np.linalg.norm(candidate - current) <= tolerance:
            current = candidate
            break
        current = candidate
    return np.asarray(current, dtype=float)


def _initial_fused_anchor(anchors, confidences, radii):
    inverse_variance = confidences / np.maximum(radii, 1e-6) ** 2
    inverse_variance = np.maximum(inverse_variance, 1e-8)
    if len(anchors) <= 2:
        # A two-point weighted geometric median collapses to an endpoint.  A
        # weighted mean guarantees genuine fusion of both depth observations.
        return np.average(anchors, axis=0, weights=inverse_variance)
    normalized = inverse_variance / inverse_variance.sum()
    if normalized.max() >= 0.5:
        strongest = int(np.argmax(normalized))
        excess = normalized[strongest] - 0.499
        normalized[strongest] = 0.499
        others = np.arange(len(normalized)) != strongest
        normalized[others] += excess * normalized[others] / normalized[others].sum()
    return _weighted_geometric_median(anchors, normalized)


def _irls_refine_anchor(scene, parts, initial, radii):
    """Small analytic-Jacobian robust refinement for one multi-ref anchor."""

    candidate = np.asarray(initial, dtype=float).copy()
    max_iterations = max(
        1, int(getattr(scene, "anchor_fusion_max_nfev", 5))
    )
    sigma_px = max(float(getattr(scene, "anchor_pixel_tolerance", 1.5)), 0.5)
    uncertainty_floor = float(
        getattr(scene, "anchor_uncertainty_floor_m", 0.02)
    )
    robust_loss = str(
        getattr(scene, "anchor_fusion_robust_loss", "soft_l1")
    ).lower()
    success = False

    def linearize(xyz):
        normal = np.zeros((3, 3), dtype=float)
        gradient = np.zeros(3, dtype=float)
        residual_values = []
        n_valid = 0
        objective = 0.0
        for image_name, xy, camera, anchor, confidence in parts:
            transform = scene.reference_transforms_local[osp.basename(image_name)]
            world_to_camera = transform[:3, :3].T
            point_cam = world_to_camera @ (xyz - transform[:3, 3])
            anchor_cam = world_to_camera @ (anchor - transform[:3, 3])
            if point_cam[2] <= 1e-8 or anchor_cam[2] <= 1e-8:
                continue
            fx, fy, cx, cy = np.asarray(camera.params, dtype=float)[:4]
            x_cam, y_cam, z_cam = point_cam
            projected = np.asarray(
                [fx * x_cam / z_cam + cx, fy * y_cam / z_cam + cy],
                dtype=float,
            )
            jacobian_project_cam = np.asarray(
                [
                    [fx / z_cam, 0.0, -fx * x_cam / (z_cam * z_cam)],
                    [0.0, fy / z_cam, -fy * y_cam / (z_cam * z_cam)],
                ],
                dtype=float,
            )
            sigma_depth = max(
                uncertainty_floor,
                float(getattr(scene, "anchor_relative_depth_tolerance", 0.001))
                * float(anchor_cam[2]),
            )
            residual = np.r_[
                (projected - xy) / sigma_px,
                (z_cam - anchor_cam[2]) / sigma_depth,
            ]
            jacobian = np.vstack(
                [
                    jacobian_project_cam @ world_to_camera / sigma_px,
                    world_to_camera[2:3] / sigma_depth,
                ]
            )
            squared_norm = float(residual @ residual)
            if robust_loss == "linear":
                robust_weight = 1.0
                robust_cost = squared_norm
            elif robust_loss == "huber":
                norm = np.sqrt(max(squared_norm, 0.0))
                robust_weight = 1.0 if norm <= 1.0 else 1.0 / max(norm, 1e-8)
                robust_cost = squared_norm if norm <= 1.0 else 2.0 * norm - 1.0
            elif robust_loss == "cauchy":
                robust_weight = 1.0 / (1.0 + squared_norm)
                robust_cost = np.log1p(squared_norm)
            else:  # soft_l1
                robust_weight = 1.0 / np.sqrt(1.0 + squared_norm)
                robust_cost = 2.0 * (np.sqrt(1.0 + squared_norm) - 1.0)
            clipped_confidence = float(np.clip(confidence, 1e-4, 1.0))
            weight = clipped_confidence * robust_weight
            normal += weight * (jacobian.T @ jacobian)
            gradient += weight * (jacobian.T @ residual)
            objective += clipped_confidence * robust_cost
            residual_values.extend(residual[:2].tolist())
            n_valid += 1
        return normal, gradient, residual_values, n_valid, float(objective)

    for _ in range(max_iterations):
        normal, gradient, _, n_valid, objective = linearize(candidate)
        if n_valid < 2:
            break
        damping = max(1e-9, 1e-6 * float(np.trace(normal)) / 3.0)
        try:
            step = -np.linalg.solve(normal + damping * np.eye(3), gradient)
        except np.linalg.LinAlgError:
            break
        max_step = max(float(np.median(radii)), uncertainty_floor)
        step_norm = float(np.linalg.norm(step))
        if step_norm > max_step:
            step *= max_step / step_norm
            step_norm = max_step
        accepted = False
        step_scale = 1.0
        for _ in range(7):
            trial = candidate + step_scale * step
            _, _, _, trial_n_valid, trial_objective = linearize(trial)
            if (
                trial_n_valid == n_valid
                and np.isfinite(trial_objective)
                and trial_objective <= objective + 1e-12
            ):
                candidate = trial
                step_norm *= step_scale
                accepted = True
                break
            step_scale *= 0.5
        if not accepted:
            break
        success = True
        if step_norm <= 1e-6:
            break

    # Re-evaluate at the returned point so covariance and diagnostics do not
    # describe the penultimate Gauss-Newton iterate.
    normal, _, residual_values, n_valid, _ = linearize(candidate)
    success = success and n_valid >= 2
    reproj_rmse = (
        float(np.sqrt(np.mean(np.square(residual_values))) * sigma_px)
        if residual_values
        else np.inf
    )
    return candidate, normal.copy(), reproj_rmse, success


def _fuse_depth_anchor(scene, observations):
    """Robustly fuse multi-reference depth anchors and estimate uncertainty."""

    parts = [_anchor_observation_parts(observation) for observation in observations]
    anchors = np.asarray([part[3] for part in parts], dtype=float)
    confidences = np.clip(
        np.asarray([part[4] for part in parts], dtype=float), 1e-4, 1.0
    )
    radii = np.asarray(
        [_anchor_observation_radius(scene, observation) for observation in observations],
        dtype=float,
    )
    threshold = _effective_anchor_distance(scene, observations)
    if threshold is None:
        threshold = max(
            float(getattr(scene, "min_multi_ref_anchor_dist", 0.1)),
            _multi_ref_anchor_spread(observations),
        )
    uncertainty_floor = float(
        getattr(scene, "anchor_uncertainty_floor_m", 0.02)
    )
    initial = _initial_fused_anchor(anchors, confidences, radii)
    fused, normal, reproj_rmse, refine_success = _irls_refine_anchor(
        scene, parts, initial, radii
    )
    if not np.isfinite(fused).all():
        fused = initial
        refine_success = False

    normalized_weights = confidences / confidences.sum()
    deltas = anchors - fused
    scatter = np.einsum("n,ni,nj->ij", normalized_weights, deltas, deltas)
    effective_n = 1.0 / float(np.sum(normalized_weights**2))
    fit_covariance = np.linalg.pinv(normal) if np.any(normal) else np.zeros((3, 3))
    covariance = fit_covariance + scatter / max(effective_n, 1.0)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, uncertainty_floor**2)
    covariance = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    eigenvalues = np.linalg.eigvalsh(covariance)
    uncertainty = float(np.sqrt(max(float(eigenvalues[-1]), uncertainty_floor**2)))
    spread = float(np.max(np.linalg.norm(deltas, axis=1))) if len(deltas) else 0.0
    quality_scale = max(float(threshold), uncertainty_floor)
    normalized_spread = spread / quality_scale
    normalized_uncertainty = uncertainty / quality_scale
    mean_confidence = float(np.average(confidences, weights=confidences))
    # A track admitted only after a loose adaptive threshold must not pull BA
    # as strongly as a compact track.  Uncertain (near-singular) multi-view
    # geometry receives a second continuous penalty instead of a binary drop.
    consistency = float(
        np.exp(-2.0 * normalized_spread**2)
        / (1.0 + normalized_uncertainty**2)
    )
    strict_radius = max(
        float(getattr(scene, "min_multi_ref_anchor_dist", 0.1)),
        uncertainty_floor,
    )
    # A track that only becomes valid after relaxing the staged gate must not
    # become effectively equal to a strict 0.1 m track merely because its
    # spread is normalized by the larger accepted threshold.  Conditional
    # covariance contributes an independent soft penalty as well.
    relaxation_penalty = float(
        np.sqrt(min(1.0, strict_radius / max(float(threshold), strict_radius)))
    )
    uncertainty_penalty = float(
        np.sqrt(min(1.0, strict_radius / max(uncertainty, strict_radius)))
    )
    ba_weight = float(
        np.clip(
            np.sqrt(mean_confidence)
            * consistency
            * relaxation_penalty
            * uncertainty_penalty,
            float(getattr(scene, "anchor_min_ba_weight", 0.05)),
            1.0,
        )
    )
    return {
        "xyz": fused,
        "covariance": covariance,
        "uncertainty_m": uncertainty,
        "spread_m": spread,
        "threshold_m": float(threshold),
        "confidence": mean_confidence,
        "ba_weight": ba_weight,
        "reproj_rmse_px": reproj_rmse,
        "refine_success": bool(refine_success),
        "n_refs": int(len(observations)),
    }


def _write_anchor_quality_artifacts(
    model_dir, rows, point3D_ids, extra_summary=None
):
    """Atomically persist per-anchor covariance and the exact BA weight map."""

    parent = Path(model_dir).parent
    quality_path = parent / "geo_anchor_stats.h5"
    weights_path = parent / "point3D_weights.txt"
    summary_path = parent / "geo_anchor_stats_summary.json"
    expected_ids = {int(point_id) for point_id in point3D_ids}
    row_ids = [int(row["point3D_id"]) for row in rows]
    if len(row_ids) != len(set(row_ids)) or set(row_ids) != expected_ids:
        raise RuntimeError(
            "geo-anchor quality IDs must be unique and exactly match Point3D IDs"
        )

    quality_tmp = quality_path.with_name(quality_path.name + ".tmp")
    if quality_tmp.exists():
        quality_tmp.unlink()
    with h5py.File(quality_tmp, "w") as quality_hfile:
        quality_hfile.attrs["format_version"] = 1
        quality_hfile.attrs["covariance_semantics"] = (
            "conditional multi-ref fit covariance; common-mode ref pose/depth "
            "bias is not observable"
        )
        for key, dtype in (
            ("point3D_id", np.int64),
            ("xyz", np.float32),
            ("covariance", np.float32),
            ("uncertainty_m", np.float32),
            ("spread_m", np.float32),
            ("threshold_m", np.float32),
            ("confidence", np.float32),
            ("query_confidence", np.float32),
            ("ba_weight", np.float32),
            ("reproj_rmse_px", np.float32),
            ("refine_success", np.bool_),
            ("n_refs", np.int16),
            ("n_queries", np.int16),
        ):
            values = np.asarray([row[key] for row in rows], dtype=dtype)
            quality_hfile.create_dataset(key, data=values, compression="gzip")
    os.replace(quality_tmp, quality_path)

    weights_tmp = weights_path.with_name(weights_path.name + ".tmp")
    with weights_tmp.open("w", encoding="utf-8") as weights_file:
        for row in rows:
            weight = float(row["ba_weight"])
            if not np.isfinite(weight) or weight <= 0.0 or weight > 1.0:
                raise ValueError(
                    f"invalid BA weight for point {row['point3D_id']}: {weight}"
                )
            weights_file.write(f"{int(row['point3D_id'])} {weight:.9f}\n")
    os.replace(weights_tmp, weights_path)

    summary = {"n_anchors": int(len(rows))}
    summary.update(dict(extra_summary or {}))
    for key in (
        "uncertainty_m",
        "spread_m",
        "threshold_m",
        "confidence",
        "query_confidence",
        "ba_weight",
        "reproj_rmse_px",
        "n_refs",
        "n_queries",
    ):
        values = np.asarray([row[key] for row in rows], dtype=float)
        finite = values[np.isfinite(values)]
        summary[key] = (
            {
                "min": float(np.min(finite)),
                "p10": float(np.percentile(finite, 10)),
                "median": float(np.median(finite)),
                "p90": float(np.percentile(finite, 90)),
                "max": float(np.max(finite)),
            }
            if len(finite)
            else None
        )
    summary_tmp = summary_path.with_name(summary_path.name + ".tmp")
    summary_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(summary_tmp, summary_path)
    return quality_path, weights_path, summary_path


def _validate_anchor_quality_artifacts(model_dir, point3D_ids):
    """Reject stale/partial weights instead of silently assigning weight 1."""

    parent = Path(model_dir).parent
    quality_path = parent / "geo_anchor_stats.h5"
    weights_path = parent / "point3D_weights.txt"
    expected_ids = {int(point_id) for point_id in point3D_ids}
    if not quality_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            "Missing geo-anchor uncertainty/weight artifacts. Rebuild the coarse "
            f"model instead of resuming a legacy model: {quality_path}, {weights_path}"
        )
    with h5py.File(quality_path, "r") as quality_hfile:
        required = {
            "point3D_id",
            "xyz",
            "covariance",
            "uncertainty_m",
            "spread_m",
            "threshold_m",
            "confidence",
            "query_confidence",
            "ba_weight",
            "reproj_rmse_px",
            "refine_success",
            "n_refs",
            "n_queries",
        }
        missing = sorted(required - set(quality_hfile.keys()))
        if missing:
            raise ValueError(f"Incomplete {quality_path}: missing {missing}")
        quality_ids = np.asarray(quality_hfile["point3D_id"][...], dtype=np.int64)
        weights_h5 = np.asarray(quality_hfile["ba_weight"][...], dtype=float)
        covariance = np.asarray(quality_hfile["covariance"][...], dtype=float)
        for dataset_name in required - {"point3D_id", "refine_success"}:
            values = np.asarray(quality_hfile[dataset_name][...])
            if values.shape[0] != len(quality_ids) or not np.isfinite(values).all():
                raise ValueError(
                    f"Invalid or non-finite {dataset_name} array in {quality_path}"
                )
    if (
        len(quality_ids) != len(set(quality_ids.tolist()))
        or set(quality_ids.tolist()) != expected_ids
    ):
        raise ValueError(f"Point IDs in {quality_path} do not match the model")
    if covariance.shape != (len(quality_ids), 3, 3) or not np.isfinite(
        covariance
    ).all():
        raise ValueError(f"Invalid covariance array in {quality_path}")
    if np.any(weights_h5 <= 0.0) or np.any(weights_h5 > 1.0):
        raise ValueError(f"Invalid BA weights in {quality_path}")
    if np.any(np.linalg.eigvalsh(covariance) < -1e-7):
        raise ValueError(f"Non-positive-semidefinite covariance in {quality_path}")

    text_weights = {}
    for line_number, line in enumerate(
        weights_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) != 2:
            raise ValueError(f"Malformed {weights_path}:{line_number}: {line!r}")
        point_id, weight = int(tokens[0]), float(tokens[1])
        if point_id in text_weights:
            raise ValueError(f"Duplicate point {point_id} in {weights_path}")
        if not np.isfinite(weight) or weight <= 0.0 or weight > 1.0:
            raise ValueError(f"Invalid point weight in {weights_path}:{line_number}")
        text_weights[point_id] = weight
    if set(text_weights) != expected_ids:
        raise ValueError(f"Point IDs in {weights_path} do not match the model")
    h5_by_id = {
        int(point_id): float(weight)
        for point_id, weight in zip(quality_ids, weights_h5)
    }
    if any(
        not np.isclose(text_weights[point_id], h5_by_id[point_id], atol=2e-7)
        for point_id in expected_ids
    ):
        raise ValueError(f"Weights disagree between {quality_path} and {weights_path}")
    return weights_path


def _select_depth_anchor_xyz(scene, observations):
    return _fuse_depth_anchor(scene, observations)["xyz"]


def _multi_ref_anchor_spread(observations):
    anchors = np.array(
        [_anchor_observation_parts(observation)[3] for observation in observations],
        dtype=float,
    )
    if anchors.shape[0] < 2:
        return 0.0
    median_xyz = np.median(anchors, axis=0)
    return float(np.max(np.linalg.norm(anchors - median_xyz, axis=1)))


def prune_stale_colmap_images(model_dir, image_list, min_track_length=2):
    """Drop COLMAP images absent from image_list and clean up their 3D tracks."""
    cameras, images, points3D = read_model(model_dir, ext=".bin")
    expected = {osp.basename(path) for path in image_list}
    stale_ids = {
        int(image_id)
        for image_id, image in images.items()
        if osp.basename(image.name) not in expected
    }
    if len(stale_ids) == 0:
        return 0

    stale_names = sorted(osp.basename(images[image_id].name) for image_id in stale_ids)
    removed_point_ids = set()
    kept_points3D = {}
    for point3D_id, point3D in points3D.items():
        keep_mask = np.array(
            [int(image_id) not in stale_ids for image_id in point3D.image_ids]
        )
        if int(keep_mask.sum()) < min_track_length:
            removed_point_ids.add(int(point3D_id))
            continue
        if keep_mask.all():
            kept_points3D[point3D_id] = point3D
        else:
            kept_points3D[point3D_id] = Point3D(
                id=point3D.id,
                xyz=point3D.xyz,
                rgb=point3D.rgb,
                error=point3D.error,
                image_ids=point3D.image_ids[keep_mask],
                point2D_idxs=point3D.point2D_idxs[keep_mask],
            )

    for image_id in stale_ids:
        del images[image_id]

    for image_id, image in list(images.items()):
        point3D_ids = image.point3D_ids.copy()
        for idx, point_id in enumerate(point3D_ids):
            if int(point_id) in removed_point_ids:
                point3D_ids[idx] = -1
        if np.array_equal(point3D_ids, image.point3D_ids):
            continue
        images[image_id] = Image(
            id=image.id,
            qvec=image.qvec,
            tvec=image.tvec,
            camera_id=image.camera_id,
            name=image.name,
            xys=image.xys,
            point3D_ids=point3D_ids,
        )

    write_model(cameras, images, kept_points3D, model_dir, ext=".bin")
    write_model(cameras, images, kept_points3D, model_dir, ext=".txt")
    logger.warning(
        f"Pruned {len(stale_ids)} stale COLMAP images not in current image list: "
        f"{stale_names[:8]}{'...' if len(stale_names) > 8 else ''}"
    )
    return len(stale_ids)


def filter_reference_only_tracks(model_dir, scene):
    """Drop tracks with no reference observation; keeps only ref-anchored structure."""
    cameras, images, points3D = read_model(model_dir, ext=".bin")
    removed_ids = set()
    kept_points3D = {}
    for point3D_id, point3D in list(points3D.items()):
        has_ref = False
        for image_id in point3D.image_ids:
            image_name = osp.basename(images[int(image_id)].name)
            if scene.is_reference(image_name):
                has_ref = True
                break
        if has_ref:
            kept_points3D[point3D_id] = point3D
        else:
            removed_ids.add(int(point3D_id))

    if len(removed_ids) == 0:
        logger.info(
            f"Reference-only track filter: kept all {len(kept_points3D)} tracks."
        )
        return kept_points3D, 0

    for image_id, image in list(images.items()):
        point3D_ids = image.point3D_ids.copy()
        for idx, point_id in enumerate(point3D_ids):
            if int(point_id) in removed_ids:
                point3D_ids[idx] = -1
        images[image_id] = Image(
            id=image.id,
            qvec=image.qvec,
            tvec=image.tvec,
            camera_id=image.camera_id,
            name=image.name,
            xys=image.xys,
            point3D_ids=point3D_ids,
        )

    write_model(cameras, images, kept_points3D, model_dir, ext=".bin")
    write_model(cameras, images, kept_points3D, model_dir, ext=".txt")
    logger.info(
        f"Reference-only track filter: kept {len(kept_points3D)} tracks, "
        f"removed {len(removed_ids)} query-only tracks."
    )
    return kept_points3D, len(removed_ids)


def inject_depth_anchors(model_dir, scene, fixed_points_path=None):
    cameras, images, points3D = read_model(model_dir, ext=".bin")
    fixed_point_ids = []
    removed_ids = set()
    n_dropped_unanchored = 0
    n_dropped_insufficient_ref = 0
    n_dropped_multi_ref = 0
    anchor_quality_rows = []

    for point3D_id, point3D in list(points3D.items()):
        observations = []
        for image_id, point2D_idx in zip(point3D.image_ids, point3D.point2D_idxs):
            image = images[int(image_id)]
            image_name = osp.basename(image.name)
            if not scene.is_reference(image_name):
                continue
            xy = image.xys[int(point2D_idx)]
            anchor = scene.backproject_reference_observation(
                image_name, xy, cameras[image.camera_id]
            )
            if anchor is not None:
                observations.append(
                    _RefAnchorObservation(
                        image_id=int(image_id),
                        point2D_idx=int(point2D_idx),
                        image_name=image_name,
                        xy=np.asarray(xy, dtype=float),
                        camera=cameras[image.camera_id],
                        xyz=np.asarray(anchor, dtype=float),
                        confidence=1.0,
                    )
                )

        if len(observations) == 0:
            if scene.drop_unanchored_points:
                removed_ids.add(int(point3D_id))
                n_dropped_unanchored += 1
            continue

        min_ref_observations = int(
            getattr(scene, "link_min_ref_observations", 2)
        )
        if len(observations) < min_ref_observations:
            if scene.drop_unanchored_points:
                removed_ids.add(int(point3D_id))
                n_dropped_insufficient_ref += 1
            continue

        selected, _ = _largest_consistent_ref_subset(
            observations,
            getattr(scene, "max_multi_ref_anchor_dist", None),
            int(getattr(scene, "link_max_ref_observations", 8)),
            scene=scene,
        )
        if len(selected) < min_ref_observations:
            if scene.drop_unanchored_points:
                removed_ids.add(int(point3D_id))
                n_dropped_multi_ref += 1
            continue

        fusion = _fuse_depth_anchor(scene, selected)
        xyz = fusion["xyz"]
        selected_observations = {
            (int(observation.image_id), int(observation.point2D_idx))
            for observation in selected
        }
        keep_mask = np.asarray(
            [
                not scene.is_reference(osp.basename(images[int(image_id)].name))
                or (int(image_id), int(point2D_idx)) in selected_observations
                for image_id, point2D_idx in zip(
                    point3D.image_ids, point3D.point2D_idxs
                )
            ],
            dtype=bool,
        )
        for image_id, point2D_idx, keep in zip(
            point3D.image_ids, point3D.point2D_idxs, keep_mask
        ):
            if keep:
                continue
            image_id = int(image_id)
            point2D_idx = int(point2D_idx)
            point_ids = np.asarray(images[image_id].point3D_ids).copy()
            point_ids[point2D_idx] = -1
            image = images[image_id]
            images[image_id] = Image(
                id=image.id,
                qvec=image.qvec,
                tvec=image.tvec,
                camera_id=image.camera_id,
                name=image.name,
                xys=image.xys,
                point3D_ids=point_ids,
            )
        points3D[point3D_id] = Point3D(
            id=point3D.id,
            xyz=xyz,
            rgb=point3D.rgb,
            error=point3D.error,
            image_ids=np.asarray(point3D.image_ids)[keep_mask],
            point2D_idxs=np.asarray(point3D.point2D_idxs)[keep_mask],
        )
        fixed_point_ids.append(int(point3D_id))
        n_queries = sum(
            not scene.is_reference(osp.basename(images[int(image_id)].name))
            for image_id in np.asarray(point3D.image_ids)[keep_mask]
        )
        anchor_quality_rows.append(
            {
                "point3D_id": int(point3D_id),
                "xyz": np.asarray(xyz, dtype=np.float32),
                "covariance": np.asarray(fusion["covariance"], dtype=np.float32),
                "uncertainty_m": float(fusion["uncertainty_m"]),
                "spread_m": float(fusion["spread_m"]),
                "threshold_m": float(fusion["threshold_m"]),
                "confidence": float(fusion["confidence"]),
                "query_confidence": 1.0,
                "ba_weight": float(fusion["ba_weight"]),
                "reproj_rmse_px": float(fusion["reproj_rmse_px"]),
                "refine_success": bool(fusion["refine_success"]),
                "n_refs": int(fusion["n_refs"]),
                "n_queries": int(n_queries),
            }
        )

    if removed_ids:
        for point_id in removed_ids:
            points3D.pop(point_id, None)
        _clear_points_from_images(images, removed_ids)

    write_model(cameras, images, points3D, model_dir, ext=".bin")
    write_model(cameras, images, points3D, model_dir, ext=".txt")

    if fixed_point_ids:
        _write_anchor_quality_artifacts(
            model_dir, anchor_quality_rows, fixed_point_ids
        )

    if fixed_points_path is not None:
        fixed_points_path = Path(fixed_points_path)
        temporary_path = fixed_points_path.with_name(
            fixed_points_path.name + ".tmp"
        )
        with temporary_path.open("w") as f:
            for point_id in sorted(fixed_point_ids):
                f.write(f"{point_id}\n")
        os.replace(temporary_path, fixed_points_path)
    logger.info(
        f"Injected {len(fixed_point_ids)} geo-anchored fixed 3D points "
        f"(dropped {n_dropped_unanchored} unanchored, "
        f"{n_dropped_insufficient_ref} insufficient-ref, "
        f"{n_dropped_multi_ref} multi-ref inconsistent)."
    )
    return fixed_point_ids


def validate_and_mark_fixed_geo_tracks(model_dir, scene, fixed_points_path):
    """Validate lazy multi-ref tracks and atomically mark every point fixed.

    The fast linker has already backprojected reference depth, selected a
    3D-consistent reference subset, and assigned the robust depth-anchor XYZ.
    Repeating that work point-by-point is unnecessary.  Structural validation
    here also prevents an old singleton model from being mistaken for a
    prevalidated fast model.
    """
    _, images, points3D = read_model(model_dir, ext=".bin")
    min_refs = int(getattr(scene, "link_min_ref_observations", 2))
    if not points3D:
        raise ValueError(
            "Fast geo-track validation failed: compact model contains no Point3D; "
            "refusing to continue BA with unconstrained query poses."
        )
    errors = []
    n_track_observations = 0

    for point3D_id, point3D in points3D.items():
        point3D_id = int(point3D_id)
        image_ids = [int(image_id) for image_id in point3D.image_ids]
        point2D_idxs = [int(idx) for idx in point3D.point2D_idxs]
        n_track_observations += len(image_ids)

        if point3D_id <= 0 or int(point3D.id) != point3D_id:
            errors.append(f"invalid point id/key: {point3D_id}/{point3D.id}")
        if not np.isfinite(np.asarray(point3D.xyz, dtype=float)).all():
            errors.append(f"point {point3D_id} has non-finite XYZ")
        if len(image_ids) != len(set(image_ids)):
            errors.append(f"point {point3D_id} repeats an image in its track")

        n_refs = 0
        n_queries = 0
        for image_id, point2D_idx in zip(image_ids, point2D_idxs):
            image = images.get(image_id)
            if image is None:
                errors.append(f"point {point3D_id} references missing image {image_id}")
                continue
            if point2D_idx < 0 or point2D_idx >= len(image.point3D_ids):
                errors.append(
                    f"point {point3D_id} has invalid point2D index "
                    f"{point2D_idx} in image {image_id}"
                )
                continue
            if int(image.point3D_ids[point2D_idx]) != point3D_id:
                errors.append(
                    f"point/image assignment mismatch for point {point3D_id}, "
                    f"image {image_id}, point2D {point2D_idx}"
                )
            image_name = osp.basename(image.name)
            if scene.is_reference(image_name):
                n_refs += 1
            else:
                n_queries += 1

        if n_refs < min_refs:
            errors.append(
                f"point {point3D_id} has {n_refs} refs, requires {min_refs}"
            )
        if n_queries < 1:
            errors.append(f"point {point3D_id} has no query observation")
        if len(errors) >= 20:
            break

    n_image_observations = sum(
        int(np.count_nonzero(np.asarray(image.point3D_ids) >= 0))
        for image in images.values()
    )
    if n_image_observations != n_track_observations:
        errors.append(
            "image/track observation count mismatch: "
            f"{n_image_observations} != {n_track_observations}"
        )
    if errors:
        raise ValueError(
            "Fast geo-track validation failed; refusing to mark points fixed: "
            + "; ".join(errors[:20])
        )

    point_ids = sorted(int(point_id) for point_id in points3D)
    if bool(getattr(scene, "use_anchor_ba_weights", True)):
        _validate_anchor_quality_artifacts(model_dir, point_ids)

    fixed_points_path = Path(fixed_points_path)
    fixed_points_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = fixed_points_path.with_name(fixed_points_path.name + ".tmp")
    with temporary_path.open("w") as f:
        for point_id in point_ids:
            f.write(f"{point_id}\n")
    os.replace(temporary_path, fixed_points_path)
    logger.info(
        f"Validated and marked all {len(point_ids)} prevalidated multi-ref "
        "geo tracks as fixed with an exact covariance/BA-weight map, without "
        "repeating depth backprojection."
    )
    return point_ids


def restore_reference_cameras(model_dir, scene):
    cameras, images, points3D = read_model(model_dir, ext=".bin")
    for image_id, image in list(images.items()):
        image_name = osp.basename(image.name)
        camera = cameras[image.camera_id]
        if scene.is_reference(image_name):
            qvec, tvec = c2w_to_colmap(scene.reference_transforms_local[image_name])
            k = scene.reference_k
            model = "PINHOLE"
        else:
            qvec, tvec = image.qvec, image.tvec
            k = scale_reference_k(
                camera.width,
                camera.height,
                scene.reference_k,
                (scene.reference_width, scene.reference_height),
            )
            model = scene.query_camera_model
        fixed_camera = scene._camera_from_k(
            camera.id, camera.width, camera.height, k, model
        )
        cameras[camera.id] = fixed_camera
        images[image_id] = Image(
            id=image.id,
            qvec=qvec,
            tvec=tvec,
            camera_id=image.camera_id,
            name=image.name,
            xys=image.xys,
            point3D_ids=image.point3D_ids,
        )
    write_model(cameras, images, points3D, model_dir, ext=".bin")
    write_model(cameras, images, points3D, model_dir, ext=".txt")


def _rebuild_point3D_tracks(images, points3D):
    """Rebuild Point3D.image_ids / point2D_idxs from per-image point3D_ids."""
    rebuilt = {}
    for point3D_id, point3D in points3D.items():
        rebuilt[point3D_id] = Point3D(
            id=point3D.id,
            xyz=point3D.xyz,
            rgb=point3D.rgb,
            error=point3D.error,
            image_ids=np.array([], dtype=int),
            point2D_idxs=np.array([], dtype=int),
        )
    for image_id, image in images.items():
        for point2D_idx, point_id in enumerate(image.point3D_ids):
            point_id = int(point_id)
            if point_id <= 0 or point_id not in rebuilt:
                continue
            point3D = rebuilt[point_id]
            rebuilt[point_id] = Point3D(
                id=point3D.id,
                xyz=point3D.xyz,
                rgb=point3D.rgb,
                error=point3D.error,
                image_ids=np.append(point3D.image_ids, int(image_id)),
                point2D_idxs=np.append(point3D.point2D_idxs, int(point2D_idx)),
            )
    return rebuilt


def _reproj_error_px(qvec, tvec, camera, xyz, xy):
    """COLMAP PINHOLE reprojection error in pixels."""
    xyz_cam = qvec2rotmat(qvec) @ np.asarray(xyz, dtype=float).reshape(3) + np.asarray(
        tvec, dtype=float
    ).reshape(3)
    if xyz_cam[2] <= 1e-8:
        return None
    fx, fy, cx, cy = camera.params[:4]
    u = fx * xyz_cam[0] / xyz_cam[2] + cx
    v = fy * xyz_cam[1] / xyz_cam[2] + cy
    obs = np.asarray(xy, dtype=float).reshape(2)
    return float(np.hypot(u - obs[0], v - obs[1]))


def _match_index_arrays(match_arr):
    """Return hloc match index rows, accepting both (2, N) and (N, 2)."""
    if match_arr.ndim != 2:
        return None
    if match_arr.shape[0] == 2:
        return match_arr[0], match_arr[1]
    if match_arr.shape[1] == 2:
        return match_arr[:, 0], match_arr[:, 1]
    return None


def _fast_observation_spread(observations):
    if len(observations) < 2:
        return 0.0
    anchors = np.asarray(
        [_anchor_observation_parts(obs)[3] for obs in observations], dtype=float
    )
    center = np.median(anchors, axis=0)
    return float(np.max(np.linalg.norm(anchors - center, axis=1)))


def _observations_are_consistent(scene, observations):
    if len(observations) < 2:
        return True
    if getattr(scene, "max_multi_ref_anchor_dist", None) is None:
        return True
    anchors = np.asarray(
        [_anchor_observation_parts(obs)[3] for obs in observations], dtype=float
    )
    confidences = np.asarray(
        [max(_anchor_observation_parts(obs)[4], 1e-4) for obs in observations],
        dtype=float,
    )
    weighting_radii = np.asarray(
        [_anchor_observation_radius(scene, obs) for obs in observations], dtype=float
    )
    center = _initial_fused_anchor(anchors, confidences, weighting_radii)
    maximum = float(getattr(scene, "max_multi_ref_anchor_dist"))
    if not bool(getattr(scene, "adaptive_anchor_dist", True)):
        return bool(np.all(np.linalg.norm(anchors - center, axis=1) <= maximum))
    residuals = np.linalg.norm(anchors - center, axis=1)
    return any(
        bool(np.all(residuals <= threshold))
        for threshold in _anchor_threshold_schedule(scene)
    )


def _largest_consistent_ref_subset(
    observations, max_dist, max_observations, scene=None
):
    """Retain a robust cluster, using the first threshold with enough refs."""
    if len(observations) < 2 or max_dist is None:
        selected = list(observations)
    elif scene is not None and bool(getattr(scene, "adaptive_anchor_dist", True)):
        anchors = np.asarray(
            [_anchor_observation_parts(obs)[3] for obs in observations], dtype=float
        )
        weighting_radii = np.asarray(
            [_anchor_observation_radius(scene, obs) for obs in observations],
            dtype=float,
        )
        confidences = np.asarray(
            [max(_anchor_observation_parts(obs)[4], 1e-4) for obs in observations],
            dtype=float,
        )
        minimum_support = max(
            2, int(getattr(scene, "link_min_ref_observations", 2))
        )
        best = []
        # Stop at the first radius that can form a valid multi-ref anchor.
        # Within that radius prefer support, confidence, then compactness.
        for threshold in _anchor_threshold_schedule(scene):
            threshold_best = []
            threshold_best_key = None
            for seed_idx in range(len(observations)):
                seed_dist = np.linalg.norm(anchors - anchors[seed_idx], axis=1)
                indices = np.flatnonzero(seed_dist <= 2.0 * threshold)
                if indices.size < minimum_support:
                    continue
                for _ in range(3):
                    center = _initial_fused_anchor(
                        anchors[indices],
                        confidences[indices],
                        weighting_radii[indices],
                    )
                    indices = np.flatnonzero(
                        np.linalg.norm(anchors - center, axis=1) <= threshold
                    )
                    if indices.size < minimum_support:
                        break
                if indices.size < minimum_support:
                    continue
                center = _initial_fused_anchor(
                    anchors[indices],
                    confidences[indices],
                    weighting_radii[indices],
                )
                spread = float(
                    np.max(np.linalg.norm(anchors[indices] - center, axis=1))
                )
                confidence_sum = float(np.sum(confidences[indices]))
                candidate = [int(i) for i in indices]
                key = (len(candidate), confidence_sum, -spread)
                if threshold_best_key is None or key > threshold_best_key:
                    threshold_best = candidate
                    threshold_best_key = key
            if len(threshold_best) >= minimum_support:
                best = threshold_best
                break
        selected = [observations[i] for i in best]
    else:
        anchors = np.asarray(
            [_anchor_observation_parts(obs)[3] for obs in observations], dtype=float
        )
        best = []
        best_spread = np.inf
        for seed_idx in range(len(observations)):
            seed_dist = np.linalg.norm(anchors - anchors[seed_idx], axis=1)
            indices = np.flatnonzero(seed_dist <= 2.0 * float(max_dist))
            if indices.size == 0:
                continue
            for _ in range(2):
                center = np.median(anchors[indices], axis=0)
                indices = np.flatnonzero(
                    np.linalg.norm(anchors - center, axis=1) <= float(max_dist)
                )
                if indices.size == 0:
                    break
            if indices.size == 0:
                continue
            center = np.median(anchors[indices], axis=0)
            spread = float(
                np.max(np.linalg.norm(anchors[indices] - center, axis=1))
            )
            candidate = [int(i) for i in indices]
            if len(candidate) > len(best) or (
                len(candidate) == len(best) and spread < best_spread
            ):
                best, best_spread = candidate, spread
        selected = [observations[i] for i in best]

    if max_observations > 0 and len(selected) > max_observations:
        anchors = np.asarray(
            [_anchor_observation_parts(obs)[3] for obs in selected], dtype=float
        )
        if scene is not None:
            weighting_radii = np.asarray(
                [_anchor_observation_radius(scene, obs) for obs in selected],
                dtype=float,
            )
            confidences = np.asarray(
                [max(_anchor_observation_parts(obs)[4], 1e-4) for obs in selected]
            )
            center = _initial_fused_anchor(anchors, confidences, weighting_radii)
            threshold = _effective_anchor_distance(scene, selected)
            distances = np.linalg.norm(anchors - center, axis=1)
            if threshold is None or not np.isfinite(threshold):
                quality = distances
            else:
                quality = distances / max(float(threshold), 1e-8)
            quality /= np.sqrt(confidences)
        else:
            center = np.median(anchors, axis=0)
            quality = np.linalg.norm(anchors - center, axis=1)
        order = np.argsort(quality, kind="stable")
        selected = [selected[int(i)] for i in order[:max_observations]]
    return selected, _fast_observation_spread(selected)


def _select_spatially_balanced_proposals(
    proposals, query_xys, max_tracks, grid_rows, grid_cols
):
    quality_key = lambda item: (
        -len(item["refs"]),
        -float(item.get("confidence", 1.0)),
        float(item["spread"]),
        int(item["query_idx"]),
    )
    proposals = sorted(proposals, key=quality_key)
    if max_tracks <= 0 or len(proposals) <= max_tracks:
        return proposals

    cells = {}
    width = max(1.0, float(query_xys[:, 0].max(initial=1.0)))
    height = max(1.0, float(query_xys[:, 1].max(initial=1.0)))
    for proposal in proposals:
        xy = query_xys[int(proposal["query_idx"])]
        col = min(grid_cols - 1, max(0, int(float(xy[0]) / width * grid_cols)))
        row = min(grid_rows - 1, max(0, int(float(xy[1]) / height * grid_rows)))
        cells.setdefault((row, col), []).append(proposal)

    quota = max(1, max_tracks // max(1, len(cells)))
    selected = []
    leftovers = []
    for cell in sorted(cells):
        ranked = sorted(cells[cell], key=quality_key)
        selected.extend(ranked[:quota])
        leftovers.extend(ranked[quota:])
    if len(selected) > max_tracks:
        selected = sorted(selected, key=quality_key)[:max_tracks]
    elif len(selected) < max_tracks:
        selected.extend(
            sorted(leftovers, key=quality_key)[: max_tracks - len(selected)]
        )
    return sorted(selected, key=lambda item: int(item["query_idx"]))


def link_query_observations_from_matches(
    model_dir,
    scene,
    matches_path,
    pair_name_split=" ",
    features_path=None,
    match_scores_path=None,
):
    """Build lazy, truly multi-reference geo-anchor tracks from q-ref matches.

    Pairwise matches are grouped by query observation.  Reference depth anchors
    are clustered in 3D, and only tracks supported by multiple distinct
    reference images are materialized.  No triangulated XYZ is used.
    """
    cameras, images, _ = read_model(model_dir, ext=".bin")
    name_to_id = {osp.basename(image.name): image_id for image_id, image in images.items()}
    min_refs = int(getattr(scene, "link_min_ref_observations", 2))
    max_refs = int(getattr(scene, "link_max_ref_observations", 8))
    max_query_observations = int(
        getattr(scene, "link_max_query_observations", 16)
    )
    max_dist = getattr(scene, "max_multi_ref_anchor_dist", None)
    use_prior_gate = bool(getattr(scene, "link_use_prior_reproj_filter", False))
    max_reproj = float(getattr(scene, "link_max_reproj_px", 5.0))

    # Coordinates normally come from features_path in lazy fast mode, where
    # the pose-only prior model intentionally has empty xys.  Retain backward
    # compatibility with older/full prior models that already embed xys.
    feature_hfile = (
        h5py.File(str(features_path), "r") if features_path is not None else None
    )
    source_xys = {}

    def load_source_xys(image_id):
        if image_id in source_xys:
            return source_xys[image_id]
        image = images[image_id]
        if len(image.xys):
            xys = image.xys
        else:
            if feature_hfile is None:
                raise ValueError(
                    "Geo-anchor lazy model has no keypoints; pass features_path "
                    "to link_query_observations_from_matches."
                )
            name = osp.basename(image.name)
            keys = [name]
            if name.startswith("query_"):
                keys.append(name[len("query_") :])
            if name.startswith("ref_"):
                keys.append(name[len("ref_") :])
            h5_key = next((key for key in keys if key in feature_hfile), None)
            if h5_key is None:
                raise KeyError(f"Missing keypoints for image {name} in {features_path}")
            xys = _read_feature_keypoints(feature_hfile, h5_key)
        source_xys[image_id] = np.asarray(xys)
        return source_xys[image_id]

    tracks = {}
    ref_owner = {}
    query_owner = {}
    next_track_id = 1
    linked = 0
    reused = 0
    merged = 0
    dropped_support = 0
    dropped_depth_or_spread = 0
    dropped_conflict = 0
    reproj_rejected = 0
    malformed_pairs = 0
    raw_qref_matches = 0
    raw_query_query_matches = 0
    query_query_linked = 0
    query_query_merged = 0
    query_query_rejected = 0

    def combined_refs(track, proposal_refs, owner_id=None):
        combined = dict(track.refs) if track is not None else {}
        accepted = []
        for obs in proposal_refs:
            current_owner = ref_owner.get((obs.image_id, obs.point2D_idx))
            if current_owner is not None and current_owner != owner_id:
                continue
            previous = combined.get(obs.image_id)
            if previous is not None and previous.point2D_idx != obs.point2D_idx:
                continue
            if previous is None and len(combined) >= max_refs:
                continue
            if previous is None or obs.confidence > previous.confidence:
                combined[obs.image_id] = obs
            accepted.append(obs)
        if len(accepted) < min_refs:
            return None, None
        observations = list(combined.values())
        if not _observations_are_consistent(scene, observations):
            return None, None
        return combined, accepted

    def can_merge_tracks(owner_ids):
        refs = {}
        queries = {}
        query_scores = {}
        for owner_id in sorted(owner_ids):
            track = tracks[owner_id]
            for image_id, obs in track.refs.items():
                if image_id in refs and refs[image_id].point2D_idx != obs.point2D_idx:
                    return None
                if (
                    image_id not in refs
                    or obs.confidence > refs[image_id].confidence
                ):
                    refs[image_id] = obs
            for image_id, point2D_idx in track.queries.items():
                if image_id in queries and queries[image_id] != point2D_idx:
                    return None
                queries[image_id] = point2D_idx
                query_scores[image_id] = max(
                    query_scores.get(image_id, 0.0),
                    float(track.query_scores.get(image_id, 1.0)),
                )
        if len(refs) > max_refs:
            return None
        if len(queries) > max_query_observations:
            return None
        if not _observations_are_consistent(scene, list(refs.values())):
            return None
        return _FastGeoTrack(
            refs=refs, queries=queries, query_scores=query_scores
        )

    with ExitStack() as stack:
        hfile = stack.enter_context(h5py.File(str(matches_path), "r"))
        score_hfile = None
        if match_scores_path is not None and Path(match_scores_path).is_file():
            score_hfile = stack.enter_context(
                h5py.File(str(match_scores_path), "r")
            )
        if feature_hfile is not None:
            stack.callback(feature_hfile.close)

        def load_match_scores(pair_key, count):
            if score_hfile is None or pair_key not in score_hfile:
                return np.ones(count, dtype=np.float32)
            scores = np.asarray(score_hfile[pair_key][...], dtype=np.float32).reshape(-1)
            if len(scores) != count:
                raise ValueError(
                    f"match score length mismatch for {pair_key}: "
                    f"scores={len(scores)} matches={count}"
                )
            return scores

        pairs_by_query = {}
        query_query_pairs = []
        for pair_key in hfile.keys():
            parts = pair_key.split(pair_name_split)
            if len(parts) != 2:
                malformed_pairs += 1
                continue
            name0, name1 = osp.basename(parts[0]), osp.basename(parts[1])
            if scene.is_reference(name0) and not scene.is_reference(name1):
                ref_name, query_name, ref_is_first = name0, name1, True
            elif scene.is_reference(name1) and not scene.is_reference(name0):
                ref_name, query_name, ref_is_first = name1, name0, False
            elif (
                bool(getattr(scene, "link_query_query", True))
                and not scene.is_reference(name0)
                and not scene.is_reference(name1)
            ):
                if name0 in name_to_id and name1 in name_to_id:
                    query_query_pairs.append((pair_key, name0, name1))
                continue
            else:
                continue
            if ref_name not in name_to_id or query_name not in name_to_id:
                continue
            pairs_by_query.setdefault(query_name, []).append(
                (pair_key, ref_name, ref_is_first)
            )

        query_names = sorted(pairs_by_query, key=_natural_sort_key)
        link_workers = max(1, int(getattr(scene, "link_workers", 1) or 1))
        io_lock = threading.Lock()

        def build_query_proposals(query_name):
            query_id = name_to_id[query_name]
            query_image = images[query_id]
            query_camera = cameras[query_image.camera_id]
            with io_lock:
                query_xys = load_source_xys(query_id)
            query_idx_chunks = []
            ref_idx_chunks = []
            ref_id_chunks = []
            confidence_chunks = []
            local_malformed = 0
            local_raw_qref = 0
            local_dropped_support = 0
            local_dropped_depth = 0
            local_reproj_rejected = 0

            for pair_key, ref_name, ref_is_first in sorted(
                pairs_by_query[query_name], key=lambda item: (item[1], item[0])
            ):
                ref_id = name_to_id[ref_name]
                with io_lock:
                    ref_xys = load_source_xys(ref_id)
                    index_arrays = _match_index_arrays(hfile[pair_key][...])
                    if index_arrays is None:
                        local_malformed += 1
                        continue
                    idx0_arr, idx1_arr = index_arrays
                    local_raw_qref += len(idx0_arr)
                    pair_confidences = load_match_scores(pair_key, len(idx0_arr))
                ref_indices = np.asarray(
                    idx0_arr if ref_is_first else idx1_arr, dtype=np.int64
                )
                query_indices = np.asarray(
                    idx1_arr if ref_is_first else idx0_arr, dtype=np.int64
                )
                valid_indices = (
                    (ref_indices >= 0)
                    & (query_indices >= 0)
                    & (ref_indices < len(ref_xys))
                    & (query_indices < len(query_xys))
                )
                if not np.any(valid_indices):
                    continue
                ref_indices = ref_indices[valid_indices]
                query_indices = query_indices[valid_indices]
                pair_confidences = pair_confidences[valid_indices]
                query_idx_chunks.append(query_indices)
                ref_idx_chunks.append(ref_indices)
                confidence_chunks.append(pair_confidences)
                ref_id_chunks.append(
                    np.full(len(query_indices), int(ref_id), dtype=np.int64)
                )

            proposals = []
            if query_idx_chunks:
                candidate_query_idx = np.concatenate(query_idx_chunks)
                candidate_ref_idx = np.concatenate(ref_idx_chunks)
                candidate_ref_id = np.concatenate(ref_id_chunks)
                candidate_confidence = np.concatenate(confidence_chunks)

                order = np.lexsort(
                    (
                        candidate_ref_idx,
                        -candidate_confidence,
                        candidate_ref_id,
                        candidate_query_idx,
                    )
                )
                candidate_query_idx = candidate_query_idx[order]
                candidate_ref_id = candidate_ref_id[order]
                candidate_ref_idx = candidate_ref_idx[order]
                candidate_confidence = candidate_confidence[order]
                distinct = np.ones(len(order), dtype=bool)
                distinct[1:] = (
                    (candidate_query_idx[1:] != candidate_query_idx[:-1])
                    | (candidate_ref_id[1:] != candidate_ref_id[:-1])
                )
                candidate_query_idx = candidate_query_idx[distinct]
                candidate_ref_id = candidate_ref_id[distinct]
                candidate_ref_idx = candidate_ref_idx[distinct]
                candidate_confidence = candidate_confidence[distinct]

                group_starts = np.flatnonzero(
                    np.r_[True, candidate_query_idx[1:] != candidate_query_idx[:-1]]
                )
                group_counts = np.diff(np.r_[group_starts, len(candidate_query_idx)])
                supported_groups = group_counts >= min_refs
                local_dropped_support += int(np.count_nonzero(~supported_groups))
                supported_rows = np.repeat(supported_groups, group_counts)
                candidate_query_idx = candidate_query_idx[supported_rows]
                candidate_ref_id = candidate_ref_id[supported_rows]
                candidate_ref_idx = candidate_ref_idx[supported_rows]
                candidate_confidence = candidate_confidence[supported_rows]

                candidate_xyz = np.full(
                    (len(candidate_query_idx), 3), np.nan, dtype=float
                )
                anchor_valid = np.zeros(len(candidate_query_idx), dtype=bool)
                for ref_id in np.unique(candidate_ref_id):
                    ref_rows = np.flatnonzero(candidate_ref_id == ref_id)
                    ref_image = images[int(ref_id)]
                    ref_name = osp.basename(ref_image.name)
                    with io_lock:
                        ref_xys = load_source_xys(int(ref_id))
                        batch_xys = ref_xys[candidate_ref_idx[ref_rows]]
                        batch_xyz, batch_valid = (
                            scene.backproject_reference_observations(
                                ref_name,
                                batch_xys,
                                cameras[ref_image.camera_id],
                            )
                        )
                    candidate_xyz[ref_rows] = batch_xyz
                    anchor_valid[ref_rows] = batch_valid

                if len(candidate_query_idx):
                    group_starts = np.flatnonzero(
                        np.r_[
                            True,
                            candidate_query_idx[1:] != candidate_query_idx[:-1],
                        ]
                    )
                    group_ends = np.r_[group_starts[1:], len(candidate_query_idx)]
                else:
                    group_starts = np.empty(0, dtype=np.int64)
                    group_ends = np.empty(0, dtype=np.int64)
            else:
                candidate_query_idx = np.empty(0, dtype=np.int64)
                candidate_ref_id = np.empty(0, dtype=np.int64)
                candidate_ref_idx = np.empty(0, dtype=np.int64)
                candidate_xyz = np.empty((0, 3), dtype=float)
                candidate_confidence = np.empty(0, dtype=np.float32)
                anchor_valid = np.empty(0, dtype=bool)
                group_starts = np.empty(0, dtype=np.int64)
                group_ends = np.empty(0, dtype=np.int64)

            for start, end in zip(group_starts, group_ends):
                query_idx = int(candidate_query_idx[start])
                observations = []
                for row in range(int(start), int(end)):
                    if not anchor_valid[row]:
                        continue
                    ref_id = int(candidate_ref_id[row])
                    ref_idx = int(candidate_ref_idx[row])
                    ref_image = images[ref_id]
                    ref_name = osp.basename(ref_image.name)
                    with io_lock:
                        xy = load_source_xys(ref_id)[ref_idx]
                    observations.append(
                        _RefAnchorObservation(
                            image_id=int(ref_id),
                            point2D_idx=int(ref_idx),
                            image_name=ref_name,
                            xy=np.asarray(xy, dtype=float),
                            camera=cameras[ref_image.camera_id],
                            xyz=np.asarray(candidate_xyz[row], dtype=float),
                            confidence=float(candidate_confidence[row]),
                        )
                    )
                selected, spread = _largest_consistent_ref_subset(
                    observations, max_dist, max_refs, scene=scene
                )
                if len(selected) < min_refs:
                    local_dropped_depth += 1
                    continue
                if use_prior_gate:
                    proposal_xyz = _select_depth_anchor_xyz(scene, selected)
                    reproj = _reproj_error_px(
                        query_image.qvec,
                        query_image.tvec,
                        query_camera,
                        proposal_xyz,
                        query_xys[query_idx],
                    )
                    if reproj is None or reproj > max_reproj:
                        local_reproj_rejected += 1
                        continue
                proposals.append(
                    {
                        "query_idx": int(query_idx),
                        "refs": selected,
                        "spread": spread,
                        "confidence": float(
                            np.mean([obs.confidence for obs in selected])
                        ),
                    }
                )

            proposals = _select_spatially_balanced_proposals(
                proposals,
                query_xys,
                int(getattr(scene, "link_max_tracks_per_query", 2000)),
                int(getattr(scene, "link_grid_rows", 12)),
                int(getattr(scene, "link_grid_cols", 16)),
            )
            return {
                "query_name": query_name,
                "proposals": proposals,
                "malformed_pairs": local_malformed,
                "raw_qref_matches": local_raw_qref,
                "dropped_support": local_dropped_support,
                "dropped_depth_or_spread": local_dropped_depth,
                "reproj_rejected": local_reproj_rejected,
            }

        def commit_query_proposals(query_name, proposals):
            nonlocal linked, reused, merged, dropped_conflict, next_track_id
            query_id = name_to_id[query_name]
            for proposal in proposals:
                query_idx = int(proposal["query_idx"])
                proposal_refs = proposal["refs"]
                owner_ids = {
                    ref_owner[(obs.image_id, obs.point2D_idx)]
                    for obs in proposal_refs
                    if (obs.image_id, obs.point2D_idx) in ref_owner
                }
                existing_query_owner = query_owner.get((query_id, query_idx))
                if existing_query_owner is not None:
                    owner_ids.add(existing_query_owner)

                owner_id = None
                if len(owner_ids) > 1:
                    merged_track = can_merge_tracks(owner_ids)
                    if merged_track is not None:
                        owner_id = min(owner_ids)
                        tracks[owner_id] = merged_track
                        for old_owner in sorted(owner_ids):
                            if old_owner == owner_id:
                                continue
                            tracks.pop(old_owner, None)
                            merged += 1
                        for obs in merged_track.refs.values():
                            ref_owner[(obs.image_id, obs.point2D_idx)] = owner_id
                        for image_id, point2D_idx in merged_track.queries.items():
                            query_owner[(image_id, point2D_idx)] = owner_id
                elif len(owner_ids) == 1:
                    owner_id = next(iter(owner_ids))

                if existing_query_owner is not None and owner_id is None:
                    dropped_conflict += 1
                    continue

                options = []
                owner_query_idx = (
                    tracks[owner_id].queries.get(query_id)
                    if owner_id is not None
                    else None
                )
                if owner_id is not None and (
                    owner_query_idx == query_idx
                    or (
                        owner_query_idx is None
                        and len(tracks[owner_id].queries)
                        < max_query_observations
                    )
                ):
                    refs, accepted = combined_refs(
                        tracks[owner_id], proposal_refs, owner_id=owner_id
                    )
                    if refs is not None:
                        options.append((len(accepted), -_fast_observation_spread(list(refs.values())), owner_id, refs))

                if existing_query_owner is None:
                    refs, accepted = combined_refs(None, proposal_refs, owner_id=None)
                    if refs is not None:
                        options.append((len(accepted), -_fast_observation_spread(list(refs.values())), None, refs))

                if owner_id is None and owner_ids and existing_query_owner is None:
                    for candidate_owner in sorted(owner_ids):
                        if query_id in tracks[candidate_owner].queries:
                            continue
                        refs, accepted = combined_refs(
                            tracks[candidate_owner], proposal_refs, owner_id=candidate_owner
                        )
                        if refs is not None:
                            options.append((len(accepted), -_fast_observation_spread(list(refs.values())), candidate_owner, refs))

                if not options:
                    dropped_conflict += 1
                    continue
                options.sort(key=lambda item: (-item[0], -item[1], item[2] is None, item[2] or 0))
                _, _, chosen_owner, chosen_refs = options[0]
                if chosen_owner is None:
                    chosen_owner = next_track_id
                    next_track_id += 1
                    tracks[chosen_owner] = _FastGeoTrack()
                else:
                    reused += 1
                track = tracks[chosen_owner]
                track.refs = chosen_refs
                track.queries[query_id] = query_idx
                track.query_scores[query_id] = max(
                    float(track.query_scores.get(query_id, 0.0)),
                    float(proposal.get("confidence", 1.0)),
                )
                query_owner[(query_id, query_idx)] = chosen_owner
                for obs in chosen_refs.values():
                    ref_owner[(obs.image_id, obs.point2D_idx)] = chosen_owner
                linked += 1

        if link_workers <= 1:
            for query_number, query_name in enumerate(query_names, start=1):
                result = build_query_proposals(query_name)
                malformed_pairs += result["malformed_pairs"]
                raw_qref_matches += result["raw_qref_matches"]
                dropped_support += result["dropped_support"]
                dropped_depth_or_spread += result["dropped_depth_or_spread"]
                reproj_rejected += result["reproj_rejected"]
                commit_query_proposals(query_name, result["proposals"])
                if query_number % 50 == 0 or query_number == len(query_names):
                    logger.info(
                        f"Multi-ref linker progress: {query_number}/{len(query_names)} "
                        f"queries, active_tracks={len(tracks)}, query_links={linked}."
                    )
        else:
            logger.info(
                f"Multi-ref linker proposal workers={link_workers} "
                f"for {len(query_names)} queries (merge remains serial)."
            )
            # Warm keypoint cache before fan-out to cut lock contention.
            for image_id in images:
                with io_lock:
                    load_source_xys(image_id)
            results_by_name = {}
            with ThreadPoolExecutor(max_workers=link_workers) as pool:
                futures = {
                    pool.submit(build_query_proposals, query_name): query_name
                    for query_name in query_names
                }
                done = 0
                for future in as_completed(futures):
                    result = future.result()
                    results_by_name[result["query_name"]] = result
                    done += 1
                    if done % 50 == 0 or done == len(query_names):
                        logger.info(
                            f"Multi-ref linker proposals: {done}/{len(query_names)} "
                            f"queries prepared."
                        )
            for query_number, query_name in enumerate(query_names, start=1):
                result = results_by_name[query_name]
                malformed_pairs += result["malformed_pairs"]
                raw_qref_matches += result["raw_qref_matches"]
                dropped_support += result["dropped_support"]
                dropped_depth_or_spread += result["dropped_depth_or_spread"]
                reproj_rejected += result["reproj_rejected"]
                commit_query_proposals(query_name, result["proposals"])
                if query_number % 50 == 0 or query_number == len(query_names):
                    logger.info(
                        f"Multi-ref linker progress: {query_number}/{len(query_names)} "
                        f"queries, active_tracks={len(tracks)}, query_links={linked}."
                    )

        def replace_track_owners(owner_ids, chosen_owner, merged_track):
            nonlocal merged
            tracks[chosen_owner] = merged_track
            for old_owner in sorted(owner_ids):
                if old_owner == chosen_owner:
                    continue
                tracks.pop(old_owner, None)
                merged += 1
            for obs in merged_track.refs.values():
                ref_owner[(obs.image_id, obs.point2D_idx)] = chosen_owner
            for image_id, point2D_idx in merged_track.queries.items():
                query_owner[(image_id, point2D_idx)] = chosen_owner

        if query_query_pairs and bool(getattr(scene, "link_query_query", True)):
            minimum_qq_confidence = float(
                getattr(scene, "link_query_query_min_confidence", 0.1)
            )
            query_query_edges = []
            for pair_key, name0, name1 in sorted(
                query_query_pairs,
                key=lambda item: (
                    _natural_sort_key(item[1]),
                    _natural_sort_key(item[2]),
                ),
            ):
                image0_id = name_to_id[name0]
                image1_id = name_to_id[name1]
                xys0 = load_source_xys(image0_id)
                xys1 = load_source_xys(image1_id)
                index_arrays = _match_index_arrays(hfile[pair_key][...])
                if index_arrays is None:
                    malformed_pairs += 1
                    continue
                idx0 = np.asarray(index_arrays[0], dtype=np.int64)
                idx1 = np.asarray(index_arrays[1], dtype=np.int64)
                scores = load_match_scores(pair_key, len(idx0))
                raw_query_query_matches += len(idx0)
                valid = (
                    (idx0 >= 0)
                    & (idx1 >= 0)
                    & (idx0 < len(xys0))
                    & (idx1 < len(xys1))
                    & np.isfinite(scores)
                    & (scores >= minimum_qq_confidence)
                )
                valid_rows = np.flatnonzero(valid)
                if len(valid_rows):
                    valid_rows = valid_rows[
                        np.argsort(-scores[valid_rows], kind="stable")
                    ]
                max_qq_matches = int(
                    getattr(
                        scene,
                        "link_query_query_max_matches_per_pair",
                        500,
                    )
                )
                if max_qq_matches > 0:
                    valid_rows = valid_rows[:max_qq_matches]
                for row in valid_rows:
                    query_query_edges.append(
                        (
                            float(scores[row]),
                            (int(image0_id), int(idx0[row])),
                            (int(image1_id), int(idx1[row])),
                        )
                    )

            # Grow only from already metric-anchored observations.  A max-heap
            # activates newly reached edges and therefore reaches convergence
            # without direction-dependent full-graph passes.  Competing
            # boundary edges are always considered by global RoMa confidence.
            query_query_edges.sort(
                key=lambda item: (-item[0], item[1], item[2])
            )
            adjacency = {}
            for edge_id, (_, observation0, observation1) in enumerate(
                query_query_edges
            ):
                adjacency.setdefault(observation0, []).append(edge_id)
                adjacency.setdefault(observation1, []).append(edge_id)

            edge_heap = []

            def activate_edges(observations):
                edge_ids = set()
                for observation in observations:
                    edge_ids.update(adjacency.get(observation, ()))
                for edge_id in edge_ids:
                    heapq.heappush(
                        edge_heap, (-query_query_edges[edge_id][0], edge_id)
                    )

            activate_edges(query_owner)
            rejected_edges = set()
            while edge_heap:
                _, edge_id = heapq.heappop(edge_heap)
                score, observation0, observation1 = query_query_edges[edge_id]
                owner0 = query_owner.get(observation0)
                owner1 = query_owner.get(observation1)
                if owner0 is None and owner1 is None:
                    continue
                if owner0 is not None and owner1 is not None:
                    if owner0 == owner1:
                        continue
                    merged_track = can_merge_tracks({owner0, owner1})
                    if merged_track is None:
                        rejected_edges.add(edge_id)
                        continue
                    chosen_owner = min(owner0, owner1)
                    replace_track_owners(
                        {owner0, owner1}, chosen_owner, merged_track
                    )
                    query_query_merged += 1
                    activate_edges(
                        (image_id, point2D_idx)
                        for image_id, point2D_idx in merged_track.queries.items()
                    )
                    continue

                chosen_owner = owner0 if owner0 is not None else owner1
                source_observation = (
                    observation0 if owner0 is not None else observation1
                )
                new_observation = (
                    observation1 if owner0 is not None else observation0
                )
                track = tracks.get(chosen_owner)
                if track is None:
                    continue
                image_id, point2D_idx = new_observation
                existing_idx = track.queries.get(image_id)
                if existing_idx is not None and existing_idx != point2D_idx:
                    rejected_edges.add(edge_id)
                    continue
                if existing_idx is None and len(track.queries) >= max_query_observations:
                    rejected_edges.add(edge_id)
                    continue
                current_owner = query_owner.get(new_observation)
                if current_owner is not None and current_owner != chosen_owner:
                    rejected_edges.add(edge_id)
                    continue
                if existing_idx is None:
                    source_score = float(
                        track.query_scores.get(source_observation[0], 1.0)
                    )
                    propagated_score = min(score, source_score)
                    track.queries[image_id] = point2D_idx
                    track.query_scores[image_id] = propagated_score
                    query_owner[new_observation] = chosen_owner
                    query_query_linked += 1
                    linked += 1
                    activate_edges((new_observation,))
            query_query_rejected += len(rejected_edges)
            logger.info(
                "Query-query propagation: "
                f"pairs={len(query_query_pairs)}, raw_matches={raw_query_query_matches}, "
                f"attached={query_query_linked}, merged_tracks={query_query_merged}, "
                f"rejected={query_query_rejected}."
            )

    # Materialize compact, deterministic COLMAP point IDs and bidirectional
    # tracks.  Keep ownership sparse: a full-scene feature file can contain
    # hundreds of millions of unselected 2D observations, while fast mode
    # retains at most a few thousand per query.
    image_point_ids = {image_id: {} for image_id in images}
    points3D = {}
    anchor_quality_rows = []
    for old_track_id in sorted(tracks):
        track = tracks[old_track_id]
        if len(track.refs) < min_refs or len(track.queries) == 0:
            continue
        track_obs = []
        valid = True
        for obs in sorted(track.refs.values(), key=lambda item: item.image_id):
            if obs.point2D_idx in image_point_ids[obs.image_id]:
                valid = False
                break
            track_obs.append((obs.image_id, obs.point2D_idx))
        for image_id, point2D_idx in sorted(track.queries.items()):
            if point2D_idx in image_point_ids[image_id]:
                valid = False
                break
            track_obs.append((image_id, point2D_idx))
        if not valid:
            dropped_conflict += 1
            continue
        point_id = len(points3D) + 1
        fusion = _fuse_depth_anchor(scene, list(track.refs.values()))
        xyz = fusion["xyz"]
        query_confidence = float(
            np.mean(
                np.clip(
                    [track.query_scores.get(image_id, 1.0) for image_id in track.queries],
                    1e-4,
                    1.0,
                )
            )
        )
        fusion["ba_weight"] = float(
            np.clip(
                fusion["ba_weight"] * np.sqrt(query_confidence),
                float(getattr(scene, "anchor_min_ba_weight", 0.05)),
                1.0,
            )
        )
        for image_id, point2D_idx in track_obs:
            image_point_ids[image_id][int(point2D_idx)] = point_id
        points3D[point_id] = Point3D(
            id=point_id,
            xyz=np.asarray(xyz, dtype=float),
            rgb=np.array([0, 0, 0], dtype=np.uint8),
            error=0.0,
            image_ids=np.asarray([obs[0] for obs in track_obs], dtype=int),
            point2D_idxs=np.asarray([obs[1] for obs in track_obs], dtype=int),
        )
        anchor_quality_rows.append(
            {
                "point3D_id": point_id,
                "xyz": np.asarray(xyz, dtype=np.float32),
                "covariance": np.asarray(fusion["covariance"], dtype=np.float32),
                "uncertainty_m": float(fusion["uncertainty_m"]),
                "spread_m": float(fusion["spread_m"]),
                "threshold_m": float(fusion["threshold_m"]),
                "confidence": float(fusion["confidence"]),
                "query_confidence": query_confidence,
                "ba_weight": float(fusion["ba_weight"]),
                "reproj_rmse_px": float(fusion["reproj_rmse_px"]),
                "refine_success": bool(fusion["refine_success"]),
                "n_refs": int(fusion["n_refs"]),
                "n_queries": int(len(track.queries)),
            }
        )

    if bool(getattr(scene, "fast_compact_observations", True)):
        used_indices = {}
        for image_id, image in list(images.items()):
            ownership = image_point_ids[image_id]
            used = np.asarray(sorted(ownership), dtype=np.int64)
            used_indices[image_id] = used
            if len(used):
                xys = load_source_xys(image_id)[used]
                point_ids = np.asarray(
                    [ownership[int(old_idx)] for old_idx in used], dtype=np.int64
                )
            else:
                xys = np.zeros((0, 2), dtype=float)
                point_ids = np.empty(0, dtype=np.int64)
            images[image_id] = Image(
                id=image.id,
                qvec=image.qvec,
                tvec=image.tvec,
                camera_id=image.camera_id,
                name=image.name,
                xys=xys,
                point3D_ids=point_ids,
            )
        for point_id, point3D in list(points3D.items()):
            compact_idxs = []
            for image_id, old_idx in zip(point3D.image_ids, point3D.point2D_idxs):
                used = used_indices[int(image_id)]
                new_idx = int(np.searchsorted(used, int(old_idx)))
                if new_idx >= len(used) or int(used[new_idx]) != int(old_idx):
                    raise RuntimeError(
                        f"Lost observation while compacting point {point_id}: "
                        f"image={int(image_id)} point2D={int(old_idx)}"
                    )
                compact_idxs.append(new_idx)
            points3D[point_id] = Point3D(
                id=point3D.id,
                xyz=point3D.xyz,
                rgb=point3D.rgb,
                error=point3D.error,
                image_ids=point3D.image_ids,
                point2D_idxs=np.asarray(compact_idxs, dtype=int),
            )
    else:
        for image_id, image in list(images.items()):
            xys = load_source_xys(image_id)
            point_ids = np.full(len(xys), -1, dtype=np.int64)
            for old_idx, point_id in image_point_ids[image_id].items():
                point_ids[int(old_idx)] = int(point_id)
            images[image_id] = Image(
                id=image.id,
                qvec=image.qvec,
                tvec=image.tvec,
                camera_id=image.camera_id,
                name=image.name,
                xys=xys,
                point3D_ids=point_ids,
            )

    write_model(cameras, images, points3D, model_dir, ext=".bin")
    write_model(cameras, images, points3D, model_dir, ext=".txt")
    quality_path, weights_path, _ = _write_anchor_quality_artifacts(
        model_dir,
        anchor_quality_rows,
        points3D,
        extra_summary={
            "n_tracks_with_multiple_queries": int(
                sum(row["n_queries"] > 1 for row in anchor_quality_rows)
            ),
            "n_query_observations": int(
                sum(row["n_queries"] for row in anchor_quality_rows)
            ),
            "raw_query_ref_matches": int(raw_qref_matches),
            "raw_query_query_matches": int(raw_query_query_matches),
            "query_query_attached": int(query_query_linked),
            "query_query_merged_tracks": int(query_query_merged),
            "query_query_rejected": int(query_query_rejected),
        },
    )
    logger.info(
        f"Built {len(points3D)} multi-ref geo tracks with {linked} query observations "
        f"from {raw_qref_matches} q-ref matches; reused={reused}, merged={merged}, "
        f"dropped support={dropped_support}, depth/spread={dropped_depth_or_spread}, "
        f"conflict={dropped_conflict}, prior_reproj={reproj_rejected}, "
        f"malformed_pairs={malformed_pairs}; quality={quality_path.name}, "
        f"weights={weights_path.name}."
    )
    return linked, dropped_conflict


def analyze_ba_constraints(
    model_dir,
    scene,
    output_path=None,
    min_obs_threshold=30,
):
    """Summarize per-image 2D-3D constraints available for geo-anchor BA."""
    cameras, images, points3D = read_model(model_dir, ext=".bin")
    query_rows = []
    ref_rows = []
    for image in images.values():
        name = osp.basename(image.name)
        n_2d = int(image.xys.shape[0])
        n_3d = int(np.sum(image.point3D_ids > 0))
        row = {"name": name, "n_2d": n_2d, "n_3d_linked": n_3d}
        if scene.is_reference(name):
            ref_rows.append(row)
        else:
            query_rows.append(row)

    n_3d_vals = [row["n_3d_linked"] for row in query_rows]
    zero_obs = [row["name"] for row in query_rows if row["n_3d_linked"] == 0]
    below_thr = [
        row["name"]
        for row in query_rows
        if 0 < row["n_3d_linked"] < min_obs_threshold
    ]

    ref_obs_per_track = []
    query_obs_per_track = []
    for point3D in points3D.values():
        n_track_ref = 0
        n_track_query = 0
        for image_id in point3D.image_ids:
            if scene.is_reference(osp.basename(images[int(image_id)].name)):
                n_track_ref += 1
            else:
                n_track_query += 1
        ref_obs_per_track.append(n_track_ref)
        query_obs_per_track.append(n_track_query)

    min_required_refs = int(getattr(scene, "link_min_ref_observations", 2))
    insufficient_ref_tracks = sum(
        count < min_required_refs for count in ref_obs_per_track
    )
    ref_only_tracks = sum(count == 0 for count in query_obs_per_track)

    report = {
        "n_images": len(images),
        "n_ref_images": len(ref_rows),
        "n_query_images": len(query_rows),
        "n_points3D": len(points3D),
        "n_tracks_with_ref_obs": int(sum(count > 0 for count in ref_obs_per_track)),
        "n_tracks_with_multiple_ref_obs": int(
            sum(count >= 2 for count in ref_obs_per_track)
        ),
        "n_tracks_below_required_ref_obs": int(insufficient_ref_tracks),
        "n_ref_only_tracks": int(ref_only_tracks),
        "ref_observations_per_track": {
            "min": int(min(ref_obs_per_track)) if ref_obs_per_track else 0,
            "median": float(np.median(ref_obs_per_track)) if ref_obs_per_track else 0.0,
            "max": int(max(ref_obs_per_track)) if ref_obs_per_track else 0,
        },
        "min_obs_threshold": min_obs_threshold,
        "query_n_3d_linked": {
            "min": int(min(n_3d_vals)) if n_3d_vals else 0,
            "max": int(max(n_3d_vals)) if n_3d_vals else 0,
            "mean": float(np.mean(n_3d_vals)) if n_3d_vals else 0.0,
            "median": float(np.median(n_3d_vals)) if n_3d_vals else 0.0,
            "p10": float(np.percentile(n_3d_vals, 10)) if n_3d_vals else 0.0,
            "p90": float(np.percentile(n_3d_vals, 90)) if n_3d_vals else 0.0,
        },
        "queries_zero_3d_links": len(zero_obs),
        "queries_below_threshold": len(below_thr),
        "fraction_queries_zero_3d_links": (
            len(zero_obs) / len(query_rows) if query_rows else 0.0
        ),
        "fraction_queries_below_threshold": (
            len(below_thr) / len(query_rows) if query_rows else 0.0
        ),
        "sample_zero_obs_queries": zero_obs[:20],
        "sample_below_threshold_queries": below_thr[:20],
    }

    sufficient = (
        len(zero_obs) == 0
        and len(below_thr) <= max(1, int(0.01 * len(query_rows)))
        and insufficient_ref_tracks == 0
        and ref_only_tracks == 0
    )
    report["ba_constraints_likely_sufficient"] = sufficient

    logger.info(
        "BA constraint analysis: "
        f"{len(query_rows)} query images, "
        f"median {report['query_n_3d_linked']['median']:.0f} 2D-3D links/image, "
        f"{len(zero_obs)} with zero links, "
        f"{len(below_thr)} below {min_obs_threshold}, "
        f"{insufficient_ref_tracks} tracks below {min_required_refs} refs, "
        f"{ref_only_tracks} ref-only tracks, "
        f"likely_sufficient={sufficient}"
    )

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
    return report
