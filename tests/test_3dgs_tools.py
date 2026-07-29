from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def load_exporter():
    path = ROOT / "scripts" / "export_3dgs_scene.py"
    spec = importlib.util.spec_from_file_location("export_3dgs_scene", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_shared_ba_intrinsics(tmp_path: Path) -> None:
    intrinsics = tmp_path / "query_intrinsics.txt"
    intrinsics.write_text(
        "query_0.png OPENCV 960 540 700 701 480.5 270.5 0 0 0 0\n"
        "query_1.png OPENCV 960 540 700 701 480.5 270.5 0 0 0 0\n",
        encoding="utf-8",
    )
    assert load_exporter().load_intrinsics(intrinsics, 1, 1) == (
        960, 540, 700.0, 701.0, 480.5, 270.5
    )


def test_normalized_pose_export_is_direct_colmap_c2w() -> None:
    exporter = load_exporter()
    pose = np.asarray([1.0, 2.0, 3.0, 10.0, -20.0, 35.0])
    center = pose[:3].copy()
    r_w2c, t_w2c = exporter.pose_to_w2c(
        pose, center, coordinate_system="normalized"
    )

    expected_c2w = np.eye(4)
    expected_c2w[:3, :3] = Rotation.from_euler(
        "xyz", pose[3:6], degrees=True
    ).as_matrix()
    expected_c2w[:3, 3] = center
    actual_w2c = np.eye(4)
    actual_w2c[:3, :3] = r_w2c
    actual_w2c[:3, 3] = t_w2c
    np.testing.assert_allclose(actual_w2c, np.linalg.inv(expected_c2w), atol=1e-12)


def test_write_strict_3dgs_report(tmp_path: Path) -> None:
    model, scene, work = tmp_path / "model", tmp_path / "scene", tmp_path / "work"
    model.mkdir()
    scene.mkdir()
    work.mkdir()
    key = "ours_30000"
    (model / "results.json").write_text(
        json.dumps({key: {"PSNR": 30.25, "SSIM": 0.92, "LPIPS": 0.07}}),
        encoding="utf-8",
    )
    per = {metric: {"00000.png": value} for metric, value in (("PSNR", 30.25), ("SSIM", 0.92), ("LPIPS", 0.07))}
    (model / "per_view.json").write_text(json.dumps({key: per}), encoding="utf-8")
    (scene / "scene_meta.json").write_text(
        json.dumps({"n_images": 8, "poses_fixed": True, "poses": "poses.txt", "intrinsics": "K.txt"}),
        encoding="utf-8",
    )
    point_cloud = model / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    point_cloud.parent.mkdir(parents=True)
    point_cloud.write_bytes(b"ply\n")
    report = work / "roma_sfm_quality_report.txt"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "write_3dgs_report.py"),
         "--model", str(model), "--scene", str(scene), "--work", str(work),
         "--iterations", "30000", "--output", str(report)],
        check=True,
    )
    text = report.read_text(encoding="utf-8")
    assert "PSNR        : 30.2500000" in text
    assert "poses fixed : True" in text
    assert report.with_suffix(".json").is_file()
