from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path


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
