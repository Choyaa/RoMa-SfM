from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def test_prepare_airzoo_shared_pose_and_generated_pairs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "sequence"
    query_dir, ref_dir = source / "query", source / "ref"
    query_dir.mkdir(parents=True)
    ref_dir.mkdir()

    for directory in (query_dir, ref_dir):
        for index in range(2):
            Image.new("RGB", (8, 6), color=(index, 0, 0)).save(directory / f"{index}_0.png")
    for index in range(2):
        np.save(ref_dir / f"{index}_0.npy", np.full((6, 8), index + 1, dtype=np.float32))

    (source / "ref.txt").write_text(
        "0_0.png 8.0 47.0 500.0 0.0 70.0 10.0\n"
        "1_0.png 8.1 47.1 501.0 0.0 70.0 11.0\n",
        encoding="utf-8",
    )
    (source / "intrinsics_meta.json").write_text(
        json.dumps({"width": 8, "height": 6, "fx": 5, "fy": 5, "cx": 4, "cy": 3}),
        encoding="utf-8",
    )

    output = tmp_path / "prepared"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "prepare_airzoo_scene.py"),
            "--input",
            str(source),
            "--output",
            str(output),
            "--topk-ref",
            "2",
            "--query-neighbors",
            "1",
        ],
        check=True,
    )

    assert (output / "images" / "query_0_0.png").is_symlink()
    assert (output / "images" / "ref_0_0.png").is_symlink()
    assert (output / "depths" / "ref_0_0.npy").is_symlink()
    assert (output / "reference_poses.txt").read_text().startswith("ref_0_0.png 8")
    assert (output / "query_prior_poses.txt").read_text().startswith("query_0_0.png 8")

    pairs = set((output / "pairs.txt").read_text(encoding="utf-8").splitlines())
    assert "query_0_0.png query_1_0.png" in pairs
    assert len([line for line in pairs if " ref_" in line]) == 4
    assert len(pairs) == 5
