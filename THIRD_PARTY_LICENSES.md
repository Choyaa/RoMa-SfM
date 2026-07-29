# Third-party sources

This repository vendors the runtime source required for reproducible SfM and
fixed-pose 3DGS evaluation:

- `third_party/gim`: GIM (including GIM-RoMa), MIT License. See its `LICENSE`.
  The `gim_roma_100h.ckpt` weight is downloaded separately (see
  `scripts/download_gim_roma_ckpt.sh`); it is not redistributed here.
- `third_party/RoMaV2`: legacy RoMaV2 sources retained unused, MIT License.
- `third_party/DetectorFreeSfM`: DetectorFreeSfM runtime subset, Apache-2.0.
- `third_party/DetectorFreeSfM/third_party/Hierarchical_Localization`: HLoc,
  Apache-2.0.
- `third_party/DetectorFreeSfM/colmap`: modified COLMAP, BSD 3-Clause. See
  `COPYING.txt`; bundled libraries retain their own license files under `lib/`.
- `third_party/gaussian-splatting`: GraphDECO Gaussian Splatting and its
  diff-gaussian-rasterization, simple-knn and fused-ssim components. See the
  nested license files. In particular, the main Gaussian Splatting license is
  for non-commercial research/evaluation; review it before publishing or
  redistributing this repository.

The vendored code includes local RoMa-GIM-SfM integration changes. Upstream
baseline revisions are recorded in `REPRODUCIBILITY.md`.
