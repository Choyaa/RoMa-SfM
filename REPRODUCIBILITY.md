# Reproducibility

## Vendored baselines

The repository contains the exact runtime source used by this pipeline, so a
sibling checkout is not required. The upstream baselines from which the local
integration evolved were:

| Component | Baseline revision | Vendored path |
| --- | --- | --- |
| RoMaV2 | `7151f384` | `third_party/RoMaV2` |
| DetectorFreeSfM | `4a370f18` | `third_party/DetectorFreeSfM` |
| HLoc | `8ea1b333` | `third_party/DetectorFreeSfM/third_party/Hierarchical_Localization` |
| COLMAP | `03a3bc64` | `third_party/DetectorFreeSfM/colmap` |
| Gaussian Splatting | `54c035f7` | `third_party/gaussian-splatting` |
| diff-gaussian-rasterization | `9c5c2028` | `third_party/gaussian-splatting/submodules/diff-gaussian-rasterization` |
| simple-knn | `1272e21a` | `third_party/gaussian-splatting/submodules/simple-knn` |
| fused-ssim | `86710c2d` | `third_party/gaussian-splatting/submodules/fused-ssim` |

The vendored files include uncommitted/local integration changes beyond these
baselines. Treat the files in this repository, not the upstream SHA alone, as
the reproducible source of truth.

## Clean-machine procedure

```bash
git clone <your-repository-url> RoMa-SfM
cd RoMa-SfM
bash scripts/bootstrap.sh
conda activate roma-sfm
python -m pytest -q
```

Verify the weighted BA executable:

```bash
third_party/DetectorFreeSfM/colmap/build/src/exe/colmap \
  incremental_model_refiner --help | grep point3D_weights_path
```

Then copy `examples/airzoo_input_template`, fill its `query/`, `ref/`, shared
`ref.txt` and `intrinsics_meta.json`, and launch with `scripts/run_sfm.sh` as
documented in the README. `pairs.txt` and the flattened internal scene are
generated automatically inside the work directory.

For the complete fixed-pose 3DGS validation and final PSNR/SSIM/LPIPS report,
launch `scripts/run_full_pipeline.sh` instead. The CUDA extension sources are
ordinary vendored directories rather than Git submodules, so a normal clone is
sufficient.

## Version capture

Before a published experiment, save:

```bash
git rev-parse HEAD
conda env export --from-history > run_environment_history.yml
third_party/DetectorFreeSfM/colmap/build/src/exe/colmap -h
nvidia-smi
```

Also archive the effective YAML, `matching_manifest.json`, all four H5 files,
`geo_anchor_stats_summary.json`, `point3D_weights.txt`, BA log and final COLMAP
model. Dataset image/depth checksums should be stored outside Git when the data
cannot be redistributed.

## Cache validity

Matching reuse is allowed only when all of the following still match:

- exact pair set and pair mode;
- image basename, size and modification timestamp fingerprints;
- RoMa matcher configuration;
- subpixel aggregation schema;
- `keypoints.h5`, `matches.h5`, `keypoint_scores.h5`, and
  `match_scores.h5` shape/key alignment.

Changing q-q neighbors, confidence semantics, images or aggregation requires a
new matching stage. Old two-file H5 caches intentionally fail validation.

## External downloads

Source code is vendored, but neural weights are not. The first RoMaV2 run uses
Torch Hub to download the official RoMaV2 checkpoint and pinned DINOv3 source
/ weights into the user's cache. For offline reproduction, populate that cache
in advance and record its artifact checksums; do not commit large checkpoints
to this repository.

## Known boundary

Anchor covariance is conditional on the supplied reference pose, reference
intrinsics and depth. Multi-reference agreement rejects independent errors but
cannot detect a common bias shared by all references. BA convergence, camera
trajectory jumps and final SfM-to-pose alignment must therefore be checked in
addition to match/anchor counts.
