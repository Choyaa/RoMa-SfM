# RoMa-SfM (`GIM` branch)

Portable **GIM-RoMa** matching + multi-reference depth anchors + weighted COLMAP
bundle adjustment + fixed-pose 3D Gaussian Splatting quality validation. This
branch replaces the default RoMaV2 matcher with
[GIM](https://github.com/xuelunshen/gim) (`gim_roma`). RoMaV2 sources remain
under `third_party/RoMaV2` but are unused by the default pipeline.

The pipeline preserves matcher subpixel coordinates and confidence, builds tracks
with multiple reference and query observations, fuses multiple depth anchors,
estimates anchor uncertainty, and uses continuous per-point weights in BA.

## Repository layout

```text
RoMa-SfM/
├── roma_sfm/                         # pipeline implementation
│   └── match_gim_roma.py             # GIM-RoMa pairwise matcher
├── scripts/
│   ├── bootstrap.sh                  # create one Conda env + build COLMAP
│   ├── download_gim_roma_ckpt.sh     # fetch gim_roma_100h.ckpt
│   ├── run_sfm.sh                    # foreground/background launcher
│   ├── run_full_pipeline.sh          # SfM -> fixed-pose 3DGS -> metrics
│   ├── prepare_airzoo_scene.py       # convert query/ref input + generate pairs
│   ├── export_3dgs_scene.py          # BA pose/model -> 3DGS scene
│   ├── write_3dgs_report.py          # strict PSNR/SSIM/LPIPS report
│   ├── run_roma_sfm.py               # Python entry point
│   └── prepare_scene.py              # import an already-prepared scene
├── configs/
├── examples/airzoo_input_template/
├── third_party/
│   ├── gim/                          # GIM / GIM-RoMa (weights not in git)
│   ├── RoMaV2/                       # legacy, unused by default
│   ├── gaussian-splatting/           # trainer, renderer, metrics, CUDA source
│   └── DetectorFreeSfM/
│       ├── src/                      # minimal geo-anchor/BA runtime
│       ├── third_party/Hierarchical_Localization/
│       └── colmap/                   # modified, pinned COLMAP source
├── environment.yml                   # the only Conda environment
└── THIRD_PARTY_LICENSES.md
```

`data/`, `runs/`, weights, checkpoints, caches and compiled `build/` directories
are ignored by Git. Download GIM-RoMa weights after clone:

```bash
bash scripts/download_gim_roma_ckpt.sh
```

## Why there used to be two Conda environments

The original integration reused the complete legacy DetectorFreeSfM stack
(Python 3.9, Torch 1.8, pycolmap 0.3) while current RoMaV2 requires modern
Python/Torch. Those complete training stacks conflict, so matching and BA were
previously split across two environments.

This repository vendors only the DetectorFreeSfM geo-anchor/BA fast path and
updates it for Python 3.11, NumPy 2 and pycolmap 4. The neural DetectorFreeSfM
training/matcher stack is not imported. Therefore the whole RoMa-SfM pipeline
uses one environment. The custom COLMAP executable is compiled C++ software,
not a second Conda environment.

## Installation

Tested target: Ubuntu/Linux, NVIDIA driver compatible with CUDA 12.1.

Install COLMAP build dependencies once:

```bash
sudo apt update
sudo apt install -y \
  build-essential libboost-all-dev libeigen3-dev libceres-dev libsuitesparse-dev \
  libfreeimage-dev libmetis-dev libgoogle-glog-dev libgflags-dev \
  libsqlite3-dev libglew-dev libgl1-mesa-dev
```

Create the single environment, compile the vendored 3DGS CUDA extensions, and
build the vendored headless custom COLMAP:

```bash
cd RoMa-SfM
bash scripts/bootstrap.sh
conda activate roma-sfm
```

The resulting executable is:

```text
third_party/DetectorFreeSfM/colmap/build/src/exe/colmap
```

`bootstrap.sh` verifies that it exposes `--point3D_weights_path`. Standard
COLMAP does not implement the weighted fixed-anchor BA used here.

Gaussian Splatting compilation requires an NVIDIA driver and CUDA compiler.
`environment.yml` installs CUDA Toolkit 12.1 into this same `roma-sfm`
environment. A separate `feature_3dgs` environment is not used.

On first matching run, RoMaV2 downloads `romav2.pt` from its official GitHub
release and loads the pinned DINOv3 Torch Hub revision. That first run needs
internet access; later runs use the local Torch cache.

## Input data format

The public input format matches the AirZoo `Train/<sequence>` directories.
Start from
[`examples/airzoo_input_template`](examples/airzoo_input_template/README.md):

```text
sequence/
├── query/
│   ├── 0_0.png
│   └── 1_0.png
├── ref/
│   ├── 0_0.png
│   ├── 0_0.npy
│   ├── 1_0.png
│   └── 1_0.npy
├── ref.txt
└── intrinsics_meta.json
```

The launcher strictly checks pose coverage, reference RGB/depth pairing, image
size and depth shape. Any mismatch is an error; inputs are never silently
skipped.

### Query and reference images

- `query/` contains query RGB images whose poses will be optimized.
- `ref/` contains accurate rendered/reference RGB images and their same-stem
  depth arrays. Query and reference images may have the same basename because
  they are in separate directories.
- Images use `png`, `jpg`, or `jpeg` and must match `intrinsics_meta.json`.

### Shared pose table

`ref.txt` is shared by the two folders and has one row per original basename:

```text
image_name lon_deg lat_deg altitude_m roll_deg pitch_deg yaw_deg
```

Example:

```text
0_0.png 8.685700 47.322200 770.0 0.0 70.0 10.0
```

- Longitude comes before latitude; altitude is ellipsoidal WGS84 height in
  metres; angles are degrees.
- For `ref/<name>`, the row is an accurate fixed reference pose. For
  `query/<name>`, the same table supplies an initialization prior which BA may
  refine. If the same basename exists in both folders, it intentionally uses
  the same row.
- This is not COLMAP `qvec/tvec`. Internally it is converted from local ENU to
  ECEF camera-to-world using the project camera-axis convention. For historical
  compatibility the stored `roll,pitch,yaw` fields are passed to SciPy's
  extrinsic `xyz` rotation as `[pitch, roll, yaw]`, followed by the camera Y/Z
  axis flip. Do not feed a generic Euler or COLMAP world-to-camera matrix into
  these files without applying this exact conversion.

For CityGaussian model-space poses, add `"coordinate_system": "normalized"`
to `intrinsics_meta.json`. Pose rows then mean
`name x y z euler_x euler_y euler_z`: local translation and SciPy `xyz` Euler
angles in degrees, with no WGS84/ECEF conversion or camera-axis swap.

### Intrinsics

`intrinsics_meta.json`:

```json
{
  "width": 960,
  "height": 540,
  "fx": 675.0,
  "fy": 675.0,
  "cx": 480.0,
  "cy": 270.0,
  "coordinate_system": "ecef"
}
```

The preferred input filename is `intrinsics_meta.json`. For existing AirZoo
sequences, `optimized_intrinsics.json` with the same six fields is accepted as
a legacy fallback. `scripts/run_sfm.sh` reads it and writes
`work/scene_config.yaml` with
the matching `reference_K` and image size before launching the core pipeline.
Query intrinsics are initialized from this calibration; with
`share_query_camera: true`, all queries share one camera whose focal/distortion
parameters may be refined according to the BA config.

Normalized CityGaussian scenes may additionally set `"black_bg_thresh": 10`.
The AirZoo launcher uses 10 by default for normalized scenes and rejects
reference pixels whose mean RGB is at or below that value, even if the renderer
wrote a positive depth. This prevents black sky/empty Gaussians from becoming
geo anchors; ECEF scenes are unaffected.

### Reference depth

- Only reference images require depth; query depth is not used.
- Put each reference depth beside its image as `ref/<stem>.npy`, shape `H x W`,
  numeric dtype.
- Values are camera optical-axis Z depth, not Euclidean camera-to-point range.
- After multiplication by `geo_anchor.depth_scale`, the unit must be metres.
- The depth map must be pixel-aligned with its reference RGB and calibration.
  Geo anchors are sampled at RoMa subpixel positions.

The core reader also supports H5, PNG and TIFF depth, but the strict scene
validator and template intentionally standardize on NPY for portability.

### What is `pairs.txt`?

It is not an input file and it does not contain feature matches. It is an
automatically generated task list telling RoMa which two images to match. The
generated internal file has two names per line, for example:

```text
query_0_0.png ref_0_0.png
query_0_0.png ref_1_0.png
query_0_0.png query_1_0.png
```

The preparation script connects every query to the nearest 30 references by
frame number (or WGS84 distance when frame numbers are unavailable). This
provides the multiple reference observations needed by multi-reference anchor
fusion. It also adds two forward temporal query-query neighbors so query tracks
can connect across frames. It does not generate reference-reference or
all-to-all pairs. Change these bounds with `--topk-ref` and
`--query-neighbors`.

Before matching, `run_sfm.sh` automatically creates this internal layout under
`work/prepared_scene/`:

```text
prepared_scene/
├── images/                       # query_<name>, ref_<name> links/copies
├── depths/                       # ref_<stem>.npy links/copies
├── query_images.txt
├── reference_images.txt
├── query_prior_poses.txt
├── reference_poses.txt
├── pairs.txt
└── intrinsics_meta.json
```

The `query_`/`ref_` prefixes exist only internally to disambiguate identical
basenames. Normally users should not edit this directory.

To generate only the internal scene for inspection:

```bash
python scripts/prepare_airzoo_scene.py \
  --input /data/Train/switzerland_seq1 \
  --output runs/sw1/prepared_scene \
  --topk-ref 30 --query-neighbors 2
```

Advanced users may still import an already prepared DetectorFree-style scene:

```bash
python scripts/prepare_scene.py \
  --src-scene /data/prepared_scene \
  --dst-scene data/my_scene \
  --query-neighbor-pairs 2
```

Add `--copy` to copy images/depths instead of symlinking them.

## Run SfM

Foreground:

```bash
conda activate roma-sfm
bash scripts/run_sfm.sh \
  --input /absolute/path/to/Train/switzerland_seq1 \
  --work /absolute/path/to/work
```

Background:

```bash
bash scripts/run_sfm.sh \
  --input /absolute/path/to/Train/switzerland_seq1 \
  --work /absolute/path/to/work \
  --background
```

The background command prints its PID, log path and `tail -f` command. To use a
different configuration, add `--config configs/default.yaml`. `--skip-match`
is accepted only when the work directory already has a valid schema-v2
manifest plus all four aligned H5 files.

`--scene /path/to/prepared_scene` remains available as an advanced alternative
to `--input`; do not pass both. `--copy-input` copies RGB/depth into the work
directory instead of creating relative symlinks.

Equivalent Python entry point:

```bash
python scripts/run_roma_sfm.py \
  --scene /absolute/path/to/scene \
  --work /absolute/path/to/work \
  --config configs/full_dji.yaml
```

## Complete SfM + fixed-pose 3DGS validation

The recommended end-to-end command runs:

```text
AirZoo input -> RoMa matching -> multi-ref SfM/weighted BA
              -> fixed-pose 3DGS -> held-out renders
              -> PSNR / SSIM / LPIPS report
```

Foreground:

```bash
conda activate roma-sfm
bash scripts/run_full_pipeline.sh \
  --input /absolute/path/to/Train/switzerland_seq1 \
  --work runs/switzerland_seq1 \
  --iterations 30000
```

Background, including the long 3DGS stage:

```bash
bash scripts/run_full_pipeline.sh \
  --input /absolute/path/to/Train/switzerland_seq1 \
  --work runs/switzerland_seq1 \
  --iterations 30000 \
  --background
```

The standard Gaussian Splatting trainer does not optimize camera poses, so the
RoMa-SfM BA poses remain fixed. `--eval` holds out every eighth view; the
pipeline renders those views and compares them with the query RGB ground truth.
It initializes Gaussians from the BA point cloud after camera-based Sim(3)
alignment and uses the final BA shared intrinsics.

The final files are:

```text
/path/to/Train/switzerland_seq1/roma_sfm_quality_report.txt
/path/to/Train/switzerland_seq1/roma_sfm_quality_report.json
work/3dgs/model/results.json
work/3dgs/model/per_view.json
work/3dgs/model/test/ours_30000/{renders,gt}/
```

The text report contains final PSNR, SSIM, LPIPS, test-view count, fixed-pose
flag and model/render paths. It is written only after the aggregate metrics,
per-view metrics and final iteration point cloud pass validation.

Resume controls:

- `--skip-match`: reuse a valid RoMa H5 cache and rerun SfM onward.
- `--skip-sfm`: reuse `work/colmap_ba` and run 3DGS onward.
- `--skip-train`: reuse the final 3DGS model and only render/score it.
- `--max-frames N`: evenly select N query images for a quicker experiment.
- `--max-sfm-points N`: cap the aligned SfM initialization point count.

## Main outputs

```text
work/
├── keypoints.h5                 # confidence-weighted subpixel coordinates
├── matches.h5
├── keypoint_scores.h5
├── match_scores.h5
├── matching_manifest.json
├── colmap_coarse/
├── colmap_ba/
│   ├── cameras.bin
│   ├── images.bin
│   ├── points3D.bin
│   ├── query_poses_wgs84_euler.txt
│   ├── query_intrinsics.txt
│   ├── geo_anchor_stats.h5
│   ├── geo_anchor_stats_summary.json
│   ├── point3D_weights.txt
│   └── ba_constraints_ba.json
├── 3dgs/
│   ├── sfm_model_txt/
│   ├── scene/
│   └── model/
│       ├── point_cloud/iteration_30000/point_cloud.ply
│       ├── test/ours_30000/{renders,gt}/
│       ├── results.json
│       └── per_view.json
```

The quality report is written beside the input trajectory by default rather
than under `work/`; use `--report FILE` to choose another location.

The adaptive anchor gate starts at 0.1 m and can expand only to its configured
hard cap (at most 2 m). Accepted multi-reference anchors are fused rather than
choosing one depth point. Spread and conditional covariance lower their BA
weight. High common-mode error shared by all reference poses/depth maps cannot
be detected by multi-reference consistency alone, so accurate ref calibration
and depth remain essential.

## Reproducibility and licensing

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for source baselines, cache rules
and validation commands. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
before redistribution. Do not remove the license files nested in
`third_party/`, especially those belonging to COLMAP bundled libraries.

## Upload to GitHub

This directory is intentionally not initialized as a Git repository. Review
the third-party licenses and choose a license for your own RoMa-SfM code, then:

```bash
cd RoMa-SfM
git init
git add .
git status --short
git commit -m "Portable RoMa-SfM"
git branch -M main
git remote add origin <your-github-repository-url>
git push -u origin main
```

Use Git rather than uploading a ZIP of the working directory. `.gitignore`
excludes the local multi-GB `data/`, `runs/`, checkpoints, H5 caches, logs and
compiled COLMAP build, while retaining the small vendored source and licenses.
