# AirZoo input template

Copy this directory and replace the examples with one trajectory:

```text
trajectory/
├── query/                         # query RGB images
├── ref/                           # reference RGB + same-stem NPY depth
├── ref.txt                        # shared reference poses / query priors
└── intrinsics_meta.json
```

`ref.txt` has one row per original basename:

```text
image_name lon_deg lat_deg altitude_m roll_deg pitch_deg yaw_deg
```

Run in the single `roma-sfm` environment:

```bash
bash scripts/run_sfm.sh \
  --input examples/airzoo_input_template \
  --work runs/template \
  --background
```

This template has no RGB/depth arrays, so add them before running. The launcher
generates image lists, separated pose tables and `pairs.txt` internally.
