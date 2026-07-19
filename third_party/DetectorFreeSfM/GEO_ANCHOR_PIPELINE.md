# DetectorFreeSfM Geo-Anchor 优化流程（AirZoo / YouTube）

> 本文档描述 **当前生产路径**：AirZoo YouTube 轨迹上跑的 DetectorFreeSfM + geo-anchor。  
> 供方案评审（可替换匹配器 / 去掉 MultiviewMatcher / 换 BA 后端等）。  
> 论文原版通用流程见根目录 [`README.md`](README.md)。

驱动脚本：`AirZoo-Youtube-Process/4_run_detectorfree_sfm.sh`（参数来自 `2_targetloc.sh`）  
核心入口：`eval_dataset.py` → `src/detectorfree_sfm.py`

方法输出目录名：

```
SfM_dataset/AirZooYoutube/{seq}/
  DetectorFreeSfM_loftr_official_coarse_only__scratch_no_intrin_geo_anchor/
```

---

## 总览

```
Train/{seq}/query + ref(+depth.npy) + ref.txt
        │
        ▼
[A] AirZoo 场景准备（pairs / 内参 / prior）
        │
        ▼
[B] LoFTR official · coarse_only 匹配
        → keypoints.h5 + matches.h5
        │
        ▼
[C] Coarse geo-anchor SfM
   C1  prior-init（ref+query 全部以 prior 位姿入模；ref 深度反投影种子 3D）
   C2  默认 point_triangulator（poses/K 冻结）
       可选 skip_point_triangulation → 仅按 match 把 query 链到 ref 深度点
   C3  geo surgery：
         · 丢弃仅 query 的 track
         · 恢复 ref 相机为真值
         · 用 ref depth 覆盖 3D → fixed_points3D.txt
         · 把 query 位姿重置回 prior
        │
        ▼
[D] Post-optimization × 2
   D1  MultiviewMatcher：只精修 query 2D（ref 2D 冻结）
   D2  incremental_model_refiner（自定义 COLMAP fork）
         · fixed_images = refs（位姿+相机常量）
         · fixed_points3D = 深度锚（3D 常量；跳过 track merge/filter）
         · 优化 query 位姿（± 共享 OPENCV 内参）
   D3  偶迭代 image_registrator 补注册
        │
        ▼
[E] 导出 query_poses_wgs84_euler.txt → Train/{seq}/query.txt
```

```mermaid
flowchart TD
  A[pairs.txt + images] --> B[LoFTR coarse_only]
  B --> C[keypoints.h5 / matches.h5]
  C --> D[prior_init model + ref depth XYZ]
  D --> E{skip_point_triangulation?}
  E -->|no 默认| F[COLMAP point_triangulator fixed poses]
  E -->|yes| G[link_query_obs from matches]
  F --> H[filter ref-only tracks]
  G --> H
  H --> I[restore ref cams + inject depth anchors]
  I --> J[apply query priors]
  J --> K[MultiviewMatcher: refine query kpts only]
  K --> L[incremental_model_refiner BA]
  L --> M[clamp roll / export query poses+K]
```

---

## [A] 场景准备

| 项 | 内容 |
|----|------|
| 输入 | `query/*.png`、`ref/*.png` + `ref/*.npy`（metric depth）、`ref.txt`（WGS84+Euler） |
| 写出 | `images/`、`depths/`、`pairs.txt`、`poses_wgs84/`、`intrinsics_meta.json` |
| 场景根 | `DetectorFreeSfM/SfM_dataset/AirZooYoutube/{seq}/` |

**配对图：**

- query↔query：时序邻居 `QUERY_NEIGHBOR_PAIRS`（默认 20）
- query↔ref：每 query 取 `TOPK_REF` 近邻 ref（默认 30）
- ref 可按 `REF_STRIDE` 降采样（默认 1）

Hydra 配置按序列生成：`hydra_configs/airzoo_youtube/dfsfm_geo_anchor_{seq}.yaml`

---

## [B] 匹配（LoFTR coarse_only）

| 项 | 现状 |
|----|------|
| Matcher | LoFTR official outdoor（`weight/outdoor_ds.ckpt`） |
| 模式 | **`coarse_only`**：关掉 LoFTR fine head |
| 分辨率 | resize ≈ 1200 |
| 置信度 | `COARSE_MATCH_THR` ≈ 0.7 |
| 几何验证门槛 | `GEOMETRY_VERIFY_THR` ≈ 3.0 |
| 输出 | pairwise 2D–2D → `keypoints.h5` / `matches.h5` |

子像素精修**不**在这一步做，留给 [D1] MultiviewMatcher。

相关代码：`src/coarse_match/`，LoFTR 配置 `third_party/LoFTR/configs/loftr/outdoor/loftr_ds_coarse_only.py`。

---

## [C] Coarse geo-anchor SfM

核心：`src/sfm_runner/geo_anchor.py`、`src/sfm_runner/coarse_sfm_runner.py`

### C1. prior-init（AirZoo 默认 `USE_PRIOR_INIT=1`）

- 全部 ref + query 以 known prior 位姿注册进 COLMAP 模型
- Ref：每图 PINHOLE，K 固定；Query：共享 OPENCV（畸变初值 0）
- Ref 关键点用 depth `.npy` 反投影得到初始 3D
- 坐标系：WGS84+Euler → ECEF → 减第一帧 ref origin → COLMAP local
- 可选 `clamp_query_roll_zero`（云台近似 roll=0）

粗阶段强制：`no_refine_intrinsics=True`（冻 K）。

### C2. 建 track

| 模式 | 行为 |
|------|------|
| **默认** `SKIP_POINT_TRIANGULATION=0` | COLMAP `point_triangulator`，poses/K 全冻结，依 matches 三角+合并 track |
| 可选 `SKIP_POINT_TRIANGULATION=1` | 不三角，只按 match 把 query 观测链到已有 ref 深度点（`link_max_reproj_px`≈3）；弱场景可减少 track–像素漂移 |

### C3. geo surgery（顺序固定）

1. `write_metadata` → `fixed_images.txt`（仅 refs）、`geo_origin.txt`
2. `filter_reference_only_tracks`：丢掉**没有 ref 观测**的 track
3. `restore_reference_cameras`：把 ref 位姿/K 写回真值
4. `inject_depth_anchors`：用 ref depth 覆盖 track XYZ；多 ref 不一致（`max_multi_ref_anchor_dist`≈5m）则丢；写入 `fixed_points3D.txt`
5. `apply_query_priors`：query 位姿再次拉回 prior
6. `ensure_all_images_in_ba`：保证所有 query 都在模型里
7. `analyze_ba_constraints` → `ba_constraints_coarse.json`

**结果**：度量系由 frozen refs + frozen depth-anchored 3D 钉死；query 从 prior 出发等精 BA。

---

## [D] Post-optimization（论文主贡献路径）

核心：`src/post_optimization/post_optimization.py`  
开关：`NEUSFM_enable_post_optimization=True`  
外环：`refine_iter_n_times=2`

### D1. MultiviewMatcher

| 项 | 值 |
|----|-----|
| 权重 | `weight/multiview_matcher.ckpt` |
| 作用 | 按 track 做 transformer 多视点 2D 精修 |
| 冻结 | **ref 图像上的 2D 点不移动**；只精修 query（及非 frozen）观测 |
| chunk | `NEUSFM_refinement_chunk_size=2000` |

### D2. `incremental_model_refiner`（自定义 COLMAP fork）

CLI：`colmap/.../RunIncrementalModelRefiner`

- `--image_list_path fixed_images.txt` → refs：`SetConstantPose` + `SetConstantCamera`
- `--fixed_points3D_path fixed_points3D.txt` → 3D 常量；**有 fixed 3D 时跳过** track completion / merge / filter（保护锚点）
- 优化：query 外参；若 `NO_REFINE_INTRINSICS=0`，还可优化共享 fx/fy/k1..k4（及可选 principal point）

### D3. 再注册

偶迭代（`i % 2 == 0`）跑 `image_registrator`，门槛如 `abs_pose_min_num_inliers≈30`、`filter_max_reproj_error≈2.5`。

每次 refine 后可选再 `clamp_query_roll_zero`。

---

## [E] 写出与写回

| 文件 | 内容 |
|------|------|
| `colmap_refined/query_poses_wgs84_euler.txt` | 优化后 query 位姿 |
| `query_intrinsics.txt` | 共享 OPENCV 内参 |
| `ba_constraints_refined.json` | 2D–3D 链接健康度 |

AirZoo 随后：`pipeline_sfm_quality_report.py` 质量闸门 → `Train/{seq}/query.txt`（可平滑、强制 roll=0）。

---

## 固定 vs 优化

| 量 | 粗阶段 | 精 BA |
|----|--------|-------|
| Ref 位姿 | 固定 | **固定** |
| Ref 内参 (PINHOLE) | 固定 | **固定** |
| Depth-anchor 3D | 注入并钉死 | **固定** |
| Query 位姿 | prior 种子 | **优化** |
| Query 内参 (共享 OPENCV) | 冻结 | 默认可优化 |
| Ref 2D kpt | LoFTR | **不移动** |
| Query 2D kpt | LoFTR / triang | MultiviewMatcher **精修** |
| Query-only 结构 | 删除 | — |

---

## 关键标志（AirZoo 默认）

| 标志 | 默认 | 作用 |
|------|------|------|
| `NEUSFM_coarse_matcher` | `loftr_official` | 粗匹配器 |
| `NEUSFM_coarse_match_type` | `coarse_only` | 不用 LoFTR fine |
| `NEUSFM_enable_post_optimization` | `True` | 开 Multiview + BA |
| `refine_iter_n_times` | `2` | 精修外环次数 |
| `geo_anchor.enable` | `True` | 整条 geo 路径 |
| `use_prior_init` | `True` | prior 全量种子 |
| `skip_point_triangulation` | `False` | 默认走 triangulator |
| `reference_only_tracks` | `true` | 丢纯 query track |
| `max_multi_ref_anchor_dist` | `5.0` | 多 ref 深度一致性 |
| `NO_REFINE_INTRINSICS` | `0`（精阶段可开） | 是否优化 query K |
| `CLAMP_QUERY_ROLL_ZERO` | `True` | roll 钉 0 |

`RERUN_MODE`：`full | matching | coarse | refine_only | resume`

---

## 设计假设与风险（评审优先看）

1. **深度质量 ≈ 上限**：3D 几乎全来自 ref `.npy`；坏深度 → 坏锚 → BA 系统偏。  
2. **有 fixed 3D 时 fork 关掉结构编辑**：精阶段本质是「query 挂静态锚点上的 PnP/BA」，不是经典 COLMAP 增删点。  
3. **triang vs match-link**：默认 triangulator 可能挪动 track–像素关联；弱场景用 `SKIP_POINT_TRIANGULATION=1`。  
4. **粗细内参不对称**：粗永远冻 K，精才可开畸变；中途改 `NO_REFINE_INTRINSICS` 常需 `RERUN_MODE=coarse`。  
5. **配对密度**（`TOPK_REF` / `QUERY_NEIGHBOR_PAIRS`）决定 2D–3D 约束数；零链接 query 会被质量闸门否掉。  
6. **依赖自定义 COLMAP**（`incremental_model_refiner` + `fixed_points3D_path`），不能直接换上游 vanilla。

---

## 评审问题（可替换方案）

1. **MultiviewMatcher** 在「3D 已钉死」的 geo-anchor 设定下收益多大？用 RoMa / MASt3R / GIM 等强匹配 + BA-only 能否替代？（相关实验仓：`RoMa-SfM`）  
2. 默认 **triangulator** vs 纯 **match-link**：哪种更适合固定深度锚？  
3. 共享 OPENCV 内参 + 冻 ref-K：是否改成每帧独立 / 仅 fx，或更强畸变先验？  
4. 能否去掉自定义 COLMAP fork，改用 pycolmap / GLOMAP，并对 fixed points 显式建代价？  
5. 深度锚是否应带不确定度（或只用 multi-ref 一致子集），而不是全部 `AddConstantPoint`？

---

## 关键代码路径速查

| 模块 | 路径 |
|------|------|
| AirZoo 驱动 | `AirZoo-Youtube-Process/4_run_detectorfree_sfm.sh` |
| Hydra 入口 | `eval_dataset.py` |
| 总管线 | `src/detectorfree_sfm.py` |
| Geo-anchor | `src/sfm_runner/geo_anchor.py` |
| Coarse SfM | `src/sfm_runner/coarse_sfm_runner.py` |
| Post-opt | `src/post_optimization/post_optimization.py` |
| BA wrapper | `src/sfm_runner/sfm_model_geometry_refiner.py` |
| COLMAP fork | `colmap/src/exe/sfm.cc`（`RunIncrementalModelRefiner`） |
