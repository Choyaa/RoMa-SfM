import os
import os.path as osp
import copy
import natsort
import numpy as np
import shutil
from loguru import logger
from shutil import rmtree
from pathlib import Path

import pycolmap

from . import generate_empty
from . import geo_anchor
from third_party.Hierarchical_Localization.hloc import reconstruction, triangulation
from third_party.Hierarchical_Localization.hloc.triangulation import (
    create_db_from_model,
    import_features,
    import_matches,
    geometric_verification,
    estimation_and_geometric_verification,
)
from third_party.Hierarchical_Localization.hloc.utils.database import COLMAPDatabase
from src.utils.colmap.read_write_model import read_model


def _setup_compact_database_from_geo_tracks(model_dir, database_path, scene):
    """Create a DB whose keypoint indices exactly match the compact geo model."""
    model_dir = Path(model_dir)
    database_path = Path(database_path)
    # Rebuild atomically from the compact model rather than appending to a
    # possibly stale/partial DB left by an interrupted run.
    temporary_database_path = database_path.with_name(database_path.name + ".tmp")
    if temporary_database_path.exists():
        temporary_database_path.unlink()
    reconstruction = pycolmap.Reconstruction(model_dir)
    create_db_from_model(reconstruction, temporary_database_path)
    _, images, points3D = read_model(str(model_dir), ext=".bin")

    db = COLMAPDatabase.connect(temporary_database_path)
    for image_id, image in images.items():
        db.add_keypoints(int(image_id), np.asarray(image.xys, dtype=np.float32))

    matches_by_pair = {}
    for point3D in points3D.values():
        refs = []
        queries = []
        for image_id, point2D_idx in zip(point3D.image_ids, point3D.point2D_idxs):
            item = (int(image_id), int(point2D_idx))
            image_name = osp.basename(images[int(image_id)].name)
            (refs if scene.is_reference(image_name) else queries).append(item)
        # The compact correspondence graph only needs the trusted q-ref edges
        # implied by each accepted geo track.  These connect every observation
        # without restoring the raw dense match database.
        for query_id, query_idx in queries:
            for ref_id, ref_idx in refs:
                if query_id < ref_id:
                    pair, match = (query_id, ref_id), (query_idx, ref_idx)
                else:
                    pair, match = (ref_id, query_id), (ref_idx, query_idx)
                matches_by_pair.setdefault(pair, set()).add(match)

    num_matches = 0
    for (image_id0, image_id1), match_set in sorted(matches_by_pair.items()):
        matches = np.asarray(sorted(match_set), dtype=np.uint32).reshape(-1, 2)
        db.add_matches(image_id0, image_id1, matches)
        db.add_two_view_geometry(image_id0, image_id1, matches)
        num_matches += len(matches)
    db.commit()
    db.close()
    os.replace(temporary_database_path, database_path)
    logger.info(
        f"Created compact geo-track database with {len(matches_by_pair)} image pairs "
        f"and {num_matches} trusted q-ref correspondences."
    )
    return database_path


def _setup_colmap_database_without_triangulation(
    sfm_dir,
    reference_model,
    pairs,
    features,
    matches,
    colmap_configs=None,
    verbose=True,
):
    colmap_configs = colmap_configs or {}
    sfm_dir = Path(sfm_dir)
    sfm_dir.mkdir(parents=True, exist_ok=True)
    database = sfm_dir / "database.db"
    reference = pycolmap.Reconstruction(reference_model)
    image_ids = create_db_from_model(reference, database)
    import_features(image_ids, database, features, verbose=verbose)
    skip_geom = bool(colmap_configs.get("skip_geometric_verification", False))
    min_match_score = colmap_configs.get("min_match_score")
    import_matches(
        image_ids,
        database,
        pairs,
        matches,
        min_match_score,
        skip_geom,
        verbose=verbose,
    )
    if not skip_geom:
        max_error = (
            4.0
            if "geometry_verify_thr" not in colmap_configs
            else colmap_configs["geometry_verify_thr"]
        )
        if colmap_configs.get("estimate_two_view_geometries", False):
            estimation_and_geometric_verification(database, pairs, verbose)
        else:
            geometric_verification(
                image_ids,
                reference,
                database,
                features,
                pairs,
                matches,
                verbose=verbose,
                max_error=max_error,
            )
    return database


def coarse_SfM_runner(
    img_list,
    img_pairs,
    work_dir,
    feature_out,
    match_out,
    colmap_coarse_dir,
    colmap_debug=True,
    colmap_configs=None,
    triangulation_mode=False,
    prior_intrin_path=None,
    prior_pose_path=None,
    prior_model_path=None,
    geo_anchor_scene=None,
    verbose=True,
    match_scores_path=None,
):
    base_path = work_dir
    os.makedirs(base_path, exist_ok=True)
    colmap_temp_path = osp.join(base_path, "temp_output")
    colmap_output_path = colmap_coarse_dir
    # create temp directory
    if osp.exists(colmap_temp_path):
        logger.info(" -- temp path exists - cleaning up from crash")
        rmtree(colmap_temp_path)
        if os.path.exists(colmap_output_path):
            rmtree(colmap_output_path)

    # create output directory
    if osp.exists(colmap_output_path):
        if not colmap_debug:
            logger.info("colmap results already exists, don't need to run colmap")
            return
        else:
            rmtree(colmap_output_path)

    os.makedirs(colmap_temp_path)
    os.makedirs(colmap_output_path)

    # Create colmap-friendy structures
    os.makedirs(os.path.join(colmap_temp_path, "images"))
    img_paths = img_list

    # Link images
    temp_images_path = osp.join(colmap_temp_path, 'images')
    for _src in img_paths:
        _dst = osp.join(temp_images_path, osp.basename(_src))
        # os.system(f"ln -s {_src} {_dst}")
        os.system(f"cp {_src} {_dst}") # NOTE: copy image is more robust but slower
    
    # Ouput match pairs:
    pair_path = osp.join(colmap_temp_path, 'pairs.txt')
    with open(pair_path, "w") as f:
        for img_pair in img_pairs:
            img0_path, img1_path = img_pair.split(" ")
            img0_name = osp.basename(img0_path)
            img1_name = osp.basename(img1_path)

            # Load matches
            f.write(img0_name + " " + img1_name + "\n")

    if geo_anchor_scene is not None:
        geo_intrin_path = osp.join(base_path, "geo_intrins")
        geo_anchor_scene.write_intrinsics(img_list, geo_intrin_path)
        reference_sfm_model = osp.join(colmap_temp_path, "geo_reference_model")
        geo_colmap_configs = copy.deepcopy(colmap_configs)
        geo_colmap_configs["ImageReader_camera_mode"] = "per_image"
        geo_colmap_configs["ImageReader_camera_model"] = "PINHOLE"
        geo_colmap_configs["ImageReader_single_camera"] = False
        geo_colmap_configs["no_refine_intrinsics"] = True
        geo_colmap_configs["use_pba"] = False

        use_prior_init = bool(getattr(geo_anchor_scene, "use_prior_init", True))
        skip_point_triangulation = bool(
            getattr(geo_anchor_scene, "skip_point_triangulation", False)
        )

        if use_prior_init:
            Path(reference_sfm_model).mkdir(parents=True, exist_ok=True)
            sorted_img_list = natsort.natsorted(img_list)
            image_ids = {
                osp.basename(image_path): image_idx + 1
                for image_idx, image_path in enumerate(sorted_img_list)
            }
            geo_anchor_scene.build_prior_init_model(
                img_list,
                image_ids,
                reference_sfm_model,
                features_path=feature_out,
            )
            model_out = Path(colmap_output_path) / "0"
            if skip_point_triangulation:
                logger.info(
                    "Geo-anchor fast mode: skip point_triangulator; "
                    "build lazy multi-ref depth tracks via matches."
                )
                build_raw_database = bool(
                    getattr(geo_anchor_scene, "fast_build_database", False)
                ) and not bool(
                    getattr(geo_anchor_scene, "fast_compact_observations", True)
                )
                if build_raw_database:
                    _setup_colmap_database_without_triangulation(
                        Path(colmap_output_path),
                        Path(reference_sfm_model),
                        Path(pair_path),
                        Path(feature_out),
                        Path(match_out),
                        colmap_configs=geo_colmap_configs,
                        verbose=verbose,
                    )
                if model_out.exists():
                    rmtree(model_out)
                shutil.copytree(reference_sfm_model, model_out)
                geo_anchor.link_query_observations_from_matches(
                    str(model_out),
                    geo_anchor_scene,
                    match_out,
                    features_path=feature_out,
                    match_scores_path=match_scores_path,
                )
                if not build_raw_database:
                    _setup_compact_database_from_geo_tracks(
                        model_out,
                        Path(colmap_output_path) / "database.db",
                        geo_anchor_scene,
                    )
            else:
                logger.info(
                    "Geo-anchor prior-init mode: point triangulation with fixed poses "
                    "(skip incremental mapper registration)."
                )
                triangulation.main(
                    Path(colmap_output_path),
                    Path(reference_sfm_model),
                    Path(temp_images_path),
                    Path(pair_path),
                    Path(feature_out),
                    Path(match_out),
                    colmap_configs=geo_colmap_configs,
                    verbose=verbose,
                )
        else:
            def _build_reference_model(image_ids, output_dir):
                geo_anchor_scene.build_reference_model(
                    img_list, image_ids, output_dir, features_path=feature_out
                )

            reconstruction.main(
                Path(colmap_output_path),
                Path(temp_images_path),
                Path(pair_path),
                Path(feature_out),
                Path(match_out),
                Path(geo_intrin_path),
                verbose=verbose,
                colmap_configs=geo_colmap_configs,
                reference_model_path=Path(reference_sfm_model),
                reference_model_builder=_build_reference_model,
                fix_existing_images=True,
            )
    elif not triangulation_mode:
        reconstruction.main(Path(colmap_output_path), Path(temp_images_path), Path(pair_path), Path(feature_out), Path(match_out), Path(prior_intrin_path) if prior_intrin_path is not None else None, verbose=verbose, colmap_configs=colmap_configs)
    else:
        # Prepare reference SfM model
        reference_sfm_model = osp.join(colmap_temp_path, 'sfm_empty')
        generate_empty.generate_model(
            img_list,
            reference_sfm_model,
            prior_colmap_model_path=prior_model_path,
            prior_pose_path=prior_pose_path,
            prior_intrin_path=prior_intrin_path,
            single_camera=colmap_configs["ImageReader_single_camera"],
        )

        triangulation.main(Path(colmap_output_path), Path(reference_sfm_model), Path(temp_images_path), Path(pair_path), Path(feature_out), Path(match_out), colmap_configs=colmap_configs, verbose=verbose)
    # Cleanup must be idempotent: a stale/concurrent run or an external
    # interruption may already have removed the scratch directory after the
    # durable compact model and database were written.
    if osp.exists(colmap_temp_path):
        rmtree(colmap_temp_path)
