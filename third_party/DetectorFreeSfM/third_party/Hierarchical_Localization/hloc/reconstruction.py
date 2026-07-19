from typing import Optional, List, Dict, Any
import multiprocessing
from pathlib import Path
import pycolmap
import subprocess
import os
import os.path as osp

from src.sfm_runner.utils.make_database import load_intrin_to_database
from . import logger
from .utils.database import COLMAPDatabase
from .triangulation import (
    import_features, import_matches, estimation_and_geometric_verification,
    OutputCapture, NOT_EXPO_COLMAP_CFGS)


def get_colmap_path():
    if "COLMAP_PATH" in os.environ:
        return os.environ["COLMAP_PATH"]
    local_colmap = Path(__file__).resolve().parents[3] / "colmap" / "build" / "src" / "exe" / "colmap"
    return str(local_colmap) if local_colmap.exists() else "colmap"


COLMAP_PATH = get_colmap_path()

def create_empty_db(database_path: Path):
    if database_path.exists():
        logger.warning('The database already exists, deleting it.')
        database_path.unlink()
    logger.info('Creating an empty database...')
    db = COLMAPDatabase.connect(database_path)
    db.create_tables()
    db.commit()
    db.close()


def import_images(image_dir: Path,
                  database_path: Path,
                  camera_mode: pycolmap.CameraMode,
                  image_list: Optional[List[str]] = None,
                  options: Optional[Dict[str, Any]] = None):
    logger.info(f'Importing images into the database, camera mode is {camera_mode}...')
    if options is None:
        options = {}
    images = list(image_dir.iterdir())
    if len(images) == 0:
        raise IOError(f'No images found in {image_dir}.')
    with pycolmap.ostream():
        pycolmap.import_images(database_path, image_dir, camera_mode,
                               image_list=image_list or [],
                               options=options)


def get_image_ids(database_path: Path) -> Dict[str, int]:
    db = COLMAPDatabase.connect(database_path)
    images = {}
    for name, image_id in db.execute("SELECT name, image_id FROM images;"):
        images[name] = image_id
    db.close()
    return images

def run_reconstruction(
    sfm_dir,
    database_path,
    image_dir,
    colmap_configs=None,
    verbose=False,
    input_path=None,
    fix_existing_images=False,
):
    models_path = sfm_dir / 'models'

    models_path.mkdir(exist_ok=True, parents=True)
    if colmap_configs['colmap_mapper_cfgs'] is None and input_path is None:
        logger.info(f"Use PyCOLMAP for reconstruction...")
        from src.sfm_runner.utils.colmap_ba_flags import pycolmap_intrinsic_ba_options

        mapper_options = pycolmap.IncrementalMapperOptions(
            ba_global_use_pba=colmap_configs["use_pba"],
            num_threads=min(
                multiprocessing.cpu_count(),
                colmap_configs["n_threads"] if "n_threads" in colmap_configs else 16,
            ),
            **pycolmap_intrinsic_ba_options(colmap_configs),
        )
        logger.info('Running 3D reconstruction...')
        with OutputCapture(verbose):
            with pycolmap.ostream():
                logger.info(f"use: {min(multiprocessing.cpu_count(), colmap_configs['n_threads'] if 'n_threads' in colmap_configs else 16)} cpus")
                logger.info(mapper_options.summary())
                reconstructions = pycolmap.incremental_mapping(
                    database_path, image_dir, models_path,
                    mapper_options,)
    else:
        logger.info(f"Use command line COLMAP for reconstruction...")
        cmd = [COLMAP_PATH, "mapper"]
        cmd += ["--image_path", str(image_dir)]
        cmd += ["--database_path", str(database_path)]
        cmd += ["--output_path", str(models_path)]
        if input_path is not None:
            cmd += ["--input_path", str(input_path)]
        if fix_existing_images:
            cmd += ["--Mapper.fix_existing_images", "1"]
        if colmap_configs is not None and "min_model_size" in colmap_configs:
            cmd += ["--Mapper.min_model_size", str(colmap_configs["min_model_size"])]
        cmd += ["--Mapper.num_threads", str(min(multiprocessing.cpu_count(), colmap_configs['n_threads'] if 'n_threads' in colmap_configs else 16))]

        if colmap_configs['use_pba']:
            cmd += ["--Mapper.ba_global_use_pba", '1']

        if colmap_configs['colmap_mapper_cfgs'] is not None:
            for config_name, value in colmap_configs["colmap_mapper_cfgs"].items():
                if config_name in NOT_EXPO_COLMAP_CFGS:
                    cmd += [NOT_EXPO_COLMAP_CFGS[config_name], str(value)]
        
        from src.sfm_runner.utils.colmap_ba_flags import append_mapper_ba_intrinsic_cli

        append_mapper_ba_intrinsic_cli(cmd, colmap_configs)

        if verbose:
            logger.info(' '.join(cmd))
            colmap_res = subprocess.run(cmd)
        else:
            colmap_res = subprocess.run(cmd, capture_output=True)
            with open(osp.join(models_path, "output.txt"), "w") as f:
                f.write(colmap_res.stdout.decode())

        reconstructions = {}
        if (models_path / "images.bin").exists():
            reconstructions[0] = pycolmap.Reconstruction(models_path)
        for id, model_path in enumerate(sorted(models_path.glob('*'))):
            if model_path.is_dir():
                reconstructions[id] = pycolmap.Reconstruction(model_path)

    if len(reconstructions) == 0:
        logger.error('Could not reconstruct any model!')
        os.system(f"mv {models_path}/* {sfm_dir}")
        os.system(f"rm -rf {models_path}")
        return None
    logger.info(f'Reconstructed {len(reconstructions)} model(s).') if verbose else None

    largest_index = None
    largest_num_images = 0
    for index, rec in reconstructions.items():
        num_images = rec.num_reg_images()
        if num_images > largest_num_images:
            largest_index = index
            largest_num_images = num_images
    assert largest_index is not None
    logger.info(f'Largest model is #{largest_index} '
                f'with {largest_num_images} images.') if verbose else None

    os.system(f"mv {models_path}/* {sfm_dir}")
    os.system(f"rm -rf {models_path}")
    return reconstructions[largest_index]


def main(sfm_dir, image_dir, pairs, features, matches, prior_intrin,
         camera_mode=pycolmap.CameraMode.AUTO, verbose=False,
         skip_geometric_verification=False, min_match_score=None,
         image_list: Optional[List[str]] = None, colmap_configs = None,
         reference_model_path=None, reference_model_builder=None,
         fix_existing_images=False):

    assert features.exists(), features
    assert pairs.exists(), pairs
    assert matches.exists(), matches

    sfm_dir.mkdir(parents=True, exist_ok=True)
    database = sfm_dir / 'database.db'

    create_empty_db(database)
    if colmap_configs['use_pba'] or colmap_configs["ImageReader_camera_mode"] == 'per_image':
        camera_mode = pycolmap.CameraMode.PER_IMAGE
    elif colmap_configs["ImageReader_camera_mode"] == 'single_camera':
        camera_mode = pycolmap.CameraMode.SINGLE
    
    camera_model = "SIMPLE_RADIAL" if 'ImageReader_camera_model' not in colmap_configs else colmap_configs['ImageReader_camera_model']
    if colmap_configs['use_pba']:
        camera_model = "SIMPLE_RADIAL"

    img_import_opts = pycolmap.ImageReaderOptions(camera_model=camera_model)
    import_images(image_dir, database, camera_mode, image_list, img_import_opts)
    
    if prior_intrin is not None:
        logger.info(f"Load prior intrin into db...")
        if colmap_configs['use_pba']:
            logger.warning('Currently PBA not support fix (known) intrin and optimize poses and point clouds. Moreover, the loaded PINHOLE camera model is not supported.\n PBA is disabled automatically.')
            colmap_configs['use_pba'] = False
        load_intrin_to_database(database, prior_intrin, colmap_configs)

    image_ids = get_image_ids(database)
    import_features(image_ids, database, features, verbose=verbose)
    if reference_model_builder is not None:
        if reference_model_path is None:
            raise ValueError("reference_model_path is required with reference_model_builder")
        reference_model_builder(image_ids, reference_model_path)
    import_matches(image_ids, database, pairs, matches,
                   min_match_score, skip_geometric_verification, verbose=verbose)
    if not skip_geometric_verification:
        max_error = 4.0 if 'geometry_verify_thr' not in colmap_configs else colmap_configs['geometry_verify_thr']
        estimation_and_geometric_verification(database, pairs, verbose, max_error=max_error)

    reconstruction = run_reconstruction(
        sfm_dir,
        database,
        image_dir,
        colmap_configs=colmap_configs,
        verbose=verbose,
        input_path=reference_model_path,
        fix_existing_images=fix_existing_images,
    )
    if reconstruction is not None and verbose:
        logger.info(f'Reconstruction statistics:\n{reconstruction.summary()}'
                    + f'\n\tnum_input_images = {len(image_ids)}')
    return reconstruction