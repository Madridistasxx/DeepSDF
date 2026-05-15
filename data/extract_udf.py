import sys
from pathlib import Path

sys.path.append("/home/RUS_CIP/st189459/MT_3967")

import hydra
import numpy as np
import point_cloud_utils as pcu
import trimesh
from omegaconf import DictConfig
from src.data.tools import ToolsData

import data.ShapeNetCoreV2 as ShapeNetCoreV2
import results
from utils import utils_mesh

"""
For each object, sample points and store their distance to the nearest triangle.
Sampling follows the approach used in the DeepSDF paper.
"""


def combine_sample_latent(samples, latent_class):
    """Combine each sample (x, y, z) with the latent code generated for this object.
    Args:
        samples: collected points, np.array of shape (N, 3)
        latent: randomly generated latent code, np.array of shape (1, args.latent_size)
    Returns:
        combined hstacked latent code and samples, np.array of shape (N, args.latent_size + 3)
    """
    latent_class_full = np.tile(
        latent_class, (samples.shape[0], 1)
    )  # repeat the latent code N times for stacking
    return np.hstack((latent_class_full, samples))


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    results_root = Path(results.__file__).resolve().parent
    results_root.mkdir(parents=True, exist_ok=True)

    if cfg.dataset.name == "ShapeNetCore":
        # Full paths to all .obj
        shapenet_root = Path(ShapeNetCoreV2.__file__).resolve().parent
        obj_paths = sorted(shapenet_root.glob("*/*/models/*.obj"))

        # File to store the samples and SDFs
        samples_dict = dict()

        # Store conversion between object index (int) and its folder name (str)
        idx_str2int_dict = dict()
        idx_int2str_dict = dict()

        for obj_idx, obj_path in enumerate(obj_paths):

            # Object unique index. Str to int by byte encoding
            obj_idx_str = Path(
                *obj_path.parts[-4:-2]
            ).as_posix()  # e.g. '02958343/1a2b3c4d5e6f7g8h9i0j'
            idx_str2int_dict[obj_idx_str] = obj_idx
            idx_int2str_dict[obj_idx] = obj_idx_str

            # Dictionary to store the samples and SDFs
            samples_dict[obj_idx] = dict()

            try:
                verts, faces = pcu.load_mesh_vf(obj_path)

                # Convert to watertight mesh
                mesh = utils_mesh._as_mesh(trimesh.load(obj_path))

                if not mesh.is_watertight:
                    verts, faces = pcu.make_mesh_watertight(
                        mesh.vertices, mesh.faces, 50000
                    )
                    mesh = trimesh.Trimesh(vertices=verts, faces=faces)

            except Exception as e:
                print(e)
                continue

            # In Shapenet, the front is the -Z axis with +Y still being the up axis. Rotate objects to align with the canonical axis.
            mesh = utils_mesh.shapenet_rotate(mesh)
            verts = np.array(mesh.vertices)

            # Generate random points in the predefined volume that surrounds all the shapes.
            # NOTE: ShapeNet shapes are normalized within [-1, 1]^3
            p_vol = np.random.rand(cfg.extract_sdf.num_samples_in_volume, 3) * 2 - 1

            # Sample within the object's bounding box. This ensures a higher ratio between points inside and outside the surface.
            v_min, v_max = verts.min(0), verts.max(0)
            p_bbox = np.random.uniform(
                low=[v_min[0], v_min[1], v_min[2]],
                high=[v_max[0], v_max[1], v_max[2]],
                size=(cfg.extract_sdf.num_samples_in_bbox, 3),
            )

            # Sample points on the surface as face ids and barycentric coordinates
            fid_surf, bc_surf = pcu.sample_mesh_random(
                verts, faces, cfg.extract_sdf.num_samples_on_surface
            )

            # Compute 3D coordinates and normals of surface samples
            p_surf = pcu.interpolate_barycentric_coords(faces, fid_surf, bc_surf, verts)

            p_total = np.vstack((p_vol, p_bbox, p_surf))

            # Comput the SDF of the random points
            sdf, _, _ = pcu.signed_distance_to_mesh(p_total, verts, faces)

            samples_dict[obj_idx]["sdf"] = sdf
            # The samples are p_total, while the latent class is [obj_idx]
            samples_dict[obj_idx]["samples_latent_class"] = combine_sample_latent(
                p_total, np.array([obj_idx], dtype=np.int32)
            )

        np.save(results_root / f"idx_str2int_dict.npy", idx_str2int_dict)
        np.save(results_root / f"idx_int2str_dict.npy", idx_int2str_dict)

    elif cfg.dataset.name == "tools":
        # Load data
        datamodule = ToolsData(
            root=cfg.dataset.data_root, ddacs_only=cfg.dataset.ddacs_only
        )
        datamodule.setup()

        # File to store the samples and UDFs
        samples_dict = dict()

        # Store conversion between object index (int) and its sample_index (str)
        idx_index2int_dict = dict()
        idx_int2index_dict = dict()

        for obj_idx, sample in enumerate(datamodule.full_dataset):
            tool = cfg.dataset.tool
            sample_index = sample["sample_index"]
            idx_index2int_dict[sample_index] = obj_idx
            idx_int2index_dict[obj_idx] = sample_index

            # Dictionary to store the samples and UDFs
            samples_dict[obj_idx] = dict()
            verts = np.asarray(sample[tool].x)
            faces = np.asarray(sample[tool].face.T)

            # Normalize vertices
            v_min = verts.min(axis=0)
            v_max = verts.max(axis=0)
            center = (v_min + v_max) / 2.0
            scale = np.abs(verts - center).max()
            margin = 0.8
            verts = (verts - center) / scale * margin

            # Convert to Trimesh
            mesh = trimesh.Trimesh(vertices=verts, faces=faces)
            verts = mesh.vertices
            faces = mesh.faces         

            # Sample points on the surface as face ids and barycentric coordinates
            fid_surf, bc_surf = pcu.sample_mesh_random(
                verts, faces, cfg.extract_udf.num_samples_on_surface
            )

            # Compute 3D coordinates and normals of surface samples
            p_surf = pcu.interpolate_barycentric_coords(faces, fid_surf, bc_surf, verts)

            # Near-surface sample, add noise to surface
            sigma = cfg.extract_udf.near_surface_sigma
            p_near = p_surf + np.random.normal(scale=sigma, size=p_surf.shape)

            # Sample within the object's bounding box. This ensures a higher ratio between points inside and outside the surface.
            v_min, v_max = verts.min(0), verts.max(0)
            p_bbox = np.random.uniform(
                low=v_min, high=v_max, size=(cfg.extract_udf.num_samples_in_bbox, 3)
            )

            # Generate random points in the predefined volume that surrounds all the shapes.
            p_vol = np.random.uniform(
                low=cfg.extract_udf.volume_bounds_min,
                high=cfg.extract_udf.volume_bounds_max,
                size=(cfg.extract_udf.num_samples_in_volume, 3),
            )

            # Combine
            p_total = np.vstack((p_surf, p_near, p_bbox, p_vol))

            # Comput the UDF of the random points
            udf, _, _ = pcu.closest_points_on_mesh(p_total, verts, faces)

            samples_dict[obj_idx]["udf"] = udf
            samples_dict[obj_idx]["samples_latent_class"] = combine_sample_latent(
                p_total, np.array([obj_idx], dtype=np.int32)
            )
            samples_dict[obj_idx]["center"] = center.astype(np.float32)
            samples_dict[obj_idx]["scale"] = np.array([scale / margin], dtype=np.float32)

        np.save(results_root / f"idx_index2int_dict.npy", idx_index2int_dict)
        np.save(results_root / f"idx_int2index_dict.npy", idx_int2index_dict)

    np.save(results_root / f"samples_dict_{cfg.dataset.name}.npy", samples_dict)

if __name__ == "__main__":
    main()
