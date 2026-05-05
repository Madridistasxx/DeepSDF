import numpy as np
import pybullet as pb
import torch
import trimesh

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def _as_mesh(scene_or_mesh):
    # Utils function to get a mesh from a trimesh.Trimesh() or trimesh.scene.Scene()
    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate([
            trimesh.Trimesh(vertices=m.vertices, faces=m.faces)
            for m in scene_or_mesh.geometry.values()])
    else:
        mesh = scene_or_mesh
    return mesh


def mesh_to_pointcloud(mesh, n_samples):
    """
    This method samples n points on a mesh. The number of samples for each face is weighted by its size. 

    Params:
        mesh = trimesh.Trimesh()
        n_samples: number of total samples
    
    Returns:
        pointcloud
    """
    pointcloud, _ = trimesh.sample.sample_surface(mesh, n_samples)
    pointcloud = np.array(pointcloud).astype(np.float32)
    return pointcloud


def rotate_pointcloud(pointcloud_A, rpy_BA=[np.pi / 2, 0, 0]):
    """
    The default rotation reflects the rotation used for the object during data collection.
    This calculates P_b, where P_b = R_b/a * P_a.
    R_b/a is rotation matrix of a wrt b frame.
    """
    # Rotate object
    rot_Q = pb.getQuaternionFromEuler(rpy_BA)
    rot_M = np.array(pb.getMatrixFromQuaternion(rot_Q)).reshape(3, 3)
    pointcloud_B = np.einsum('ij,kj->ki', rot_M, pointcloud_A)

    return pointcloud_B


def rotate_pointcloud_inverse(pointcloud_A, rpy_AB):
    """
    This calculates P_b, where P_b = (R_a/b)^-1 * P_a.
    R_b/a is rotation matrix of a wrt b frame."""
    rot_Q = pb.getQuaternionFromEuler(rpy_AB)
    rot_M = np.array(pb.getMatrixFromQuaternion(rot_Q)).reshape(3, 3)
    rot_M_inv = np.linalg.inv(rot_M)
    pointcloud_B = rot_M_inv @ pointcloud_A.transpose(1,0)
    pointcloud_B = pointcloud_B.transpose(1,0)

    return pointcloud_B
    

def translate_rotate_mesh(pos_wrld_list, rot_M_wrld_list, pointclouds_list, obj_initial_pos):
    """
    Given a pointcloud (workframe), the position of the TCP (worldframe), the rotation matrix (worldframe), it returns the pointcloud in worldframe. It assumes a known position of the object.

    Params:
        pos_wrld_list: (m, 3)
        rot_M_wrld_list: (m, 3, 3)
        pointclouds_list: pointcloud in workframe (m, number_points, 3) or (number_points, 3)
        obj_initial_pos: (3,)

    Returns:
        pointcloud_wrld: (m, number_points, 3)
    """
    a = rot_M_wrld_list @ pointclouds_list.transpose(0,2,1)
    b = a.transpose(0,2,1)
    c = pos_wrld_list[:, np.newaxis, :] + b
    pointcloud_wrld = c - obj_initial_pos
    return pointcloud_wrld


def chamfer_distance(verts, faces, gt_points, num=1000, repeat=1):
    """
    verts:     (B, V, 3)
    faces:     (F, 3)
    gt_points: (B, N, 3)

    Returns:
        cd: (B,)
    """
    cds = []

    for _ in range(repeat):
        pred_points = batch_sample(verts, faces, num=num)

        # dist: (B, num, N)
        dist = torch.cdist(pred_points, gt_points, p=2) ** 2

        pred_to_gt = dist.min(dim=2)[0].mean(dim=1)
        gt_to_pred = dist.min(dim=1)[0].mean(dim=1)

        cd = pred_to_gt + gt_to_pred
        cds.append(cd)

    return torch.stack(cds, dim=0).mean(dim=0)


def batch_sample(verts, faces, num=10000):
    """
    Sample points from a batch of meshes without pytorch3d.

    verts: (B, V, 3)
    faces: (F, 3)

    Returns:
        samples: (B, num, 3)
    """
    bs = verts.shape[0]

    # face vertices: (B, F, 3, 3)
    face_verts = verts[:, faces, :]
    v0 = face_verts[:, :, 0, :]
    v1 = face_verts[:, :, 1, :]
    v2 = face_verts[:, :, 2, :]

    # face areas: (B, F)
    cross = torch.cross(v1 - v0, v2 - v0, dim=-1)
    areas = 0.5 * torch.linalg.norm(cross, dim=-1)

    # avoid NaN if mesh has zero total area
    area_sum = areas.sum(dim=1, keepdim=True)
    probs = torch.where(
        area_sum > 0,
        areas / area_sum.clamp_min(1e-12),
        torch.ones_like(areas) / areas.shape[1]
    )

    # sampled face indices: (B, num)
    sample_face_idxs = torch.multinomial(probs, num_samples=num, replacement=True)

    # gather sampled triangle vertices: (B, num, 3)
    batch_idx = torch.arange(bs, device=verts.device)[:, None]
    A = v0[batch_idx, sample_face_idxs]
    B = v1[batch_idx, sample_face_idxs]
    C = v2[batch_idx, sample_face_idxs]

    # random barycentric coordinates
    u = torch.rand(bs, num, device=verts.device, dtype=verts.dtype)
    v = torch.rand(bs, num, device=verts.device, dtype=verts.dtype)

    sqrt_u = torch.sqrt(u)
    w0 = 1.0 - sqrt_u
    w1 = sqrt_u * (1.0 - v)
    w2 = sqrt_u * v

    samples = (
        w0[..., None] * A +
        w1[..., None] * B +
        w2[..., None] * C
    )

    return samples


def load_mesh_touch(obj):
    """
    Load mesh with trimesh instead of pytorch3d.
    """
    mesh = trimesh.load(obj, process=False)
    mesh = _as_mesh(mesh)

    verts = torch.as_tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = torch.as_tensor(mesh.faces, dtype=torch.long, device=device)

    return verts, faces


def shapenet_rotate(mesh_original):
    '''In Shapenet, the front is the -Z axis with +Y still being the up axis. This function rotates the object to align with the canonical reference frame.
    Args:
        mesh_original: trimesh.Trimesh(), mesh from ShapeNet
    Returns:
        mesh: trimesh.Trimesh(), rotate mesh so that the front is the +X axis and +Y is the up axis.
    '''
    verts_original = np.array(mesh_original.vertices)

    rot_M = pb.getMatrixFromQuaternion(pb.getQuaternionFromEuler([np.pi/2, 0, -np.pi/2]))
    rot_M = np.array(rot_M).reshape(3, 3)
    verts = rotate_pointcloud(verts_original, [np.pi/2, 0, -np.pi/2])

    mesh = trimesh.Trimesh(vertices=verts, faces=mesh_original.faces)

    return mesh