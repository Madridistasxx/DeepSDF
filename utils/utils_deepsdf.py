# import meshplot as mp
import numpy as np
import skimage
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# mp.offline()

def clamp(x, delta=torch.tensor([[0.1]]).to(device)):
    """Clamp function introduced in the paper DeepSDF.
    This returns a value in range [-delta, delta]. If x is within this range, it returns x, else one of the extremes.

    Args:
        x: prediction, torch tensor (batch_size, 1)
        delta: small value to control the distance from the surface over which we want to mantain metric SDF
    """
    maximum = torch.amax(torch.vstack((x, -delta)))
    minimum = torch.amin(torch.vstack((delta[0], maximum)))
    return minimum


def SDFLoss_multishape(sdf, prediction, x_latent, sigma, clamp_value=None):
    """Loss function introduced in the paper DeepSDF for multiple shapes."""
    if clamp_value is not None:
        udf = torch.clamp(udf, max=clamp_value)
        prediction = torch.clamp(prediction, max=clamp_value)

    l1 = torch.mean(torch.abs(prediction - sdf))
    l2 = sigma**2 * torch.mean(torch.linalg.norm(x_latent, dim=1, ord=2))
    loss = l1 + l2
    #print(f'Loss prediction: {l1:.3f}, Loss regulariser: {l2:.3f}')
    return loss, l1, l2

def UDFLoss_multishape(udf, prediction, x_latent, sigma, clamp_value=None):
    if clamp_value is not None:
        udf = torch.clamp(udf, max=clamp_value)
        prediction = torch.clamp(prediction, max=clamp_value)

    l1 = torch.mean(torch.abs(prediction - udf))
    l2 = sigma**2 * torch.mean(torch.linalg.norm(x_latent, dim=1, ord=2))
    loss = l1 + l2
    return loss, l1, l2


def generate_latent_codes(latent_size, samples_dict):
    """Generate a random latent codes for each shape form a Gaussian distribution
    Returns:
        - latent_codes: np.array, shape (num_shapes, latent_size)
        - dict_latent_codes: key: obj_index, value: corresponding idx in the latent_codes array. 
                                  e.g.  latent_codes = ([ [1, 2, 3], [7, 8, 9] ])
                                        dict_latent_codes[345] = 0, the obj that has index 345 refers to 
                                        the 0-th latent code.
    """
    latent_codes = torch.tensor([], dtype=torch.float32).reshape(0, latent_size).to(device)
    #dict_latent_codes = dict()
    for i, obj_idx in enumerate(list(samples_dict.keys())):
        #dict_latent_codes[obj_idx] = i
        latent_code = torch.normal(0, 0.01, size = (1, latent_size), dtype=torch.float32).to(device)
        latent_codes = torch.vstack((latent_codes, latent_code))
    latent_codes.requires_grad_(True)
    return latent_codes #, dict_latent_codes


def get_volume_coords(resolution=128, bounds_min=(-1, -1, -1), bounds_max=(1, 1, 1)):
    bounds_min = torch.tensor(bounds_min, dtype=torch.float32, device=device)
    bounds_max = torch.tensor(bounds_max, dtype=torch.float32, device=device)

    xs = torch.linspace(bounds_min[0], bounds_max[0], resolution, device=device)
    ys = torch.linspace(bounds_min[1], bounds_max[1], resolution, device=device)
    zs = torch.linspace(bounds_min[2], bounds_max[2], resolution, device=device)

    grid = torch.meshgrid(xs, ys, zs, indexing="ij")

    coords = torch.vstack(
        (grid[0].reshape(-1), grid[1].reshape(-1), grid[2].reshape(-1))
    ).T

    spacing = ((bounds_max - bounds_min) / (resolution - 1)).detach().cpu().numpy()

    return coords, resolution, bounds_min.detach().cpu().numpy(), spacing


# def save_meshplot(vertices, faces, path):
#     mp.plot(vertices, faces, c=vertices[:, 2], filename=path)


def predict_field(latent, coords_batches, model):

    field = torch.tensor([], dtype=torch.float32).view(0, 1).to(device)

    model.eval()
    with torch.no_grad():
        for coords in coords_batches:
            latent_tile = torch.tile(latent, (coords.shape[0], 1))
            coords_latent = torch.hstack((latent_tile, coords))
            sdf_batch = model(coords_latent)
            field = torch.vstack((field, sdf_batch))        

    return field


def extract_mesh(grad_size_axis, field, level=0.01, bounds_min=None, spacing=None):
    grid_field = field.view(
        grad_size_axis,
        grad_size_axis,
        grad_size_axis,
    ).detach().cpu().numpy()

    field_min = float(grid_field.min())
    field_max = float(grid_field.max())

    print(f"field min: {field_min:.6f}")
    print(f"field max: {field_max:.6f}")
    print(f"extract level: {level:.6f}")

    if not (field_min < level < field_max):
        raise ValueError(
            f"level={level} is not inside field range ({field_min}, {field_max})"
        )

    vertices, faces, normals, values = skimage.measure.marching_cubes(
        grid_field,
        level=level,
        spacing=spacing,
    )

    vertices = vertices + bounds_min[None, :]

    return vertices, faces