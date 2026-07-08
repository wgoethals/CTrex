import torch
from ctrex.sample_description.PoreMaskFunctions import PoreMaskFunctions
from scipy.spatial import KDTree


def enable_grad(track_params, shape_params):
    track_params.requires_grad_(True)
    [shape_params[i].requires_grad_(True) for i in range(len(shape_params))]


def random_initialisation(track_model, shape_model, num_particles,
                          pore_mask, requires_grad = False):
    track_params = track_model.init_tracks(num_particles)
    shape_params = shape_model.init_shapes(num_particles)
    if requires_grad:
        enable_grad(track_params, shape_params)
    return track_params, shape_params

def random_coordinates_mask(num_particles, pore_mask: PoreMaskFunctions, device):
    roi_offset = pore_mask.roi_offset
    centers_xyz = pore_mask.random_nonzero(num_particles)
    # add some random decimal value between 0 and 1 if xyz dimension size is not 1
    decimals = torch.rand((num_particles, 3), device=device)
    decimals *= (1 != torch.tensor(pore_mask.shape[::-1], device=device).unsqueeze(0))
    centers_xyz += decimals
    centers_xyz += roi_offset
    return centers_xyz  # (num_particles, 3 -> xyz)


def random_coordinates_volume(num_particles, vol_shape, device, dims = 3):
    centers_xyz = torch.rand(num_particles,3) * torch.as_tensor(vol_shape[::-1])
    if dims == 2:
        centers_xyz[:,2] = vol_shape[0] / 2
    return centers_xyz.to(device)


def close_coordinates_mask(coords_xyz, sigs, pore_mask):
    num_particles = len(coords_xyz)
    # uniform between (-1 and 1) times sigs
    if sigs is not None:
        coords_xyz = coords_xyz + (torch.rand(num_particles, 3, device=pore_mask.device) * 2 - 1) * sigs.unsqueeze(0)
    if pore_mask is not None:
        coords_xyz = pore_mask.move_coords_to_pore(coords_xyz[...,:3])  # TODO update this to move along displacement
    return coords_xyz  # (num_particles,3)


def close_control_points(track_params, pore_mask, sigs=None):
    # Initialise centers close to the ground truth position
    # sigs of same shape
    num_tracks, num_control_points, ndims = track_params.shape
    if sigs is None:
        sigs = torch.zeros(ndims, dtype=torch.float32, device=track_params.device)
    else:
        sigs = torch.as_tensor(sigs, dtype=torch.float32, device=track_params.device)
        # ensure length of sigs is sufficient
    recon_tracks = torch.ones_like(track_params, requires_grad=False)
    with torch.no_grad():
        recon_tracks[:, 0, :3] = close_coordinates_mask(track_params[:, 0, :3], sigs, pore_mask)
        if num_control_points >= 2:
            # keep total displacement roughly equal
            displacement = track_params[:, -1] - track_params[:, 0]
            recon_tracks[:, -1, :3] = close_coordinates_mask(recon_tracks[:, 0, :3] + displacement, sigs, pore_mask)
            # progress towards end point, using close_coordinates_mask to avoid grains
            for ci in range(1, num_control_points - 1):  # control_index
                segment = (recon_tracks[:, -1, :3] - recon_tracks[:, ci - 1, :3]) / (num_control_points - ci)
                recon_tracks[:, ci] = close_coordinates_mask(recon_tracks[:, 0, :3] + segment,
                                                             sigs / (num_control_points - ci), pore_mask)
    # recon_tracks.to(track_params.device)
        if pore_mask.shape[0] == 1:  # 2D case
            # recon_tracks[:,:,2].requires_grad = False
            recon_tracks[:, :, 2] *= 0
    recon_tracks.requires_grad = track_params.requires_grad #only enable grad if input tracks also have grad - set grad on elsewhere if initialising


    return recon_tracks

def nearby_velocity_init(centers_xyz, existing_params, pore_mask, num_neighbours = 5):
    neighbor_indices = find_nearest_neighbors(centers_xyz, existing_params, k=num_neighbours) #N,k
    neighbor_particles = existing_params[neighbor_indices] #N,k,M,3

    #linear displacement
    displacements = neighbor_particles[:,:,-1,:] - neighbor_particles[:,:,0,:] #N,k,3
    mean_displacement = torch.mean(displacements, dim = 1) #N,3

    centers_xyz2 = centers_xyz + mean_displacement
    centers_xyz2 = pore_mask.move_coords_to_pore(centers_xyz2[..., :3])

    return centers_xyz2

def find_nearest_neighbors(centers_xyz, existing_params, k=1):
    mean_positions = torch.mean(existing_params, dim = 1).to('cpu').numpy() #N,3
    tree = KDTree(mean_positions)
    distances, indices = tree.query(centers_xyz.to('cpu').numpy(), k=min(k, existing_params.shape[0]))  # check distances against a threshold? just use flow direction if too far?
    return indices
