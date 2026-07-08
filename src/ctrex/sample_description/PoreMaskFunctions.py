import torch
import scipy.ndimage as snd
import numpy as np
from typing import Tuple
from copy import deepcopy


class PoreMaskFunctions:
    def __init__(self, pore_mask, voi = None, track = None):
        self.pore_mask = pore_mask
        self._voi = voi  # replaces zero bounds
        self.device = pore_mask.device
        self.track = track
        # calculate distance maps
        # self.distance_map, self.nearest_coords, self.boundary_mask, self.distance_map_pore2grain = self.calc_distance_map()
        self.track_model = None

    @property
    def voi(self):
        if self._voi is None:
            self._voi = (slice(0, self.shape[0]),
                         slice(0, self.shape[1]),
                         slice(0, self.shape[2]))
        return self._voi

    @voi.setter
    def voi(self, voi):
        if not hasattr(voi[0], 'start'):
            zero_bounds = voi
            voi = tuple([slice(zero_bounds[di], self.shape[di] - zero_bounds[di]) for di in range(3)])
        self._voi = voi

    @property
    def shape(self):
        return self.pore_mask.shape

    @property
    def voi_shape(self):
        return (self.voi[0].stop - self.voi[0].start,
                self.voi[1].stop - self.voi[1].start,
                self.voi[2].stop - self.voi[2].start)

    @property
    def voi_offset(self):
        return [self.voi[2].start, self.voi[1].start, self.voi[0].start]

    def get_mask(self):
        return self.pore_mask

    def get_distance(self, coordinate):  # coordinate (x,y,z)
        x,y,z = int(coordinate[0]), int(coordinate[1]), int(coordinate[2])
        try:
            return self.distance_map[z,y,x]
        except:
            return self.max_distance  # TODO could change to infinity?

    def init_pore_mask(self, sample_components):
        # e.g. cylinder can adjust pore mask
        for component in sample_components:
            if not component.shape_model.bounds_particles:
                continue
            locations_zyx = torch.nonzero(self.pore_mask)
            in_bounds = torch.tensor(True, device = self.device)
            if (component.track_model.num_particles is not None) and component.shape_model.bounds_particles:
                # position at initial time
                position_start = component.track_model([0])
                in_bounds = component.shape_model.in_bounds(locations_zyx.flip(-1), position_start)
            self.pore_mask[tuple(torch.unbind(locations_zyx, dim = -1))] = in_bounds
        self.calc_distance_map()  # renew nearest pore locations
        for component in sample_components:
            component.track_model.pore_mask = self

    def check_particles_in_pore(self, track_params):
        # checks if all positions are in the pore
        depth, height, width = self.shape

        x_coords = track_params[:, :, 0].long()
        y_coords = track_params[:, :, 1].long()
        z_coords = track_params[:, :, 2].long()

        # check in bounds
        valid_z = (z_coords >= 0) & (z_coords < depth - 1)
        valid_y = (y_coords >= 0) & (y_coords < height - 1)
        valid_x = (x_coords >= 0) & (x_coords < width - 1)
        valid_coords = valid_z & valid_y & valid_x

        clipped_z = torch.clamp(z_coords, 0, depth - 1)
        clipped_y = torch.clamp(y_coords, 0, height - 1)
        clipped_x = torch.clamp(x_coords, 0, width - 1)

        mask_values = self.pore_mask[clipped_z, clipped_y, clipped_x]

        combined_check = mask_values & valid_coords

        # Check if all M positions are True for each particle
        all_true = torch.all(combined_check, dim=1)
        return all_true

    def _move_and_correct(self, coords_xyz_in):
        # TODO only update coords that are affected - don't round everything
        flipped_rounded = torch.round(torch.flip(coords_xyz_in, [-1]))
        num_samples = flipped_rounded.shape[0]

        clamped_coords = torch.clamp(flipped_rounded, 0 * flipped_rounded,
                                     (torch.tensor(self.boundary_mask.shape[:-1], device=self.device)
                                      .expand(num_samples, -1) - 1))

        int_coords = clamped_coords.T.int()
        corrections = self.boundary_mask[tuple(int_coords)]
        corrected_coords = clamped_coords + corrections
        return torch.flip(corrected_coords, [-1]).float()

    @property
    def roi_offset(self):
        if self.track is not None:
            # position at start time
            centre_coordinates = self.track(torch.tensor([0], device = self.device))
            shape_centre = torch.as_tensor(self.shape[::-1], device=self.device) / 2
            roi_offset = centre_coordinates - shape_centre
        else:
            roi_offset = 0
        return roi_offset

    # def move_coords_to_pore(self, track_params):  # can give either track params (N,M,3) or just one position (N,3)
    #     if len(track_params.shape) == 2 and track_params.shape[1] == 3:  # e.g. close_init
    #         corrected_coords = self._move_and_correct(track_params)
    #         track_params.copy_(corrected_coords)
    #         return track_params
    #     elif len(track_params.shape) == 3 and track_params.shape[2] == 3:  # e.g. moving all positions to pore
    #         num_particles = track_params.shape[0]
    #         num_positions = track_params.shape[1]
    #         reshaped_coords = track_params.reshape(-1, 3)
    #         corrected_flat = self._move_and_correct(reshaped_coords)
    #         corrected_reshaped = corrected_flat.reshape(num_particles, num_positions, 3)
    #         track_params.copy_(corrected_reshaped)
    #         return track_params
    #     else:
    #         raise ValueError(f"Input tensor should have shape (N, 3) or (N, M, 3), but got {track_params.shape}")

    def get_clamped_coordinates(self, coords_xyz, replace = False):
        coords_xyz = coords_xyz - mask_roi_offset(self)
        max_bounds = torch.tensor(self.shape[::-1], dtype = coords_xyz.dtype, device = coords_xyz.device) - 1
        for i in range(coords_xyz.ndim - 1):
            max_bounds = max_bounds.unsqueeze(0)
        coords_xyz_sample = torch.clamp(torch.floor(coords_xyz[...,:3]), 0 * coords_xyz, max_bounds).long()
        if replace:
            decimals = coords_xyz - torch.floor(coords_xyz)
            coords_xyz[:] = coords_xyz_sample + decimals
        return torch.unbind(coords_xyz_sample, dim = -1)[::-1]  # zyx order

    def move_coords_to_pore(self, coords_xyz):
        coords_zyx_sample = self.get_clamped_coordinates(coords_xyz, replace = True)
        corrections = self.boundary_mask[coords_zyx_sample]  # zyx order
        corrections = torch.flip(corrections, [-1]).float()
        coords_xyz[:] = coords_xyz + corrections + self.roi_offset
        return coords_xyz

    def find_edge_detections(self, track_params, edge_range=1):
        # particle coords N,M,3
        # edge range - how many voxels away from boundary is edge

        N, M, _ = track_params.shape

        # find tracks that have points in mask - automatic removal
        idx = torch.floor(track_params).long()

        flat_z = idx[..., 2].reshape(-1)
        flat_y = idx[..., 1].reshape(-1)
        flat_x = idx[..., 0].reshape(-1)

        dist_to_boundary_flat = self.distance_map_pore2grain[flat_z, flat_y, flat_x]
        dist_to_boundary = dist_to_boundary_flat.view(N, M)

        edge_coords = dist_to_boundary < edge_range
        edge_particles = edge_coords.any(dim=1)

        return edge_particles

    def random_nonzero(self, num_particles):
        centers_xyz = torch.flip(torch.nonzero(self.pore_mask[self.voi]), [-1])
        centers_xyz += torch.tensor([self.voi[2].start, self.voi[1].start, self.voi[0].start],
                                    dtype = centers_xyz.dtype, device=centers_xyz.device)

        # centers_xyz = torch.tensor(torch.flip(torch.where(init_mask, ),[0]))
        num_voxels = len(centers_xyz)
        random_indices = torch.randperm(num_voxels, device=centers_xyz.device)[:num_particles]
        centers_xyz = centers_xyz[random_indices].to(torch.float32)
        return centers_xyz

    def get_distance_map(self):
        return self.distance_map

    def __zero_mask_edges(self, widths):
        shape = self.shape
        ndim = len(shape)
        for dim in range(ndim):
            width = widths[dim]
            if width > shape[dim]: continue #skip if zero width > dimension of space
            lower_slice = [slice(None)] * ndim
            upper_slice = [slice(None)] * ndim
            lower_slice[dim] = slice(0, width)
            upper_slice[dim] = slice(shape[dim] - width, shape[dim])
            self.pore_mask[tuple(lower_slice)] = False
            self.pore_mask[tuple(upper_slice)] = False
        return self.pore_mask

    def calc_distance_map(self):
        inverted_pore_mask = (~self.pore_mask).cpu().numpy()
        voxel_coordinates = np.array(np.meshgrid(*[np.arange(0, dsize) for dsize in self.pore_mask.shape],
                                                 indexing='ij'))
        if np.any(inverted_pore_mask):
            self.distance_map, self.nearest_coords = snd.distance_transform_edt(inverted_pore_mask, return_distances=True,
                                                                                return_indices=True)
            pore_mask_np = (self.pore_mask).cpu().numpy()
            self.distance_map_pore2grain = snd.distance_transform_edt(pore_mask_np, return_distances=True)
            self.distance_map_pore2grain = torch.from_numpy(self.distance_map_pore2grain).to(self.device)
        else:
            self.distance_map = inverted_pore_mask * 0.
            self.nearest_coords = voxel_coordinates  # (3: zyx, nz, ny, nx)
            self.distance_map_pore2grain = self.pore_mask * torch.inf

        # calculating boundary mask
        self.boundary_mask = self.nearest_coords.copy()
        self.boundary_mask -= voxel_coordinates
        self.boundary_mask = np.rollaxis(self.boundary_mask, 0, self.pore_mask.ndim + 1)

        self.distance_map = torch.from_numpy(self.distance_map).to(self.device)
        self.nearest_coords = torch.from_numpy(self.nearest_coords).to(self.device)
        self.boundary_mask = torch.from_numpy(self.boundary_mask).to(self.device)
        self.max_distance = self.distance_map.max()

        return self.distance_map, self.nearest_coords, self.boundary_mask, self.distance_map_pore2grain

    # def __getattr__(self, name):
    #     if hasattr(self.pore_mask, name):
    #         return getattr(self.pore_mask, name)
    #     else:
    #         return getattr(self, name)
    #         raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        # Replace any occurrences of an *instance* of cls with the instance's pore_mask
        new_args = []
        for arg in args:
            if isinstance(arg, cls):
                new_args.append(arg.pore_mask)  # Access pore_mask from the instance
            else:
                new_args.append(arg)

        try:
            return func(*new_args, **kwargs)
        except Exception as e:
            raise NotImplementedError(f"Function '{func}' not supported by pore mask.") from e

    __torch_function__ = __torch_dispatch__

    def __getitem__(self, indices):
        return self.pore_mask[indices]

    def __array__(self):
        return self.pore_mask.cpu().numpy()


class PoreMaskPlain(PoreMaskFunctions):
    # noinspection PyMissingConstructor
    def __init__(self, shape, device, voi = None):
        self.shape = shape
        self.device = device
        self.pore_mask = None
        self.track = None
        self._voi = voi

    def __copy__(self):
        """ https://stackoverflow.com/questions/1500718/how-to-override-the-copy-deepcopy-operations-for-a-python-object"""
        cls = self.__class__
        result = cls.__new__(cls)
        result.__dict__.update(self.__dict__)
        return result

    def __deepcopy__(self, memo):
        """ https://stackoverflow.com/questions/1500718/how-to-override-the-copy-deepcopy-operations-for-a-python-object"""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, deepcopy(v, memo))
        return result

    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, shape):
        self._shape = shape

    def init_pore_mask(self, sample_components):
        pass

    def calc_distance_map(self):
        pass

    def get_clamped_coordinates(self, coords_xyz, replace = False):

        coords_xyz = coords_xyz - mask_roi_offset(self)
        max_bounds = torch.tensor(self.shape[::-1], dtype = coords_xyz.dtype, device = coords_xyz.device) - 1
        for i in range(coords_xyz.ndim - 1):
            max_bounds = max_bounds.unsqueeze(0)
        coords_xyz_sample = torch.clamp(torch.floor(coords_xyz[...,:3]), 0 * coords_xyz, max_bounds).long()
        if replace:
            decimals = coords_xyz - torch.floor(coords_xyz)
            coords_xyz[:] = coords_xyz_sample + decimals
        return torch.unbind(coords_xyz_sample, dim = -1)[::-1]  # zyx order

    def move_coords_to_pore(self, coords_xyz):
        # Todo: this breaks the particles' grad
        # coords_zyx_sample = self.get_clamped_coordinates(coords_xyz, replace = True)
        # coords_zyx_sample = torch.stack(coords_zyx_sample[::-1], dim = -1).float()
        # coords_xyz[:] = coords_zyx_sample + self.roi_offset
        return coords_xyz

    def find_edge_detections(self, track_params, edge_range=1):
        return torch.zeros(len(track_params), dtype = torch.bool, device = self.device)


    def check_particles_in_pore(self, track_params):
        return torch.ones(len(track_params), dtype = torch.bool, device = self.device)

    def random_nonzero(self, num_particles):
        centers_xyz = torch.rand((num_particles, 3), device=self.device)
        centers_xyz *= (torch.tensor(self.voi_shape[::-1], device=self.device).unsqueeze(0))
        centers_xyz += torch.tensor(self.voi_offset, device = self.device).unsqueeze(0)
        return centers_xyz

def calc_displacement_list(xyz1, xyz2):
    return [xyz2[i] - xyz1[i] for i in range(3)]

def add_displacement_list(xyz, dxyz):
    return [xyz[i] + dxyz[i] for i in range(3)]

def mask_roi_offset(mask):
    if hasattr(mask, 'track_model') and mask.track_model is not None:
        track_model, track_params = mask.track_model
        # position at start time
        centre_coordinates = track_model(track_params, torch.tensor([0], device = mask.device))
        shape_centre = torch.as_tensor(mask.shape[::-1], device=mask.device) / 2
        roi_offset = centre_coordinates - shape_centre
    else:
        roi_offset = 0
    return roi_offset
