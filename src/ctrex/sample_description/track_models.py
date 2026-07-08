import torch
from torch import nn

from ctrex.sample_description.PoreMaskFunctions import PoreMaskPlain, PoreMaskFunctions
from ctrex.sample_description.initFunctions import (random_coordinates_mask, random_coordinates_volume,
                                                    close_coordinates_mask, close_control_points,
                                                    nearby_velocity_init)
from ctrex.optimization import torchtools as tt

"""
Everything in sample domain (xyzt)
"""

init_random = 'init_random'
init_zeros = 'init_zeros'
init_random_nearby_vel = 'init_random_nearby_vel'


class TrackModel(tt.OptimModule):
    def __init__(self, dims, device, vol_shape, learning_rate = None, pore_mask = None,
                 mask_confines = True, **kwargs):
        super().__init__(None)
        self.dims = dims
        self.device = device
        self.vol_shape = vol_shape
        self.pore_mask = pore_mask
        self.mask_confines = mask_confines  # indicate if pore_mask should be active for this model
        for kw, arg in kwargs.items():
            setattr(self, kw, arg)
        self.control_points = torch.nn.UninitializedParameter()
        self.learning_rate = learning_rate
    
    @property
    def num_control_points(self):
        raise NotImplementedError
    
    @num_control_points.setter
    def num_control_points(self, value):
        raise NotImplementedError

    @property
    def num_particles(self):
        return self.control_points.shape[0]
    
    @property
    def labels(self):
        raise NotImplementedError
    
    def forward(self, track_time):
        raise NotImplementedError
    
    def params_to_dataframe(self, params, track_time, dataset_name):
        raise NotImplementedError

    @property
    def track_params(self):
        return list(self.parameters(False))[0]
    
    def _init_tracks(self, num_particles, init_mode = init_random):
        raise NotImplementedError

    def init_tracks(self, num_particles, init_mode = init_random):
        if num_particles is None:
            return self.control_points
        self._init_tracks(num_particles, init_mode)
        self.clamp_params()
        return self.control_points

    def init_close(self, track_params, sigs = None):
        raise NotImplementedError

    @torch.no_grad()
    def clamp_params(self, shape_params, part_dist_params):
        raise NotImplementedError

    @torch.no_grad()
    def shake_params(self, shake_width):
        raise NotImplementedError

    @torch.no_grad()
    def append_params(self, track_params, new_track_params):
        appended_track_params = torch.cat((track_params, new_track_params), dim=0)
        appended_track_params.requires_grad_(track_params.requires_grad)
        return appended_track_params

    @torch.no_grad()
    def remove_params(self, track_params, removal_indices):
        removed_params = track_params[~removal_indices]
        removed_params.requires_grad_(track_params.requires_grad)
        return removed_params

    @torch.no_grad()
    def calc_distance_matrix(self):
        raise NotImplementedError

    def centers_time(self, track_time):
        centers_time = self(track_time)
        return centers_time

    @tt.register_loss
    def out_of_pore_tracks(self):
        coords_zyx_sample = self.pore_mask.get_clamped_coordinates(self.control_points[..., :3])
        distances = self.pore_mask.distance_map[coords_zyx_sample]
        normalized_distances = torch.clamp(distances / self.pore_mask.max_distance, 0.0, 1.0)
        return torch.sum(normalized_distances)

    def check_tracks_in_pore(self):
        if self.pore_mask is None:
            return torch.ones(self.num_particles, dtype = torch.bool, device = self.device)
        return self.pore_mask.check_particles_in_pore(self.control_points)



class KnownTrack(TrackModel):
    num_control_points = 2
    def __init__(self, dims, device, vol_shape, control_points, **kwargs):
        super().__init__(dims, device, vol_shape, **kwargs)
        self.control_points = nn.Parameter(control_points, requires_grad = False)
        # self.num_control_points = 2 #for display?

    @property
    def labels(self):
        return ['center_x', 'center_y', 'center_z']

    def forward(self, track_time):
        track_params = self.control_points
        M = track_params.shape[1]  # Todo: give name
        track_index = (track_time*(M-1)).round().to(torch.long)  # range from 0 to max index
        assert len(torch.unique(track_index)) == len(track_index), "Non-unique indices in KnownTrack - check global angles match simulated number of projections"
        return track_params[:,track_index,:]


class StaticTrack(TrackModel):
    num_control_points = 1

    def __init__(self, dims, device, vol_shape, bounds =(0,) * 6, **kwargs):
        self.bounds = bounds  # Todo: make this part of pore_mask?
        super().__init__(dims, device, vol_shape, **kwargs)
    
    @property
    def labels(self):
        return ['center_x', 'center_y', 'center_z']

    def _init_tracks(self, num_particles, init_mode = init_random):
        if self.mask_confines:
            centers_xyz = random_coordinates_mask(num_particles, self.pore_mask, self.device)
        else:
            centers_xyz = random_coordinates_volume(num_particles, self.vol_shape, self.device, self.dims)
        centers_xyz = centers_xyz.unsqueeze(1)  # add time dimension
        self.control_points = nn.Parameter(centers_xyz)
        return self.control_points

    def init_close(self, track_params, sigs = None):
        centers_xyz = close_control_points(track_params[:, :1, :3], self.pore_mask, sigs[:3])
        self.control_points = nn.Parameter(centers_xyz)
        self.clamp_params()
        return centers_xyz

    def forward(self, track_time):
        offsets = self.control_points[:]  # .unsqueeze(1) - choosing to unsqueeze from the start  # (N_particles, 1, 3)
        tracks = offsets.to(track_time.device) + track_time.view(1,-1,1) * 0
        if self.pore_mask is not None and self.mask_confines:  # confine particles
            tracks = self.pore_mask.move_coords_to_pore(tracks)
        return tracks  # (N_particles, N_theta, 3)

    @torch.no_grad()
    def clamp_params(self):
        for di in range(3):
            self.control_points[...,di].data.clamp_(min=self.bounds[2*di],
                                                    max=self.vol_shape[2 - di] - self.bounds[2 * di + 1] + 1e-4)
        return self.control_points

    @torch.no_grad()
    def shake_params(self, shake_width):
        self.control_points[..., :3] += (torch.rand_like(self.control_points[..., :3]) * 2 - 1) * shake_width
        self.pore_mask.move_coords_to_pore(self.control_points[..., :3])

    @torch.no_grad()
    def calc_distance_matrix(self):
        positions = self.control_points.squeeze(1)  # (N, 3)
        return torch.cdist(positions, positions)  # (N, N)


class LinearTrack(StaticTrack):
    def __init__(self, dims, device, vol_shape, displacement_max = (0, 0, 0), bendy_std = (0, 0, 0), **kwargs):
        # variations along track
        self.bendy_std = bendy_std
        # total track
        self.displacement_max = torch.tensor(displacement_max, dtype = torch.float32, device = device)
        self.num_control_points = 2
        super().__init__(dims, device, vol_shape, **kwargs)
        
    def forward(self, track_time):
        track_params = self.control_points
        centers_xyz_0, centers_xyz_1 = track_params[:,:1], track_params[:,1:2]  # todo: move_coords_to_pore?
        tracks = centers_xyz_0 + track_time.view(1,-1,1) * (centers_xyz_1 - centers_xyz_0)
        if self.pore_mask is not None:  # confine particles
            tracks = self.pore_mask.move_coords_to_pore(tracks)
        return tracks  # (num_particles, num_sampled_projections, 3)

    def init_close(self, track_params, sigs = None):
        centers_xyz = close_control_points(track_params[:, [0,-1],:3], self.pore_mask, sigs[:3])
        self.control_points = nn.Parameter(centers_xyz)
        self.clamp_params()
        return centers_xyz
    
    def _init_tracks(self, num_particles, init_mode = init_random_nearby_vel):
        centers_xyz = random_coordinates_mask(num_particles, self.pore_mask, self.device)
        if init_mode == init_random:
            centers_xyz2 = close_coordinates_mask(centers_xyz, self.displacement_max, self.pore_mask)
        elif init_mode == init_random_nearby_vel:
            centers_xyz2 = nearby_velocity_init(centers_xyz, self.control_points.data, self.pore_mask)
        else:
            raise NotImplementedError("init_mode not recognized")
        track_params = torch.stack((centers_xyz, centers_xyz2), dim = 1)  # (num_particles, 2, 3)
        self.control_points = nn.Parameter(track_params)
        return self.control_points

    @torch.no_grad()
    def clamp_params(self):
        track_params = self.control_points
        displacements_max = self.displacement_max
        displacements = track_params[:, 1, :3] - track_params[:, 0, :3]
        clamped_displacement = torch.clamp(displacements, -displacements_max, displacements_max)
        self.control_points[:, 1, :3] = self.control_points[:,0,:3] + clamped_displacement
        track_params = super().clamp_params()
        return track_params
    
    @property
    def num_control_points(self):
        return self._num_control_points
    
    @num_control_points.setter
    def num_control_points(self, num_control_points):
        self._num_control_points = 2

    @torch.no_grad()
    def calc_distance_matrix(self):
        expanded_a = self.control_points.unsqueeze(1)  # (N, 1, M, 3)
        expanded_b = self.control_points.unsqueeze(0)  # (1, N, M, 3)
        distances = torch.linalg.norm(expanded_a - expanded_b, dim=3)  # (N, N, M)
        mean_dists = distances.mean(dim=2)  # (N, N)
        return mean_dists


class PiecewiseLinearTrack(StaticTrack):
    def __init__(self, dims, device, vol_shape, num_segments = 2, displacement_max=(0, 0, 0), bendy_std=(0, 0, 0), **kwargs):
        # variations along track
        self.bendy_std = bendy_std
        # total track
        self.displacement_max = torch.tensor(displacement_max, dtype=torch.float32, device=device)
        self.num_control_points = num_segments + 1
        super().__init__(dims, device, vol_shape, **kwargs)

    def forward(self, track_time):
        track_params = self.control_points
        K, N_vertices, D = track_params.shape
        T = track_time.shape[0]
        N_segments = N_vertices - 1
        delta_t = 1.0 / N_segments

        # Find which segment 'i' each time point belongs to
        segment_idx = torch.floor(track_time / delta_t)
        segment_idx = torch.clamp(segment_idx, max=N_segments - 1).long() #handle t=1 case
        t_start = segment_idx.float() * delta_t
        t_rescaled = (track_time - t_start) / delta_t
        t_rescaled_broadcast = t_rescaled.view(1, T, 1)
        start_points = track_params[:, segment_idx]
        end_points = track_params[:, segment_idx + 1]
        displacement = end_points - start_points
        tracks = start_points + t_rescaled_broadcast * displacement

        if self.pore_mask is not None:  # confine particles
            tracks = self.pore_mask.move_coords_to_pore(tracks)
        return tracks  # (num_particles, num_sampled_projections, 3)

    def init_close(self, track_params, sigs=None):
        timepoints = torch.linspace(0, track_params.shape[1], self.num_control_points, dtype=torch.long, device=self.device)

        centers_xyz = close_control_points(track_params[:, timepoints, :3], self.pore_mask, sigs[:3])
        self.control_points = nn.Parameter(centers_xyz)
        self.clamp_params()
        return centers_xyz


    def _init_tracks(self, num_particles, init_mode = init_random_nearby_vel):
        centers_xyz = random_coordinates_mask(num_particles, self.pore_mask, self.device)
        if init_mode == init_random:
            centers_xyz_end = close_coordinates_mask(centers_xyz, self.displacement_max, self.pore_mask)
        elif init_mode == init_random_nearby_vel:
            centers_xyz_end = nearby_velocity_init(centers_xyz, self.control_points.data, self.pore_mask)
        else:
            raise NotImplementedError("init_mode not recognized")
        #add linear points along line
        timepoints = torch.linspace(0, 1, self.num_control_points, dtype = torch.float32, device = self.device)
        tracks = centers_xyz.unsqueeze(1) + timepoints.view(1, -1, 1) * (centers_xyz_end - centers_xyz).unsqueeze(1)
        self.control_points = nn.Parameter(tracks)
        return self.control_points

    @torch.no_grad()
    def clamp_params(self):
        track_params = self.control_points
        num_segments = self.num_control_points-1
        displacements_max = self.displacement_max/num_segments
        for i in range(num_segments):
            displacements = track_params[:, i+1, :3] - track_params[:, i, :3]
            clamped_displacement = torch.clamp(displacements, -displacements_max, displacements_max)
            self.control_points[:, i+1, :3] = self.control_points[:, i, :3] + clamped_displacement
        track_params = super().clamp_params()
        return track_params

    @property
    def num_control_points(self):
        return self._num_control_points

    @num_control_points.setter
    def num_control_points(self, num_control_points):
        self._num_control_points = num_control_points

    @torch.no_grad()
    def calc_distance_matrix(self):
        expanded_a = self.control_points.unsqueeze(1)  # (N, 1, M, 3)
        expanded_b = self.control_points.unsqueeze(0)  # (1, N, M, 3)
        distances = torch.linalg.norm(expanded_a - expanded_b, dim=3)  # (N, N, M)
        mean_dists = distances.mean(dim=2)  # (N, N)
        return mean_dists

class NurbsTrack(LinearTrack):
    def __init__(self, dims, device, vol_shape, degree, num_control_points, **kwargs):
        self.weight_min = 0.3
        self.weight_mean = 1
        self.weight_std = 0
        self.degree = degree
        self.time_bounds = (0,1)
        self.num_control_points = num_control_points
        self.knot_vector = self.uniform_knot_vector()
        super().__init__(dims, device, vol_shape, **kwargs)
        
    @property
    def num_control_points(self):
        return self._num_control_points

    @num_control_points.setter
    def num_control_points(self, num_control_points):
        self._num_control_points = max(self.degree + 1, num_control_points)
        self.knot_vector = self.uniform_knot_vector()

    @property
    def labels(self):
        return ['center_x', 'center_y', 'center_z', 'weight']
    
    def uniform_knot_vector(self):
        # one global and immutable knot vector, not separate for all particles
        knot_vector = torch.cat([torch.zeros(self.degree),
                                 torch.linspace(0, 1, self.num_control_points - self.degree + 1),
                                 torch.ones(self.degree)], dim=0)  # (num_controls + deg + 1)
        return knot_vector
    
    def forward(self, track_time):
        num_tracks = len(self.control_points)
        time_points = (track_time * (self.time_bounds[1] - self.time_bounds[0]) + self.time_bounds[0])
        time_points = time_points.expand(num_tracks, -1)
        tracks = self.nurbs_track(track_time, self.control_points, self.knot_vector, time_points)[...,:self.dims]  # xyz
        if self.pore_mask is not None:  # confine particles
            tracks = self.pore_mask.move_coords_to_pore(tracks)
        return tracks

    def _init_tracks(self, num_particles, init_mode = init_random):
        random_tracks = super()._init_tracks(num_particles, init_mode)
        # repeat last control point for memory allocation
        random_tracks = torch.cat((random_tracks[:,:-1],) + (random_tracks[:,-1:],) * (self.num_control_points - 1),
                                  dim = -2)
        random_tracks = close_control_points(random_tracks, self.pore_mask, sigs = self.bendy_std)
        weights = torch.normal(mean=self.weight_mean, std = self.weight_std,
                               size=(num_particles, self.num_control_points, 1), device = self.device)
        random_tracks = torch.cat((random_tracks, weights), dim = -1)
        self.control_points = nn.Parameter(random_tracks)
        return self.control_points

    def init_close(self, track_params, sigs = None):
        #TODO not updated
        raise NotImplementedError("Not updated to parameters yet")
        # other track does not need to have the same number of control points
        random_tracks = super().init_close(track_params[:, [0,-1],:3], self.pore_mask, sigs[:3])
        # repeat last control point for memory allocation
        random_tracks = torch.cat((random_tracks[:,:-1],) + (random_tracks[:,-1:],) * (self.num_control_points - 1),
                                  dim = -2)
        random_tracks = close_control_points(random_tracks, self.pore_mask, sigs = (0,0,0))  # straight line
        
        weights = torch.normal(mean=track_params[..., :self.num_control_points, -1:],  # cropping - not exactly the same
                               std = sigs[-1] * torch.ones_like(track_params[..., :self.num_control_points, -1:]))
        close_tracks = torch.cat((random_tracks, weights), dim = -1)
        return close_tracks

    # Convert control points to homogeneous form (x*w, y*w, w)
    @staticmethod
    def to_homogeneous(points):
        dimension = points.shape[-1] - 1  # xyt = 3
        homogeneous_points = torch.stack([points[..., dim] * points[..., -1] for dim in range(dimension)]
                                         + [points[..., -1]], dim=-1)
        return homogeneous_points
    
    # Convert back from homogeneous to Cartesian coordinates (x/w, y/w)
    @staticmethod
    def from_homogeneous(points):
        return points[...,:-1] / points[..., -1:]  # Broadcasting ensures correct division
    
    # De Boor's Algorithm for evaluating a NURBS curve
    def bspline_curve(self, u_values, control_points, knot_vector = None):
        """
        Evaluates the NURBS curve at parameter u using the De Boor algorithm.
        """
        num_tracks, num_control_points, num_dims = control_points.shape
        knot_vector = self.knot_vector if knot_vector is None else knot_vector
        knot_vector = knot_vector.to(u_values.device)
        if u_values.ndim == 1:  # first dimension is track dimension
            u_values = u_values.unsqueeze(0).expand(num_tracks, -1)
            knot_vector = knot_vector.unsqueeze(0).expand(num_tracks, -1)
    
        degree = knot_vector.shape[-1] - num_control_points - 1
        num_tracks, num_samples = u_values.shape
    
        # Find the span indices for all u values
        u_values = u_values.unsqueeze(-1)  # Shape (num_tracks, num_samples, 1 -> num_dims) for broadcasting
        span_indices = (u_values >= knot_vector.unsqueeze(-2)[...,:-1]) & (u_values <= knot_vector.unsqueeze(-2)[...,1:])
        span_indices = span_indices.int().argmax(dim=-1)  # First True index per u_value
    
        # Ensure spans stay within bounds
        k = span_indices = torch.clamp(span_indices, min=degree, max=num_control_points - 1)
    
        # De Boor's recursion formula
        d = torch.stack([control_points.gather(dim = -2, index = j + span_indices.unsqueeze(-1).expand(-1, -1, num_dims) - degree)
                         for j in range(0, degree + 1)], -2)
    
        for r in range(1, degree + 1):
            for j in range(degree, r - 1, -1):
                alpha_indices = span_indices - degree + j
    
                # Compute knot values safely
                # alpha_indices = span_indices - degree + torch.arange(num_tracks, device=u_values.device).view(1, 1, -1)
                knot_left = knot_vector.gather(dim=-1, index=alpha_indices)  # Shape (num_tracks, num_samples)
                knot_right = knot_vector.gather(dim=-1, index=alpha_indices + 1)
    
                # Compute alpha
                alpha_denominators = knot_right - knot_left
                alpha_denominators = torch.where(alpha_denominators == 0,
                                                 torch.ones_like(alpha_denominators), alpha_denominators)  # Prevent div by zero
                alpha = (u_values.squeeze(-1) - knot_left) / alpha_denominators
                alpha = alpha.unsqueeze(-1)  # Shape (num_tracks, num_samples, 1) for broadcasting
    
                # Compute the recursive update
                dc = d.clone()  # Ensure we don't modify in place
                d[..., j, :] = (1 - alpha) * dc[..., j - 1, :] + alpha * dc[..., j, :]
    
        # Select final evaluated points from homogeneous coordinates
        final_points = d[...,degree,:]
    
        return final_points

    @torch.no_grad()
    def clamp_params(self, track_params):
        super().clamp_params(track_params)
        track_params[:,:,-1] = torch.clamp(track_params[:,:,-1], min = self.weight_min)  # positive weights
        return track_params

    def calc_distance_matrix(self):
        raise NotImplementedError("Only get average distance of control points, not track necessarily")
        # super().calc_distance_matrix(track_params[...,:3])


    def nurbs_curve(self, u_values, control_points, knot_vector = None):
        knot_vector = self.knot_vector if knot_vector is None else knot_vector
        # Convert to Homogeneous coordinates
        degree = knot_vector.shape[-1] - control_points.shape[1] - 1
        homogeneous_points = self.to_homogeneous(control_points)
        final_points = self.bspline_curve(u_values, homogeneous_points, knot_vector)
        # Convert back to Cartesian coordinates
        final_points = self.from_homogeneous(final_points)
        return final_points
    
    def nurbs_track(self, u_values, control_points, knot_vector = None, time_points = None):
        """
        Evaluates the NURBS curve at parameter u using the De Boor algorithm.
        """
        knot_vector = self.knot_vector if knot_vector is None else knot_vector
        degree = knot_vector.shape[-1] - control_points.shape[1] - 1
        curve_points = self.nurbs_curve(u_values, control_points[..., list(range(self.dims)) + [-1]], knot_vector)  # x y w no time dependence
        # time_points = evaluate_bspline(u_values, control_points[...,degree - 2:-degree + 1,-2:-1],
        #                                knot_vector [...,degree - 1:-degree + 1], 1)  # piecewise linear
        if time_points is None:
            time_points = (control_points[:,:1,-2] + u_values * control_points[:,-1:,-2])  # only start and end matter
        points = torch.concatenate([curve_points, time_points.unsqueeze(-1)], -1)
        return points

    @staticmethod
    def find_u_from_t(batch_t_values, time_points, u_values_full):
        t0, t1 = time_points[...,:1], time_points[...,-1:]
        # batch_t_values = t0 + u * (t1 - t0) 
        u = (batch_t_values - t0) / (t1 - t0) * (1-0)
    
        # soften the blow
        # u = torch.clamp(u, 0., 1.)  # todo: relax value
        u_indices = torch.sum(u.unsqueeze(-1) > u_values_full.unsqueeze(-2), dim = -1).detach().numpy()  # temp shape (num_tracks, num_samples, num_projections)
        return u, u_indices


