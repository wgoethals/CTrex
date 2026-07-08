from ctrex.sample_description.shape_models import *
from ctrex.optimization.lossFunctions import forward_diffs_3d

class EventVolumeArray(VolumeArray):
    def __init__(self, dims, device, shape, voxel_scale, **kwargs):
        super(EventVolumeArray, self).__init__(dims, device, shape, voxel_scale, **kwargs)
        self.time_step_min = 0.
        self.time_step_max = 1e10
        self.register_parameter("attenuations", None)
        self.attenuations_0 = nn.parameter.UninitializedParameter()
        self.attenuations_1 = nn.parameter.UninitializedParameter()
        self.time_step_01 = nn.parameter.UninitializedParameter()

    @property
    def labels(self):
        return ['attenuations_0', 'attenuations_1', 'time_step_01']

    @property
    def attenuations(self):
        return self.attenuations_0

    def clamp_params(self):
        self.clamp_attenuation(self.attenuations_0)
        self.clamp_attenuation(self.attenuations_1)
        self.time_step_01.data = torch.clamp(self.time_step_01.data, self.time_step_min, self.time_step_max)
        return self.shape_params

    def _init_shapes(self, num_particles, init_mode=init_zeros, **kwargs):
        if init_mode == init_zeros:
            # constant attenuation of zero
            attenuations_0, attenuations_1 = torch.zeros((2,) + self.shape, dtype = torch.float32,
                                                         device=self.device)
        else:
            attenuations_0, attenuations_1 = torch.normal(self.attenuation_rand_mean, self.attenuation_rand_std,
                                                          size=(2,) + self.shape, dtype = torch.float32,
                                                          device=self.device)
        # time_step_01 = torch.ones_like(attenuations_0) * (self.time_step_min + self.time_step_max) / 2
        # time_step_01 = 1.1234 * torch.ones_like(attenuations_0) * (self.time_step_min + self.time_step_max) / 2
        time_step_01 = 0.8765 * torch.ones_like(attenuations_0) * (self.time_step_min + self.time_step_max) / 2
        self.attenuations_0 = nn.Parameter(attenuations_0)
        self.attenuations_1 = nn.Parameter(attenuations_1)
        self.time_step_01 = nn.Parameter(time_step_01)
        return self.shape_params

    @torch.no_grad()
    def init_close(self, shape_params: tuple[torch.Tensor,torch.Tensor,torch.Tensor], sigs):
        attenuations_0, attenuations_1, time_step_01 = shape_params
        attenuations_0 = torch.as_tensor(attenuations_0, device = self.device, dtype = self.attenuations_0.dtype)
        attenuations_1 = torch.as_tensor(attenuations_1, device = self.device, dtype = self.attenuations_0.dtype)
        time_step_01 = torch.as_tensor(time_step_01, device = self.device, dtype = self.attenuations_0.dtype)
        self.attenuations_0 = nn.Parameter(attenuations_0 + torch.rand(attenuations_0.shape, device = self.device) * sigs[0])
        self.attenuations_1 = nn.Parameter(attenuations_1 + torch.rand(attenuations_1.shape, device = self.device) * sigs[1])
        self.time_step_01 = nn.Parameter(time_step_01 + torch.rand(time_step_01.shape, device = self.device) * sigs[2])
        self.clamp_params()
        return self.shape_params

    @tt.register_metric  # to log unweighted value during validation
    @tt.register_loss
    def step_contrast(self):
        tv_dmu = ((self.attenuations_1 - self.attenuations_0).square() + 1e-12).sqrt().sum()
        loss = tv_dmu / (self.attenuation_max - self.attenuation_min)
        return loss

    # @tt.register_metric  # to log unweighted value during validation
    @tt.register_loss
    def step_tv(self):
        step = self.attenuations_1 - self.attenuations_0
        tv_step = tv_isotropic(step, self.voxel_scale).sum()
        return tv_step / (self.attenuation_max - self.attenuation_min)

    # @tt.register_metric  # to log unweighted value during validation
    @tt.register_loss
    def spatial_tv(self):
        tv_mu0 = tv_isotropic(self.attenuations_0, self.voxel_scale).sum()
        tv_mu1 = tv_isotropic(self.attenuations_1, self.voxel_scale).sum()
        return (tv_mu0 + tv_mu1) / (self.attenuation_max - self.attenuation_min)

    # @tt.register_metric  # to log unweighted value during validation
    @tt.register_loss
    def weighted_step_tv(self):
        """
        Edge-stopping TV regularization for transition times t01.
        """
        mu0 = self.attenuations_0
        mu1 = self.attenuations_1
        mu = (mu0 + mu1) / 2
        contrast = mu1 - mu0
        t01 = self.time_step_01
        eps = 1e-6
        alpha = 1.0
        bc = 'neumann'

        # Gradient magnitude of attenuation
        dx_m, dy_m, dz_m = forward_diffs_3d(mu, self.voxel_scale, bc = bc)
        grad_mu = (dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)

        # Gradient magnitude of contrast
        dx_c, dy_c, dz_c = forward_diffs_3d(contrast, self.voxel_scale, bc = bc)
        grad_contrast = (dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)

        # Edge-stopping weight (small at strong edges)
        weight = (-alpha * (grad_mu + grad_contrast)).exp()
        weight = weight.detach()  # do not propagate gradients through weight, this would adjust edges

        # TV of t01 (vector norm per voxel)
        tv_t01 = tv_isotropic(t01, self.voxel_scale, eps=eps, bc=bc)

        # Weighted TV
        weighted_tv = (weight * tv_t01).sum() / (self.time_step_max - self.time_step_min)

        return weighted_tv

    def sample_attenuation(self, voxel_coordinates_xyz, shape_track, voxel_size, sampled_projections):
        """ For each voxel coordinate, sample the attenuation value """
        # input: (N=1 num_shapes, C=1, D_in, H_in, W_in),
        # grid: (N=1, D_out = num_projections, H_out = V, W_out = U, 3:zyx)
        # output: (N=1, C=1, D_out = num_projections, H_out = V, W_out = U
        # https://stackoverflow.com/questions/61570727/how-to-use-pytorchs-grid-sample
        # roi offset at start for shape 0
        volume_index = 0
        roi_offsets = self.roi_offsets(shape_track)
        voxel_coordinates_xyz = voxel_coordinates_xyz - roi_offsets[volume_index]
        voxel_coordinates_xyz = (voxel_coordinates_xyz / self.voxel_scale
                                 / ((torch.as_tensor(self.shape[::-1], device = self.device) - 1) / 2)  # between 0 and 2
                                 - 1  # between -1 and +1 is in bounds
                                 ).unsqueeze(0)
        kwargs = dict(align_corners=True, mode=self.interpolation_mode, padding_mode='zeros')
        attenuations_0 = torch.nn.functional.grid_sample(self.attenuations_0.unsqueeze(0).unsqueeze(0),
                                                         voxel_coordinates_xyz, **kwargs)
        attenuations_1 = torch.nn.functional.grid_sample(self.attenuations_1.unsqueeze(0).unsqueeze(0),
                                                         voxel_coordinates_xyz, **kwargs)
        time_step_01 = torch.nn.functional.grid_sample(self.time_step_01.unsqueeze(0).unsqueeze(0),
                                                       voxel_coordinates_xyz, **kwargs)
        attenuations_0 = attenuations_0.squeeze(0).squeeze(0).unsqueeze(-1).unsqueeze(-1)
        attenuations_1 = attenuations_1.squeeze(0).squeeze(0).unsqueeze(-1).unsqueeze(-1)
        time_step_01 = time_step_01.squeeze(0).squeeze(0).unsqueeze(-1).unsqueeze(-1)
        attenuations = attenuations_0 + (attenuations_1 - attenuations_0) * (
           (torch.tensor(sampled_projections, device = time_step_01.device) > time_step_01))
        sampled_shape_params = dict(zip(self.labels, (attenuations_0, attenuations_1, time_step_01)))
        return attenuations, sampled_shape_params  # shape: (num_z, num_y, num_x, num_particles = 1, num_projections = 1

    @tt.register_metric
    def event_similarity(self, other_gt):
        """
        import matplotlib.pyplot as plt
        import numpy as np
        select = self.attenuations_1 - self.attenuations_0
        # select = attenuations_1_gt - attenuations_0_gt
        select = self.time_step_01 * 1.0
        select = time_step_01_gt * 1.0
        select[~ events_mask] = np.nan
        plt.imshow(select[:,115].detach().cpu().numpy(), vmin = 0, vmax = 0.5, cmap = 'gray')
        plt.imshow(select[:,115].detach().cpu().numpy(), vmin = 0, vmax = 2223, cmap = 'turbo')
        plt.colorbar()
        plt.show()
        """
        if other_gt is None:
            return None
        metrics = {}
        attenuations_0_gt = self.scale_parameter(other_gt, 'attenuations_0')
        attenuations_1_gt = self.scale_parameter(other_gt, 'attenuations_1')
        time_step_01_gt = self.scale_parameter(other_gt, 'time_step_01')
        # thresh_contrast = 0.4  # 0.2 before
        # events_mask = (attenuations_1_gt - attenuations_0_gt).abs() > thresh_contrast
        events_mask = time_step_01_gt != 0
        event_diff_vol = (time_step_01_gt - self.time_step_01)[events_mask]
        event_precision = float(event_diff_vol.square().mean().sqrt())
        metrics['t01_precision'] = event_precision

        event_bias = float(self.time_step_01[events_mask].mean() - time_step_01_gt[events_mask].mean())
        metrics['t01_bias'] = event_bias

        # unbiased precision
        event_diff_vol = (time_step_01_gt - (self.time_step_01 - event_bias))[events_mask]
        event_precision_b = float(event_diff_vol.square().mean().sqrt())
        metrics['t01_precision_b'] = event_precision_b

        # import matplotlib.pyplot as plt
        # plt.imshow(((time_step_01_gt - self.time_step_01) * events_mask)[376//2].cpu().numpy(), vmin = -500, vmax = 500, cmap = 'bwr')
        # plt.colorbar()
        # plt.show()
        del event_diff_vol

        contrast_diff_vol = ((attenuations_1_gt - attenuations_0_gt) - (self.attenuations_1 - self.attenuations_0))[events_mask]
        contrast_precision = float(contrast_diff_vol.square().mean().sqrt())
        metrics['contrast_precision'] = contrast_precision
        return metrics