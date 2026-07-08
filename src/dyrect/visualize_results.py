from ctrex.optimization.visualize_results import *
from dyrect.shape_models import EventVolumeArray

class VisualizeResultsEvent(VisualizeResults):
    def __init__(self,
                 ct_dataset: CTDataset,
                 recon_name,

                 plot_comparison = [plot_overlap_sinogram, plot_difference_sinogram, plot_ground_truth_sinogram][1],
                 cmap = ['white', 'seismic'][1],
                 max_scaling = None,
                 clean = True,
                 plot_3d = False,
                 truth_sample = None,
                 init_sample = None,
                 diff_scale = 0.3):
        super().__init__(ct_dataset, recon_name, plot_comparison, cmap, max_scaling, clean,
                         plot_3d, truth_sample, init_sample)
        self.diff_scale = diff_scale

    def on_train_end(self, trainer, ct_recon) -> None:
        logger = trainer.logger  # type: TensorBoardLogger
        recon_name = logger.name  # e.g. dirname of projections 3D tif
        if not hasattr(ct_recon.ct_sample.projectors, 'event_projector'):
            return
        event_volume = ct_recon.ct_sample.projectors.event_projector.shape_model  # type: EventVolumeArray
        attenuations_0, attenuations_1, time_step_01 = event_volume.shape_params
        limits_t = (0, ct_recon.ct_sample.trajectory.num_projections)
        reconstructed_volume = time_step_01.detach().cpu().numpy()
        recon_volume_file = os.path.join(self.scan_folder, f'{recon_name}_t01.tif')
        ft.write_tiff(recon_volume_file, reconstructed_volume, limits_t, np.uint16)
        limits = event_volume.limits
        reconstructed_volume = attenuations_0.detach().cpu().numpy()
        recon_volume_file = os.path.join(self.scan_folder, f'{recon_name}_mu0.tif')
        ft.write_tiff(recon_volume_file, reconstructed_volume, limits, np.uint16)
        reconstructed_volume = attenuations_1.detach().cpu().numpy()
        recon_volume_file = os.path.join(self.scan_folder, f'{recon_name}_mu1.tif')
        ft.write_tiff(recon_volume_file, reconstructed_volume, limits, np.uint16)


    def plot_recon_results(self, ct_sample_recon, sinogram, reconstructed_sinogram, sampled_projections):
        fig = plt.figure(figsize=(12, 6))

        # plot central difference sinogram
        ax = plt.subplot(2, 3, 1)
        height = sinogram.shape[0]
        angles = ct_sample_recon.trajectory.angles[sampled_projections].detach().cpu().numpy()
        self.plot_comparison(np.max(sinogram[height // 8: - height // 8], axis=0),
                        np.max(reconstructed_sinogram[height // 8: - height // 8], axis=0),
                        ax, self.max_scaling, y_axis=angles, cmap = self.cmap)

        # plot aggregate difference projection
        ax = plt.subplot(2, 3, 4)
        self.plot_comparison(np.max(sinogram, axis=1),
                        np.max(reconstructed_sinogram, axis=1),
                        ax, self.max_scaling, ylabel='v', cmap = self.cmap)

        # sample xy, yz views at start and end projection
        attenuations_x0, extent_x0, shape_params_x0, limits = slice_attenuation(ct_sample_recon, 2, [0])
        attenuations_z0, extent_z0, shape_params_z0, limits = slice_attenuation(ct_sample_recon, 0, [0])
        attenuations_x1, extent_x1, shape_params_x1, limits = slice_attenuation(
            ct_sample_recon, 2, [ct_sample_recon.trajectory.num_projections-1])
        attenuations_z1, extent_z1, shape_params_z1, limits = slice_attenuation(
            ct_sample_recon, 0, [ct_sample_recon.trajectory.num_projections-1])
        diff_z = attenuations_z1 - attenuations_z0
        diff_x = attenuations_x1 - attenuations_x0

        ax = fig.add_subplot(2, 3, 2)
        t01_z = shape_params_z0['time_step_01'].squeeze().detach().cpu().numpy()
        # t01_z[np.abs(diff_z) < 0.2] = np.nan
        alpha = np.clip(np.abs(diff_z / self.diff_scale), 0.2, 1)
        imshow_colorbar(ax, t01_z, [ct_sample_recon.event_volume.time_step_min, ct_sample_recon.event_volume.time_step_max],
                        cmap = 'turbo', extent = extent_x0, alpha = alpha)

        ax = fig.add_subplot(2, 3, 5)
        t01_x = shape_params_x0['time_step_01'].squeeze().detach().cpu().numpy()
        # t01_x[np.abs(diff_x) < 0.2] = np.nan
        alpha = np.clip(np.abs(diff_x / self.diff_scale), 0.2, 1)
        imshow_colorbar(ax, t01_x, [ct_sample_recon.event_volume.time_step_min, ct_sample_recon.event_volume.time_step_max],
                        cmap = 'turbo', extent = extent_x0, alpha = alpha)

        ax = fig.add_subplot(2, 3, 3)
        imshow_colorbar(ax, attenuations_z0, limits, extent = extent_z0)
        # left half of the axes for diff
        alpha = np.ones_like(diff_z) * 0.9
        alpha[:,attenuations_z0.shape[1] // 2:] = 0
        imshow_colorbar(ax, diff_z, [-self.diff_scale, self.diff_scale], cmap ='seismic', alpha = alpha, extent = extent_z0)

        ax = fig.add_subplot(2, 3, 6)
        imshow_colorbar(ax, attenuations_x0, limits, extent = extent_x0)
        # left half of the axes for diff
        alpha = np.ones_like(diff_x) * 0.9
        alpha[:, attenuations_x0.shape[1] // 2:] = 0
        imshow_colorbar(ax, diff_x, [-self.diff_scale, self.diff_scale], cmap ='seismic', alpha = alpha, extent = extent_x0)

        return fig