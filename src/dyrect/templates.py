"""
Convenience methods to get CT simulators with some default settings

"""

from ctrex.utils.templates import *
from dyrect.projectors import EventCTSimulation, EventLargeCTSimulation
from dyrect.shape_models import EventVolumeArray
from dyrect.visualize_results import VisualizeResultsEvent
from dyrect.reconstruction import CTReconstructionEvent, CTReconstructionEvent2

def add_event_volume_projector(ct_simulation: cs.CTSimulation, voxel_scale = 1, roi = None, vol_limits = None,
                               ) -> None:
    device = ct_simulation.device
    vol_shape = ct_simulation.trajectory.volume.vol_shape
    voi, voi_shape, voi_centre = ct_simulation.trajectory.roi_to_voi(roi)
    voi_shape = (int(voi_shape[0] // voxel_scale), int(voi_shape[1] // voxel_scale), int(voi_shape[2] // voxel_scale))

    pore_mask = PoreMaskPlain(vol_shape, device)
    component_volume = SampleComponent(
        tm.StaticTrack(2, device, vol_shape, learning_rate = 0,
                       bounds = [half_size for dim in range(3) for half_size in (vol_shape[2-dim] / 2,)*2],
                       pore_mask = pore_mask),
        EventVolumeArray(3, device, voi_shape, voxel_scale, attenuation_range=vol_limits, learning_rate=0.6),
    )

    ct_simulation.add_projector('event_volume', EventLargeCTSimulation(component_volume, sampling_rate=1))
    component_volume.shape_model.time_step_min = 0
    component_volume.shape_model.time_step_max = ct_simulation.trajectory.num_projections
    component_volume.init_component(1)  # 1 volume
    with torch.no_grad():
        component_volume.track_model.control_points.data = voi_centre.unsqueeze(0)


def reconstruct_dataset_events(ct_dataset: dl.CTDataset, ct_sample: cs.CTSimulation, recon_name,
                               iterations = 1, subset_size_stat = 40, subset_size_dyn = 200, callbacks = (), num_frames = 3,
                               reconstruct = True, learning_rate = 0.5, gt_sample = None, num_wait = 0,
                               data_loss_func = torch.nn.MSELoss(reduction = 'sum'), projection_indices = None):
    logger = get_logger(ct_dataset)
    visualizer = VisualizeResultsEvent(ct_dataset, recon_name)
    callbacks = (visualizer,) + callbacks
    projection_indices = projection_indices or range(ct_dataset.num_projections)
    ct_sample.event_volume.time_step_max = projection_indices[-1]

    sampler_stat = samplers.OrderedSubsetSampler(projection_indices, subset_size=subset_size_stat)
    sampler_dyn = samplers.OrderedSubsetSampler(projection_indices, subset_size=subset_size_dyn)
    reconstructor = CTReconstructionEvent2(ct_dataset, ct_sample, sampler_stat = sampler_stat, sampler_dyn = sampler_dyn,
                                           num_wait=num_wait, gt_sample=gt_sample, default_lr=learning_rate,
                                           data_loss_func=data_loss_func)
    trainer = get_trainer(reconstructor, iterations, num_frames, logger, callbacks)
    if reconstruct:
        run_trainer(trainer, reconstructor)
    return trainer, reconstructor
