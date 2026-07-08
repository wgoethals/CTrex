"""
Convenience methods to get CT simulators with some default settings

"""

from ctrex.utils.templates import *
from monstroCT.static_projectors import SIRTLargeCTSimulation

def set_large_static_matrix_projector(ct_simulation: cs.CTSimulation, voxel_scale = 1, roi = None,
                                vol_limits = None, num_components = 1) -> None:
    vol_shape = ct_simulation.trajectory.volume.vol_shape
    voi, voi_shape, voi_centre = ct_simulation.trajectory.roi_to_voi(roi)
    voi_shape = (int(voi_shape[0] // voxel_scale), int(voi_shape[1] // voxel_scale), int(voi_shape[2] // voxel_scale))


    device = ct_simulation.device
    pore_mask = PoreMaskPlain(vol_shape, device, voi = voi)
    component_volume = SampleComponent(
        tm.StaticTrack(2, device, vol_shape, learning_rate = 0,
                       bounds = [0] * 6,
                       # bounds = [half_size for dim in range(3) for half_size in (vol_shape[2-dim] / 2,)*2],
                       pore_mask = pore_mask, loss_weight=0, mask_confines=False),
        sm.VolumeArray(3, device, voi_shape, voxel_scale, attenuation_range=vol_limits,
                       learning_rate=0.6),
    )
    sample_projectors = SequentialCTModule(collections.OrderedDict(
        [('static_projector', SIRTLargeCTSimulation(component_volume, sampling_rate=1)),
         ]))

    ct_simulation.set_projectors(sample_projectors)  # Sets trajectory of components
    ct_simulation.add_shortcut('static_matrix', lambda: ct_simulation.projectors.static_projector.sample_component.shape_model)
    component_volume.init_component(num_components)  # 1 volume
    with torch.no_grad():
        # component_volume.track_model.control_points.data = roi_centre.unsqueeze(0).unsqueeze(0)
        component_volume.track_model.control_points.data = voi_centre.unsqueeze(0).unsqueeze(0)