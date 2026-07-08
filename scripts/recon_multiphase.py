# %%
# import external packages
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import copy

# Import internal packages
import ctrex
from ctrex.utils import datasets as dl, filetools as ft, ct_setup as cs, analyse_proj, analyse_rec_dynamics as ard
from ctrex.optimization import lossFunctions as lf
from dyrect.shape_models import EventVolumeArray
from dyrect import templates
# %%
# run 0 = no initialization, reconstruct volume
run = 0
voxel_scale = 1
num_rotations = 100

# Dataset file definitions
scan_folder = r'C:\cwd\scan_folder'
ref_folder = r'C:\cwd\scan_folder\reference_projections'

scan_name = os.path.basename(scan_folder)
scan_fmt = 'proj_%s.tif'

# Define the acquired CT dataset
sinogram = dl.CTDatasetOnDisk((scan_folder, scan_fmt), slice(0, None, 1), torch.device('cpu'),
                              mem_projections=0,
                              flat_field = ft.load_tiff(os.path.join(scan_folder, 'io000000.tif'))[0],
                              dark_field = ft.load_tiff(os.path.join(scan_folder, 'di000000.tif'))[0],
                              roi = None, fixed_memory=0)
sino_params = {
    'last_angle': 360 * (num_rotations - 1) / 99132 * sinogram.num_projections,
    'dimension':3,
    'centre_of_rotation':325.2,
    'sample_rate':1,
    'skew': 0,
    'tilt': 0.0,
    'clockwise': -1,
    'sod': 23.041386,
    'sdd': 365.701965,
    'vertical_centre': 360,  # detector height / 2
    'horizontal_centre': 328.465,
    'binning': 1,
    'pixel_size': 0.2
}
ct_sample_scan = cs.CTScan(sinogram, sino_params)  # computes trajectory with initialized sino_params

device = torch.device("cpu")
print(torch.version.__version__)
print("device =", device, type(device))
print(ct_sample_scan.trajectory.proj_per_rot)
# %%
# %%script false --no-raise-error
# static reconstruction
# preprocessing.create_reference_projections_dataset(sinogram, ct_sample_scan.trajectory.proj_per_rot, ref_folder, scan_fmt, np.mean)
# intensities = preprocessing.monitor_intensities_time(sinogram, ct_sample_scan.trajectory.proj_per_rot)
# plt.plot(intensities)
# plt.show()
# %%
sinogram_ref = dl.CTDatasetOnDisk((ref_folder, scan_fmt), slice(0, None, 1), torch.device('cpu'),
                                  mem_projections=10, roi = None, fixed_memory=0)
ct_sample_scan_ref = cs.CTScan(sinogram_ref, ct_sample_scan.trajectory.sino_params)
sino_params_ref = ct_sample_scan_ref.trajectory.sino_params
ct_sample_recon = cs.CTSimulation(device, sino_params_ref)
ct_sample_recon.trajectory.learning_rates = 0
ct_sample_recon.trajectory.learning_rates = {'centre_of_rotation':0.1, 'tilt':0.1}
templates.add_flow_cell_projector(ct_sample_recon, device = torch.device('cuda'))

# Flow cell reconstruction
# templates.reconstruct_dataset(sinogram_ref, ct_sample_recon, 'recon_static', 0.1, 1, (),
#                               num_frames = 150, learning_rate=0.8, data_loss_func=lf.Mask_Loss(roi_vu=(slice(None), slice(70, 590))))
print(ct_sample_recon.flow_cell.shape_params)
print(ct_sample_recon.projectors.flow_cell.sample_component.track_model.control_points)
with torch.no_grad():
    ct_sample_recon.flow_cell.attenuations.copy_(torch.tensor([[0.0000, 0.0000, 1.6639]], requires_grad=True))
    ct_sample_recon.flow_cell.dx_top.copy_(1.9019)
    ct_sample_recon.flow_cell.dy_top.copy_(3.2130)
    # ct_sample_recon.projectors.flow_cell.sample_component.track_model.control_points.copy_()
#%%
# static reference reconstruction
ct_sample_recon.flow_cell.learning_rates = 0
ct_sample_recon.flow_cell.set_requires_grad(False)
templates.add_static_matrix_projector(ct_sample_recon, 1, vol_limits = (0, 3))
ct_sample_recon.static_matrix.total_variation_weight = 1e-4
recon_kwargs = {'iterations': 1, 'subset_size': 10, 'callbacks': (), 'num_frames': 150, 'learning_rate': 0.8}
# templates.reconstruct_dataset(sinogram_ref, ct_sample_recon, 'recon_static', **recon_kwargs)
# init_volume = ct_sample_recon.static_matrix.attenuations.copy()
#%%
# series of static reconstructions
proj_per_rot = ct_sample_recon.trajectory.proj_per_rot.item()
init_sample = copy.deepcopy(ct_sample_recon)
ct_sample_recon.trajectory.num_projections = sinogram.num_projections
ct_sample_recon.trajectory.proj_per_rot = proj_per_rot
init_volume, limits = ft.load_and_scale_tiff(os.path.join(ref_folder, r"recon_static_reference_projections_16_0000_0656.tif"))
with torch.no_grad():
    init_sample.static_matrix.attenuations.copy_(torch.tensor(init_volume))
recon_kwargs['iterations'] = 1
recon_kwargs['learning_rate'] = 1e-1
ct_sample_recon.trajectory.learning_rates = 0
ct_sample_recon.trajectory.set_requires_grad(False)
# templates.reconstruct_dynamic_dataset(sinogram, ct_sample_recon, 'recon_time', init_sample,
#                                       None, None, **recon_kwargs)
del ct_sample_recon
# fit a step function to each voxel in the reconstructed series and use that as a ground truth reference for DYRECT
vol_series = ard.VolumeSeries(scan_folder,'recon_time_%s.tif')
# ard.fit_steps(vol_series, thresh = 95)
#%%
# dynamic reconstruction of events
selected_projections = int(proj_per_rot * len(vol_series))
ct_sample_recon_event = cs.CTSimulation(device, ct_sample_scan.trajectory.sino_params)
templates.add_event_volume_projector(ct_sample_recon_event, 1, vol_limits = (0, 3))
templates.add_flow_cell_projector(ct_sample_recon_event, device = torch.device('cuda'))
with torch.no_grad():
    ct_sample_recon_event.flow_cell.attenuations.copy_(torch.tensor([[0.0000, 0.0000, 1.6639]], requires_grad=True))
    ct_sample_recon_event.flow_cell.dx_top.copy_(1.9019)
    ct_sample_recon_event.flow_cell.dy_top.copy_(3.2130)
event_volume = ct_sample_recon_event.event_volume  # type: EventVolumeArray

gt_sample = copy.deepcopy(ct_sample_recon_event)
with torch.no_grad():
    gt_sample.event_volume.init_close(
        (ft.load_and_scale_tiff(os.path.join(scan_folder, 'pwc_recon_time_mu0.tif'))[0],
         ft.load_and_scale_tiff(os.path.join(scan_folder, 'pwc_recon_time_mu1.tif'))[0],
         ft.load_and_scale_tiff(os.path.join(scan_folder, 'pwc_recon_time_t01.tif'))[0] * proj_per_rot),
        [0,0,0])

ct_sample_recon_event.flow_cell.learning_rates = 0  # don't update this
ct_sample_recon_event.flow_cell.set_requires_grad(False)
ct_sample_recon_event.trajectory.learning_rates = 0
ct_sample_recon_event.trajectory.set_requires_grad(False)
ct_sample_recon_event.event_volume.init_close((init_volume, init_volume, init_volume * 0 + selected_projections / 2),
                                              [0,0,0])  # keep time_step_01 at half the scan time
# ct_sample_recon_event.event_volume.spatial_tv_weight = 1e-4
ct_sample_recon_event.event_volume.step_tv_weight = 1e-2
templates.reconstruct_dataset_events(sinogram, ct_sample_recon_event, 'recon_dynamic', 1,
                                     subset_size_stat= 40, subset_size_dyn=200, callbacks = (), num_wait=2 / len(vol_series),
                                     num_frames = 2000, learning_rate=0.8, gt_sample=gt_sample,
                                     projection_indices=range(selected_projections))
# %%
import importlib
importlib.reload(ctrex)
importlib.reload(ard)
importlib.reload(templates)
importlib.reload(dl)
importlib.reload(templates.sm)