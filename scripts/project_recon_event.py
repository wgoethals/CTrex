import os
import math
import numpy as np
import torch
import itertools
import random

# Import internal modules
from dyrect.shape_models import EventVolumeArray
from dyrect.projectors import EventCTSimulation
from ctrex.utils import datasets as dl, filetools as ft, ct_setup as cs
from ctrex.optimization import lossFunctions as lf, samplers
from ctrex.optimization.reconstruction import get_logger
from dyrect import reconstruction as cr, visualize_results as vr, templates

# Dataset file definitions
project_dir = r'C:\cwd\project_recon_event'
phantom_volume0_file = os.path.join(project_dir, 'phantom_0')
phantom_volume1_file = os.path.join(project_dir, 'phantom_1')
phantom_time_step_file = os.path.join(project_dir, 'step times 01')
projections_file = os.path.join(project_dir, 'projections.tif')

# Load ground truth phantom files
binning = 4
num_projections = int(4446 / binning)  # 4446
# device = torch.device("cuda:0")
device = torch.device("cpu")
projection_times = torch.arange(0, num_projections, device = device)
height, width = int(math.ceil(1501 / binning)), int(math.ceil(989 / binning))

sino_params = {
    'width': width,
    'height': height,
    'angles': np.linspace(0., 360. * 3, num_projections, endpoint=False, dtype=np.float32),
    'dimension':3,
    'centre_of_rotation': width / 2,
    'sample_rate':1,
    'skew': 0,
    'tilt': 0.0,
    'clockwise': -1,
    'sod': 40.03,
    'sdd': 598.894,
    'vertical_centre': height / 2,
    'horizontal_centre': width / 2,
    'binning': binning,  # doesn't do anything, just for log
    'pixel_size': 0.0748 * binning
}

redo_projections = False
load_ground_truth = True
if redo_projections or load_ground_truth:
    time_step_files = ft.filelist(phantom_time_step_file, fmt ='phantom_%s.tif')
    # im, description = ft.load_tiff(time_step_files[0])
    im, description = ft.load_tiff(time_step_files[830])
    slope, offset = ft.split_description(description)
    # phantom_time_step = np.tile(im[np.newaxis], (1500, 1, 1))
    phantom_time_step = np.concatenate([offset + slope * ft.load_tiff(f)[0][np.newaxis] for f in time_step_files], axis = 0)
    phantom_time_step = lf.rebin_int(phantom_time_step, (binning,)*3)
    phantom_time_step /= binning / 4  # since number of projections is reduced due to binning
    # phantom_volume0 = (0 * phantom_time_step).astype(np.float32)
    # phantom_volume1 = (1 + 0 * phantom_time_step).astype(np.float32)
    # phantom_volume1[np.abs(phantom_time_step - 700) < 1] = 0
    phantom_volume0 = np.concatenate([ft.load_and_scale_tiff(f)[0][np.newaxis]
                                      for f in ft.filelist(phantom_volume0_file, fmt = 'scan_%s.tif')], axis = 0)
    phantom_volume1 = np.concatenate([ft.load_and_scale_tiff(f)[0][np.newaxis]
                                      for f in ft.filelist(phantom_volume1_file, fmt ='scan_%s.tif')], axis = 0)
    phantom_volume0 = lf.rebin_int(phantom_volume0, (binning,)*3)
    phantom_volume1 = lf.rebin_int(phantom_volume1, (binning,)*3)
    height, width = phantom_volume0.shape[:2]

    ct_sample_proj = cs.CTSimulation(device, sino_params)
    templates.add_event_volume_projector(ct_sample_proj, voxel_scale=1)
    ct_sample_proj.event_volume.time_step_max = num_projections
    ct_sample_proj.event_volume.init_close((phantom_volume0, phantom_volume1, phantom_time_step),
                                                                  sigs = (0,0,0))
else:
    ct_sample_proj = None

if redo_projections:
    # No_grad, or the reconstructor would try to optimize the input of sinogram_gt too, causing some bug
    projections = np.zeros((height, num_projections, width), dtype = np.float32)
    batch_size = 100
    for subset in range(0, num_projections, batch_size):
        print(subset)
        with torch.no_grad():
            projection_indices = range(subset, min(subset + batch_size, num_projections))
            sinogram_gt = torch.zeros((height, len(projection_indices), width), device = device, dtype = torch.float32)
            sinogram_gt = ct_sample_proj(sinogram_gt, projection_indices)
        projections[:, subset: subset + batch_size] = torch.exp(-sinogram_gt).detach().cpu().numpy()  # type: np.array
    # Clear some GPU memory
    sinogram_gt = sinogram_gt.to(device)
    projections = np.swapaxes(projections, 0, 1)
    ft.write_tiff(projections_file, projections, (0,1), np.uint8)
    # sinogram_gt_dataset = dl.CTDatasetInMemory(sino_params, projection_times, sinogram_gt)
# else:
mem_projections = num_projections // 3
sinogram_gt_dataset = dl.CTDatasetOnFile(projections_file, projection_times.cpu(),
                                         device, mem_projections, None, None, None)
pass

# Do a range of CT reconstructions with different hparams
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

hparams_lists = dict(learning_rate_t01 = [0, 0.5, 0.8][-1:],
                     learning_rate_mu = [0, 0.2, 0.5, 0.8][-1:],
                     subset_size = [20, 40, 80, 371][2:],
                     step_contrast_weight = [0, 1e-2][:1],
                     spatial_tv_weight = [0, 1e-2][:1],
                     step_tv_weight = [0, 1e-2][1:],
                     weighted_step_tv_weight = [0, 1e-1][:1],
                     iterations = [1, 3, 5][-1:],
                     num_wait = [0, 1][1:],
                     opt = [torch.optim.Adam, torch.optim.SGD][1:],
                     voxel_cost = [EventCTSimulation.SUM_SQUARED_DIFFERENCES,
                                   EventCTSimulation.SUM_VARIANCE][:1]
                     )

def product_dict(**kwargs):
    keys = kwargs.keys()
    for instance in itertools.product(*kwargs.values()):
        yield dict(zip(keys, instance))
hparams_dicts = list(product_dict(**hparams_lists))
hparams_dicts = random.sample(hparams_dicts, len(hparams_dicts))  # shuffle
num_tests = 999

# Test how a static reconstruction performs as a benchmark
# ct_sample_recon = cs.CTSimulation(device, sino_params)
# set_static_matrix_projector(ct_sample_recon, 1, vol_limits = (0, 3))
# ct_sample_recon.trajectory.learning_rates = 0
# ct_sample_recon.static_matrix.learning_rates = {'attenuations': 0.8}
# logger = get_logger(sinogram_gt_dataset)
# visualizer = VisualizeResults(sinogram_gt_dataset, 'recon_geometry')
# sampler = samplers.OrderedSubsetSampler(range(sinogram_gt_dataset.num_projections), subset_size=20)
# reconstructor = cr.CTReconstruction(sinogram_gt_dataset, ct_sample_recon, sampler,
#                                          data_loss_func = lf.MSEloss,
#                                          # data_loss_func = lf.mse_nan,
#                                          gt_sample=ct_sample_proj)
# trainer = cr.get_trainer(reconstructor, 3, reconstructor.total_steps(3),
#                          logger,(visualizer,))
# cr.run_trainer(trainer, reconstructor)


for hi, hparams in enumerate(hparams_dicts):
    if hi >= num_tests:
        break
    print(hparams)

    ct_sample_recon = cs.CTSimulation(device, sino_params)
    templates.add_event_volume_projector(ct_sample_recon, 1, vol_limits = (0, 3))
    event_volume = ct_sample_recon.event_volume  # type: EventVolumeArray
    event_volume.step_contrast_weight = hparams['step_contrast_weight']
    event_volume.spatial_tv_weight = hparams['spatial_tv_weight']
    event_volume.step_tv_weight = hparams['step_tv_weight']
    event_volume.weighted_step_tv_weight = hparams['weighted_step_tv_weight']
    event_volume.learning_rates = {'time_step_01': hparams['learning_rate_t01'],
                                                   'attenuations_0': hparams['learning_rate_mu'],
                                                   'attenuations_1': hparams['learning_rate_mu']}
    # if True, mimic a situation where attenuations are already in a good shape, but transition time is not
    # if ct_sample_proj is not None:
    #     ct_sample_recon.event_volume.init_close((event_volume.scale_parameter(ct_sample_proj.event_volume, 'attenuations_0'),
    #                                              event_volume.scale_parameter(ct_sample_proj.event_volume, 'attenuations_1'),
    #                                              event_volume.time_step_01), [0,0,0])
    ct_sample_recon.trajectory.learning_rates = 0
    ct_sample_recon.projectors.event_projector.voxel_cost = hparams['voxel_cost']

    logger = get_logger(sinogram_gt_dataset)
    visualizer = vr.VisualizeResultsEvent(sinogram_gt_dataset, 'recon_geometry')
    sampler = samplers.OrderedSubsetSampler(range(sinogram_gt_dataset.num_projections), subset_size=hparams['subset_size'])
    reconstructor = cr.CTReconstructionEvent2(sinogram_gt_dataset, ct_sample_recon, sampler,
                                              data_loss_func = torch.nn.MSELoss(reduction = 'sum'),
                                              gt_sample=ct_sample_proj,
                                              num_wait=hparams['num_wait'],
                                              opt = hparams['opt'])
    trainer = cr.get_trainer(reconstructor, hparams['iterations'], reconstructor.total_steps(), logger,(visualizer,))
    cr.run_trainer(trainer, reconstructor)
    print('done')
