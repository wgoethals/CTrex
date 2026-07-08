import torch

from ctrex.utils.datasets import CTDataset
from ctrex.sample_description import track_models as tm, shape_models as sm
from ctrex.utils.trajectories import Detector, Volume, Trajectory
from ctrex.projectors import CTModule, SequentialCTModule, CTEffects
from ctrex.optimization.torchtools import OptimModule


class CTSample:
    def __init__(self, device: torch.device):
        self.device = device

    def _setup_trajectory(self, sino_params, detector = None):
        detector = detector or Detector(**sino_params)  # type: Detector  # in CTScan
        self.trajectory = Trajectory(detector, device = self.device)  # type: Trajectory
        self.trajectory.set_params(sino_params)
        pass

    @property
    def detector_roi(self):
        return self.trajectory.detector.roi

    @detector_roi.setter
    def detector_roi(self, roi):
        self.trajectory.detector.roi = roi


class CTSimulation(CTSample, OptimModule):
    """ Context for CTSimulationModules: sino_params for common trajectory, volume extent, aggregation functions"""
    
    def __init__(self, device, sino_params, projectors = None):
        OptimModule.__init__(self)  # init first to assign modules like Trajectory
        CTSample.__init__(self, device)
        self._setup_trajectory(sino_params)
        if projectors is None:
            self.projectors = SequentialCTModule(CTEffects())  # Placeholder
        else:
            self.set_projectors(projectors)

        self._shortcuts = {}  # avoid verbose parameters after creation of a modular CT Simulation sequence

    def add_shortcut(self, name, path_fn):
        self._shortcuts[name] = path_fn

    def __getattr__(self, name):
        if '_shortcuts' in self.__dict__:
            shortcuts = object.__getattribute__(self, "_shortcuts")
        else:
            return super().__getattr__(name)
        if name in shortcuts:
            shortcut = shortcuts[name]
            return shortcut
        else:
            return super().__getattr__(name)

    def getattr(self, name):  # avoid this and use getattr(obj, name)
        return getattr(self, name)

    @property
    def num_components(self):
        return len(list(self.projectors))

    def set_projectors(self, projectors: SequentialCTModule):
        self.projectors = projectors
        self.projectors.set_ct_trajectory(self.trajectory)

    def add_projector(self, name, projector):
        self.projectors.add_module(name, projector)
        projector.set_ct_trajectory(self.trajectory)
        self.add_shortcut(name, projector.sample_component.shape_model)

    def forward(self, sinogram: torch.Tensor, sampled_projections = slice(None)):
        sampled_projections = self.trajectory.projection_indices(sampled_projections)
        views = self.trajectory.calc_trajectory(sampled_projections)
        sinogram = self.projectors(sinogram, views, sampled_projections)
        return sinogram

    def empty_sinogram(self, sino_type: type(CTDataset), roi = None, **kwargs):
        roi = roi or self.detector_roi
        empty_sinogram = self.projectors[0].empty_sinogram(self.trajectory.sino_params, sino_type=sino_type,
                                                           roi=roi, **kwargs)
        return empty_sinogram

    def init_components(self, num_particles, init_mode_tracks = tm.init_random, init_mode_shapes = sm.init_random):
        num_particles = num_particles if isinstance(num_particles, list) else [num_particles] * len(self.projectors)
        for num_p, projector in zip(num_particles, self.projectors):  # type: (int, CTModule)
            projector.init_component(num_p, init_mode_tracks, init_mode_shapes)
                    
    def init_close(self, truth_ct_sample, sigs_tracks, sigs_shapes):
        assert type(truth_ct_sample) is CTSimulation
        for ci, (own_component, other_component) in enumerate(zip(self.projectors, truth_ct_sample.projectors)):
            try:
                own_component.init_close(other_component, sigs_tracks[ci], sigs_shapes[ci])
            except AttributeError:
                pass
            
    def copy(self):
        sino_params = self.trajectory.sino_params
        ct_sample_new = CTSimulation(self.device, sino_params, self.projectors.copy())
        return ct_sample_new

    def extent(self, sampled_projections):
        extents = []
        for projector in self.projectors:  # type: CTModule
            sample_component = projector.sample_component
            if (sample_component is None
                    or type(sample_component.shape_model) is sm.SphereShape
                    or sample_component.num_particles is None):
                continue
            centers_time = projector.centers_time(sampled_projections)
            extents.append(sample_component.shape_model.extent(centers_time, self.trajectory.voxel_size))
        if len(extents) == 0:
            return torch.zeros_like(self.trajectory.volume.vol_center), self.trajectory.volume.vol_center * 2
        extent_min = torch.amin(torch.stack([extent[0] for extent in extents], dim = 0), dim = 0)
        extent_max = torch.amax(torch.stack([extent[1] for extent in extents], dim = 0), dim = 0)
        extent_min = torch.clamp(extent_min, 0, None)
        volume = self.trajectory.volume  # type: Volume
        extent_max = torch.clamp(torch.minimum(extent_max, volume.vol_centre * 2), 0, None)
        return extent_min, extent_max

    def clamp_params(self):
        for projector in self.projectors:
            if not hasattr(projector, 'sample_component') or projector.sample_component is None:
                continue
            if projector.sample_component.num_particles is not None and projector.sample_component.num_particles > 0:
                projector.track_model.clamp_params()
                projector.shape_model.clamp_params()

    def small_state_dict(self, numel = 10000, ignore_words = ('ct_trajectory',)):
        return super().small_state_dict(numel, ignore_words)
    
    def requires_grad_(self, requires_grad = False):
        for component in self.projectors:
            component.requires_grad_(requires_grad)

    def sample_attenuations(self, voxel_coordinates, sampled_projections):
        attenuations = None
        limits = [0,1]
        shape_params = {}
        for projector in self.projectors:  # type: CTModule
            sample_component = projector.sample_component
            if sample_component is None or sample_component.num_particles is None or sample_component.num_particles < 1:
                continue
            centers_time = projector.centers_time(sampled_projections)  # shape: (num_particles, num_projections, 3:xyz)
            try:
                shape_attenuations, sampled_shape_params = projector.shape_model.sample_attenuation(
                    voxel_coordinates, centers_time, self.trajectory.voxel_size, sampled_projections)
                shape_params.update(sampled_shape_params)
                shape_attenuations = shape_attenuations.sum(-2)  # sum over components, shape (Nz, Ny, Nx, N_components = 1, N_proj)
                limits[0] = min(limits[0], projector.shape_model.attenuation_min)
                limits[1] = max(limits[1], projector.shape_model.attenuation_max)
            except NotImplementedError:
                shape_attenuations = voxel_coordinates[...,0:1] * 0.  # dtype float
            if attenuations is None:
                attenuations = shape_attenuations
            else:
                attenuations += shape_attenuations
        return attenuations, shape_params, limits


class CTScan(CTSample):
    def __init__(self, ct_dataset: CTDataset, sino_params):
        super().__init__(ct_dataset.device)
        sino_params['num_projections'] = ct_dataset.num_projections
        self._setup_trajectory(sino_params, ct_dataset)
