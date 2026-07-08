from ctrex.optimization.reconstruction import *


class CTReconstructionEvent(CTReconstruction):
    def __init__(self, sinogram: CTDataset, ct_sample: cs.CTSimulation, sampler: SinogramSampler,
                 gt_sample=None, default_lr=0.54321, data_loss_func=torch.nn.MSELoss(reduction = 'sum'), num_wait = 0.2,
                 opt = torch.optim.Adam):
        super(CTReconstructionEvent, self).__init__(sinogram, ct_sample, sampler, gt_sample,
                                                    default_lr, data_loss_func)
        self.num_wait = num_wait
        self.num_optimizers = 2
        self.opt = opt

    def configure_optimizers(self):
        param_groups = self.ct_sample.params_to_optimize(
            default_lr=self.default_lr
        )
        param_groups = [param_group for param_group in param_groups
                        if not param_group['params'][0] is self.ct_sample.event_volume.time_step_01]
        optimizer = self.opt(param_groups) if param_groups else None

        param_groups2 = [dict(params = [self.ct_sample.event_volume.time_step_01],
                              lr = self.ct_sample.event_volume.learning_rates.get('time_step_01', self.default_lr),
                              module_name = self.ct_sample.event_volume._get_name(),
                              name = 'time_step_01')]
        optimizer2 = torch.optim.SGD(param_groups2) if param_groups2 else None

        optimizers = [optimizer, optimizer2]
        optimizers = [opt for opt in optimizers if opt is not None]

        return optimizers


    def on_fit_start(self):
        super().on_fit_start()
        self.ct_sample.event_volume.time_step_01.requires_grad_(False)
        self.hparams.update(dict(num_wait=self.num_wait,
                                 opt = self.opt.__name__),
                                 voxel_cost = self.ct_sample.projectors.event_volume.voxel_cost)

    def on_train_batch_start(self, batch, batch_idx):
        super().on_train_batch_start(batch, batch_idx)
        # Todo: batch_idx does not go above num_subsets - 1
        if batch_idx == int(min(self.num_wait * self.sampler_stat.num_subsets, self.sampler.num_subsets - 1)):
            self.ct_sample.event_volume.time_step_01.requires_grad_(True)


class CTReconstructionEvent2(CTReconstructionEvent):
    def __init__(self, sinogram: CTDataset, ct_sample: cs.CTSimulation, sampler: SinogramSampler,
                 gt_sample=None, default_lr=0.54321, data_loss_func=torch.nn.MSELoss(reduction = 'sum'), num_wait = 0.2,
                 opt = torch.optim.Adam):
        super().__init__(sinogram, ct_sample, sampler, gt_sample, default_lr, data_loss_func, num_wait, opt)
        self.sampler_stat = samplers.OrderedSubsetSampler(range(self.sampler.num_projections), subset_size=8)
        self.sampler_dyn = self.sampler
        self.sampler = self.sampler_stat

    def on_train_batch_start(self, batch, batch_idx):
        super().on_train_batch_start(batch, batch_idx)
        if batch_idx == int(min(self.num_wait * self.sampler_stat.num_subsets, self.sampler.num_subsets - 1)):
            print('\nswitching sampling strategy and optimizing t01')
            self.ct_sample.event_volume.time_step_01.requires_grad_(True)
            self.sampler = self.sampler_dyn

    def total_steps(self):
        steps_stat = int(self.num_wait * self.sampler_stat.num_subsets)
        steps_dyn = int((self.iterations - self.num_wait) * self.sampler_dyn.num_subsets)
        return steps_stat + steps_dyn

    def on_fit_start(self):
        super().on_fit_start()
        self.hparams.update(dict(subset_size_dyn=self.sampler_dyn.subset_size,))