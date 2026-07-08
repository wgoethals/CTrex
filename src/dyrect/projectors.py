from ctrex.projectors.static_projectors import ProjectorTypeKernel, BackProjectorTypeKernel
from ctrex.projectors.static_projectors import *
from monstroCT.static_projectors import RayTraceChunkedProjector, SIRTLargeProjector, Chunk, create_chunks

base_projector_path = projector_path  # from ctrex projectors
projector_path = os.path.dirname(__file__)  # dyrect

class EventProjectorKernel(ProjectorTypeKernel):
    module_options = ProjectorTypeKernel.module_options + (f'-I {projector_path}',)

    def __init__(self, kernel_path=os.path.join(projector_path, "event_projection.cu")):
        super().__init__('event_projection', kernel_path)

class EventBackprojectorKernel(BackProjectorTypeKernel):
    module_options = ProjectorTypeKernel.module_options + (f'-I {projector_path}',)

    def __init__(self, kernel_path=os.path.join(projector_path, "event_backprojection_scale_full.cu")):
        super().__init__('event_backprojection', kernel_path)


class EventProjector(SIRTProjector):
    # noinspection PyMethodOverriding
    @staticmethod
    def forward(ctx, cuda_kernels: (EventProjectorKernel, EventBackprojectorKernel, RayweightingKernel, VoxelweightingKernel),
                sinogram: torch.Tensor, centers_time, volume0, volume1, time_step, voxel_scale,
                sampled_projections, trajectory, views, sampling_rate, relaxation, voxel_cost):
        projector = cuda_kernels[0]  # type: EventProjectorKernel
        device = sinogram.device
        sinogram_cp = cp.from_dlpack(dlpack.to_dlpack(sinogram.ravel().to('cuda')))  # Todo: check if contiguous sinogram is needed
        volume0, volume1, time_step = volume0.squeeze(0), volume1.squeeze(0), time_step.squeeze(0)
        centers_time = cp.asarray(centers_time.detach())

        ctx.save_for_backward(volume0, volume1, time_step, views, sampled_projections)
        ctx.centers_time = centers_time
        ctx.voxel_scale = voxel_scale
        ctx.voxel_cost = voxel_cost
        ctx.trajectory = trajectory
        ctx.sampling_rate = sampling_rate
        ctx.relaxation = relaxation
        ctx.cuda_kernels = cuda_kernels
        ctx.views_360 = cp.float32(trajectory.proj_per_rot.cpu())

        volume0_cp = cp.from_dlpack(dlpack.to_dlpack(volume0.detach().to('cuda')))
        volume1_cp = cp.from_dlpack(dlpack.to_dlpack(volume1.detach().to('cuda')))
        time_step_cp = cp.from_dlpack(dlpack.to_dlpack(time_step.detach().to('cuda')))

        args_fp = RayTraceProjector.args_fp(ctx, volume0_cp, sinogram, centers_time,
                                            sampled_projections, voxel_scale, trajectory, views, sampling_rate)

        # Run ray tracing
        vol0_tex = projector.create_texture(volume0_cp)
        vol1_tex = projector.create_texture(volume1_cp)
        time_step_tex = projector.create_texture(time_step_cp)
        projector(sinogram.shape, vol0_tex.ptr, vol1_tex.ptr, time_step_tex.ptr, sinogram_cp, *args_fp)  # updates sinogram

        # Convert to torch.Tensor
        sinogram = dlpack.from_dlpack(sinogram_cp).reshape(sinogram.shape).to(device)
        return sinogram

    @staticmethod
    def backward(ctx, *grad_output: torch.Tensor):
        projector, backprojector, ray_weighting, voxel_weighting = ctx.cuda_kernels

        relaxation = float(ctx.relaxation)
        relaxation = 1 if relaxation == 0 else relaxation
        grad_sino = relaxation * grad_output[0]
        sino_shape = grad_sino.shape
        volume0, volume1, time_step, views, projection_indices = ctx.saved_tensors
        volume0_cp = cp.from_dlpack(dlpack.to_dlpack(volume0.detach().to('cuda')))
        volume1_cp = cp.from_dlpack(dlpack.to_dlpack(volume1.detach().to('cuda')))
        time_step_cp = cp.from_dlpack(dlpack.to_dlpack(time_step.detach().to('cuda')))

        grad_sino_cp = cp.from_dlpack(dlpack.to_dlpack(grad_sino.to(torch.float32)))  # dtype: cp.float32
        grad_volume0_cp = cp.zeros_like(volume0_cp)
        grad_volume1_cp = cp.zeros_like(volume1_cp)
        grad_time_step_cp = cp.zeros_like(time_step_cp)

        # Apply the SIRT-style preconditioning if loss is L2 loss:
        args_fp = RayTraceProjector.args_fp(ctx, ctx.trajectory.volume, grad_sino_cp, ctx.centers_time, projection_indices,
                                            ctx.voxel_scale, ctx.trajectory, views, ctx.sampling_rate)
        ray_weighting(grad_sino.shape, grad_sino_cp, *ctx.args_fp)  # R (Ax - y)

        # Backproject and weight voxels
        args_bp = RayTraceProjector.args_bp(ctx, volume0, grad_sino, ctx.centers_time, projection_indices, views)
        args_bp = args_bp + (cp.uint32(ctx.voxel_cost),)
        residual_tex = backprojector.create_texture(grad_sino_cp)
        backprojector(volume0_cp.shape, residual_tex.ptr, grad_volume0_cp, grad_volume1_cp, grad_time_step_cp, volume0_cp, volume1_cp, time_step_cp,
                      *args_bp)  # C A^T R (Ax - y)

        # Convert to torch.Tensor
        grad_volume0 = dlpack.from_dlpack(grad_volume0_cp).unsqueeze(0)
        grad_volume1 = dlpack.from_dlpack(grad_volume1_cp).unsqueeze(0)
        grad_time_step = dlpack.from_dlpack(grad_time_step_cp).unsqueeze(0)
        grad_volume0 = (grad_volume0 / relaxation).to(torch.float32)
        grad_volume1 = (grad_volume1 / relaxation).to(torch.float32)
        grad_event_volume = (grad_volume0, grad_volume1, grad_time_step)

        # Numerical geometry gradient
        volume0_tex = projector.create_texture(volume0_cp)
        volume1_tex = projector.create_texture(volume1_cp)
        time_step_tex = projector.create_texture(time_step_cp)
        grad_views = RayTraceProjector.numeric_geom_gradient(
            projector, grad_sino_cp, ctx.views_requires_grad, grad_output[0].device,
            (volume0_tex.ptr, volume1_tex.ptr, time_step_tex.ptr), sino_shape,
            args_fp, eps = 1e-3, bounds = 1)

        return None, None, None, *grad_event_volume, None, None, None, grad_views, None, None, None

class EventLargeProjector(SIRTLargeProjector):
    # noinspection PyMethodOverriding
    @staticmethod
    def forward(ctx, cuda_kernels: (EventProjectorKernel, EventBackprojectorKernel, RayweightingKernel, VoxelweightingKernel),
                sinogram: torch.Tensor, centers_time, volume0, volume1, time_step, voxel_scale,
                sampled_projections, trajectory, views, sampling_rate, relaxation, voxel_cost):
        projector = cuda_kernels[0]  # type: EventProjectorKernel
        device = sinogram.device
        sinogram_cp = cp.from_dlpack(dlpack.to_dlpack(sinogram.ravel().to('cuda')))  # Todo: check if contiguous sinogram is needed
        volume0, volume1, time_step = volume0.squeeze(0), volume1.squeeze(0), time_step.squeeze(0)
        centers_time = cp.asarray(centers_time.detach())

        ctx.save_for_backward(volume0, volume1, time_step, views, sampled_projections)
        ctx.centers_time = centers_time
        ctx.voxel_scale = voxel_scale
        ctx.voxel_cost = voxel_cost
        ctx.trajectory = trajectory
        ctx.sampling_rate = sampling_rate
        ctx.relaxation = relaxation
        ctx.cuda_kernels = cuda_kernels
        ctx.views_360 = cp.float32(trajectory.proj_per_rot.cpu())

        chunks = create_chunks(volume0.shape[0], 2, 5)
        for ci, chunk in enumerate(chunks):  # type: Chunk
            # Create all GPU chunks
            volume0_cp = cp.from_dlpack(dlpack.to_dlpack(volume0[chunk.slice].detach().to('cuda')))
            volume1_cp = cp.from_dlpack(dlpack.to_dlpack(volume1[chunk.slice].detach().to('cuda')))
            time_step_cp = cp.from_dlpack(dlpack.to_dlpack(time_step[chunk.slice].detach().to('cuda')))

            chunk_centres = centers_time + cp.array([0,0, chunk.shift], cp.float32)
            args_fp = RayTraceProjector.args_fp(ctx, volume0_cp, sinogram, chunk_centres,
                                                sampled_projections, voxel_scale, trajectory, views, sampling_rate,
                                                extend_top=ci == 0, extend_bottom=ci == len(chunks) - 1)

            # Run ray tracing
            vol0_tex = projector.create_texture(volume0_cp)
            vol1_tex = projector.create_texture(volume1_cp)
            time_step_tex = projector.create_texture(time_step_cp)
            projector(sinogram.shape, vol0_tex.ptr, vol1_tex.ptr, time_step_tex.ptr, sinogram_cp, *args_fp)  # updates sinogram
            del volume0_cp, volume1_cp, time_step_cp

        # Convert to torch.Tensor
            sinogram = dlpack.from_dlpack(sinogram_cp).reshape(sinogram.shape).to(device)
        return sinogram

    @staticmethod
    def backward(ctx, *grad_output: torch.Tensor):
        projector, backprojector, ray_weighting, voxel_weighting = ctx.cuda_kernels
        relaxation = float(ctx.relaxation)
        grad_sino = relaxation * grad_output[0]
        sino_shape = grad_sino.shape
        volume0, volume1, time_step, views, projection_indices = ctx.saved_tensors
        device = volume0.device
        grad_volume0 = torch.zeros_like(volume0)
        grad_volume1 = torch.zeros_like(volume1)
        grad_time_step = torch.zeros_like(time_step)
        grad_sino_cp = cp.from_dlpack(dlpack.to_dlpack(grad_sino.to(torch.float32).to('cuda')))

        # Apply the SIRT-style preconditioning if loss is L2 loss, i.e. divide by ray length:
        args_fp = RayTraceProjector.args_fp(ctx, ctx.trajectory.volume, grad_sino_cp, ctx.centers_time, projection_indices,
                                            ctx.voxel_scale, ctx.trajectory, views, ctx.sampling_rate,
                                            extend_top=True, extend_bottom=True)
        ray_weighting(grad_sino.shape, grad_sino_cp, *args_fp)  # R (Ax - y)

        chunks = create_chunks(volume0.shape[0], 20, 5)
        for c in chunks:  # type: Chunk
            # Create all GPU chunks
            grad_volume0_cp = cp.zeros(volume0[c.slice].shape, dtype = cp.float32)
            grad_volume1_cp = cp.zeros(volume1[c.slice].shape, dtype = cp.float32)
            grad_time_step_cp = cp.zeros(time_step[c.slice].shape, dtype = cp.float32)
            volume0_cp = cp.from_dlpack(dlpack.to_dlpack(volume0[c.slice].detach().to('cuda')))
            volume1_cp = cp.from_dlpack(dlpack.to_dlpack(volume1[c.slice].detach().to('cuda')))
            time_step_cp = cp.from_dlpack(dlpack.to_dlpack(time_step[c.slice].detach().to('cuda')))

            chunk_centres = ctx.centers_time + cp.array([0,0, c.shift], cp.float32)
            args_bp = RayTraceProjector.args_bp(ctx, grad_volume0_cp, grad_sino_cp, chunk_centres, projection_indices, views)
            args_bp = args_bp + (cp.uint32(ctx.voxel_cost),)
            residual_tex = backprojector.create_texture(grad_sino_cp)
            backprojector(grad_volume0_cp.shape, residual_tex.ptr, grad_volume0_cp, grad_volume1_cp, grad_time_step_cp,
                          volume0_cp, volume1_cp, time_step_cp, *args_bp)  # C A^T R (Ax - y)

            # Convert to torch.Tensor
            # print(c)
            grad_volume0[c.slice][c.write_slice] = dlpack.from_dlpack(grad_volume0_cp).to(device)[c.write_slice]
            grad_volume1[c.slice][c.write_slice] = dlpack.from_dlpack(grad_volume1_cp).to(device)[c.write_slice]
            grad_time_step[c.slice][c.write_slice] = dlpack.from_dlpack(grad_time_step_cp).to(device)[c.write_slice]
            del grad_volume0_cp, grad_volume1_cp, grad_time_step_cp

        # Convert to torch.Tensor
        grad_volume0 = (grad_volume0 / relaxation).to(torch.float32)
        grad_volume1 = (grad_volume1 / relaxation).to(torch.float32)
        grad_event_volume = (grad_volume0.unsqueeze(0), grad_volume1.unsqueeze(0), grad_time_step.unsqueeze(0))

        # Numerical geometry gradient
        if not ctx.views_requires_grad and not torch.jit.is_tracing():
            grad_views = None
        else:
            grad_views = torch.zeros_like(views)
            for c in chunks:
                volume0_cp = cp.asarray(volume0[c.slice].detach())
                volume1_cp = cp.asarray(volume1[c.slice].detach())
                time_step_cp = cp.asarray(time_step[c.slice].detach())
                volume0_tex = projector.create_texture(volume0_cp)
                volume1_tex = projector.create_texture(volume1_cp)
                time_step_tex = projector.create_texture(time_step_cp)
                chunk_centres = ctx.centers_time + cp.array([0,0, c.shift], cp.float32)
                args_fp = RayTraceProjector.args_fp(ctx, ctx.trajectory.volume, grad_sino_cp, chunk_centres,
                                                    projection_indices, ctx.voxel_scale, ctx.trajectory, views, ctx.sampling_rate)
                grad_views_chunk = RayTraceProjector.numeric_geom_gradient(
                    projector, grad_sino_cp, ctx.views_requires_grad, grad_output[0].device,
                    (volume0_tex.ptr, volume1_tex.ptr, time_step_tex.ptr), sino_shape,
                    args_fp, eps = 1e-3, bounds = 1)
                grad_views += grad_views_chunk

        return None, None, None, *grad_event_volume, None, None, None, grad_views, None, None, None


class EventCTSimulation(SIRTCTSimulation):
    torch_function = EventProjector
    SUM_SQUARED_DIFFERENCES = 'sum of squared differences'
    SUM_VARIANCE = 'sum of variances'

    def __init__(self, sample_component, sampling_rate=1):
        super().__init__(sample_component, sampling_rate)
        self.projector = EventProjectorKernel()
        self.backprojector = EventBackprojectorKernel()
        self.cuda_kernels = self.projector, self.backprojector, self.ray_weighting, self.voxel_weighting
        self.voxel_cost = self.SUM_SQUARED_DIFFERENCES

    @property
    def relaxation(self):
        return self.shape_model.learning_rates.get('attenuations_0', 1.)

    def forward(self, sinogram, views, sampled_projections):
        # temporary tensors are created here if necessary with correct device
        track_time = self.ct_trajectory.projection_time(sampled_projections)
        centers_time = self.track_model(track_time)

        voxel_scale = self.shape_model.voxel_scale
        sinogram_add = 0 * sinogram  # type: torch.Tensor
        voxel_cost = {self.SUM_SQUARED_DIFFERENCES:1,
                      self.SUM_VARIANCE:2}[self.voxel_cost]

        if torch.jit.is_tracing():
            print("Not doing ray tracing in a traced model")
        else:
            sinogram_add = self.torch_function.apply(self.cuda_kernels,
                                                     sinogram_add, centers_time, *self.shape_model.shape_params, voxel_scale,
                                                     sampled_projections, self.ct_trajectory, views, self.sampling_rate,
                                                     self.relaxation, voxel_cost)
        sinogram = sinogram + sinogram_add
        return sinogram

class EventLargeCTSimulation(EventCTSimulation):
    torch_function = EventLargeProjector

if __name__ == '__main__':
    simulator = EventCTSimulation(None, sampling_rate=1)
    pass