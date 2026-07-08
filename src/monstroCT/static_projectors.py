from math import ceil
from dataclasses import dataclass
import cupy as cp
import torch
from torch.utils import dlpack

from ctrex.projectors import SIRTCTSimulation
from ctrex.projectors.static_projectors import RayTraceProjector, ProjectorKernel, BackprojectorKernel, \
    RayTraceCTSimulation, RayweightingKernel, VoxelweightingKernel

@dataclass
class Chunk:
    offset: int
    size: int
    shift: int
    write_min: int
    write_max: int

    @property
    def slice(self):
        return slice(self.offset, self.offset + self.size)

    @property
    def write_slice(self):
        # only write on chunk's own half of the overlap if there is any overlap
        return slice(self.write_min, self.write_max)


def create_chunks(depth, overlap = 2, nun_chunks = 5):
    overlap = int(max(0,overlap))
    if overlap % 2 != 0:
        overlap += 1
        print('overlap should be even')

    nun_chunks = max(1, nun_chunks)

    chunk_size = int(overlap + ceil((depth - overlap) / nun_chunks))  # equal to depth for nun_chunks == 1
    chunk_offsets = list(range(0, depth- overlap, chunk_size - overlap))
    chunks = []

    mock_data = range(depth)
    for ci, chunk_offset in enumerate(chunk_offsets):
        mock_chunk = mock_data[chunk_offset: chunk_offset + chunk_size]
        this_chunk_size = len(mock_chunk)
        chunk_centre = chunk_offset + this_chunk_size / 2 - depth / 2
        write_min = 0 if ci == 0 else overlap // 2
        write_max = None if ci == len(chunk_offsets) - 1 else - overlap // 2

        chunks.append(Chunk(
            offset=chunk_offset,
            size=this_chunk_size,
            shift=chunk_centre,
            write_min=write_min,
            write_max=write_max
        ))

    return chunks


class RayTraceChunkedProjector(RayTraceProjector):

    # noinspection PyMethodOverriding
    @staticmethod
    def forward(ctx, cuda_kernels: (ProjectorKernel, BackprojectorKernel),
                sinogram:torch.Tensor, centers_time, volume: torch.Tensor, voxel_scale,
                sampled_projections, trajectory, views, sampling_rate, relaxation):
        projector = cuda_kernels[0]  # type: ProjectorKernel
        device = sinogram.device
        sinogram_cp = cp.from_dlpack(dlpack.to_dlpack(sinogram.ravel().to('cuda')))  # Todo: check if contiguous sinogram is needed
        volume = volume.squeeze(0)  # No num_particles dimension
        centers_time = cp.array(centers_time.detach())

        ctx.save_for_backward(volume, views, sampled_projections)
        ctx.centers_time = centers_time
        ctx.voxel_scale = voxel_scale
        ctx.trajectory = trajectory
        ctx.sampling_rate = sampling_rate
        ctx.relaxation = relaxation
        ctx.cuda_kernels = cuda_kernels
        chunks = create_chunks(volume.shape[0], 2)
        for chunk in chunks:  # type: Chunk
            # Run ray tracing
            volume_cp = cp.from_dlpack(dlpack.to_dlpack(volume[chunk.slice].detach().to('cuda')))
            chunk_centres = centers_time + cp.array([0,0, chunk.shift], cp.float32)
            args_fp = RayTraceProjector.args_fp(ctx, volume_cp, sinogram, chunk_centres,
                                                sampled_projections, voxel_scale, trajectory, views, sampling_rate)
            vol_tex = projector.create_texture(volume_cp)
            projector(sinogram.shape, vol_tex.ptr, sinogram_cp, *args_fp)  # updates sinogram

        # Convert to torch.Tensor
        sinogram = dlpack.from_dlpack(sinogram_cp).reshape(sinogram.shape).to(device)
        return sinogram

    @staticmethod
    def backward(ctx, *grad_output):
        projector, backprojector = ctx.cuda_kernels  # type: (ProjectorKernel, BackprojectorKernel)
        relaxation = ctx.relaxation
        sino_shape = grad_output[0].shape
        volume, views, projection_indices = ctx.saved_tensors
        grad_sino_cp = cp.from_dlpack(dlpack.to_dlpack(relaxation * grad_output[0].to('cuda')))  # dtype: cp.float32
        grad_volume = torch.zeros_like(volume)

        chunks = create_chunks(volume.shape[0], 2)
        for c in chunks:  # type: Chunk
            # Backprojection per chunk
            grad_volume_cp = cp.zeros(volume[c.slice].shape, dtype = cp.float32)
            chunk_centres = ctx.centers_time + cp.array([0,0, c.shift], cp.float32)
            args_bp = RayTraceProjector.args_bp(ctx, grad_volume_cp, grad_output[0], chunk_centres, projection_indices, views)
            residual_tex = backprojector.create_texture(grad_sino_cp)
            backprojector(grad_volume_cp.shape, residual_tex.ptr, grad_volume_cp, *args_bp)
            # Convert chunk to torch.Tensor
            grad_volume[c.slice][c.write_slice] = dlpack.from_dlpack(grad_volume_cp).to(volume.device)[c.write_slice]
        grad_volume = grad_volume / relaxation  # learning rate will be refactored again in optimizer.step
        grad_volume = grad_volume.unsqueeze(0)  # reintroduce num_particles dimension

        # Numerical geometry gradient
        grad_views = torch.zeros_like(views)
        for c in chunks:
            volume_cp = cp.asarray(volume[c.slice].detach())
            volume_tex = projector.create_texture(volume_cp)
            chunk_centres = ctx.centers_time + cp.array([0,0, c.shift], cp.float32)
            args_fp = RayTraceProjector.args_fp(ctx, volume_cp, grad_sino_cp, chunk_centres,
                                                projection_indices, ctx.voxel_scale, ctx.trajectory, views, ctx.sampling_rate)
            grad_views += RayTraceProjector.numeric_geom_gradient(projector, grad_sino_cp, ctx.views_requires_grad,
                                                                 grad_output[0].device, (volume_tex.ptr,),
                                                                 sino_shape, args_fp, eps = 1e-3, bounds = 1)

        return None, None, None, grad_volume, None, None, None, grad_views, None, None


class SIRTLargeProjector(RayTraceChunkedProjector):

    @staticmethod
    def backward(ctx, *grad_output):
        projector, backprojector, ray_weighting, voxel_weighting = ctx.cuda_kernels  # type: (_CudaKernel,)*4
        relaxation = ctx.relaxation
        sinogram = grad_output[0]
        volume, views, projection_indices = ctx.saved_tensors
        grad_volume = torch.zeros_like(volume)
        grad_sino_cp = cp.from_dlpack(dlpack.to_dlpack(relaxation * grad_output[0].to('cuda')))  # dtype: cp.float32

        # Apply the SIRT-style preconditioning if loss is L2 loss, i.e. divide by ray length:
        args_fp = RayTraceProjector.args_fp(ctx, ctx.trajectory.volume, grad_sino_cp, ctx.centers_time, projection_indices,
                                            ctx.voxel_scale, ctx.trajectory, views, ctx.sampling_rate)
        ray_weighting(sinogram.shape, grad_sino_cp, *args_fp)  # R (Ax - y)

        # Backprojection per chunk
        chunks = create_chunks(volume.shape[0], 2)
        for c in chunks:  # type: Chunk
            grad_volume_cp = cp.zeros(volume[c.slice].shape, dtype = cp.float32)
            chunk_centres = ctx.centers_time + cp.array([0,0, c.shift], cp.float32)
            args_bp = RayTraceProjector.args_bp(ctx, grad_volume_cp, grad_sino_cp, chunk_centres, projection_indices, views)
            residual_tex = backprojector.create_texture(grad_sino_cp)
            backprojector(grad_volume_cp.shape, residual_tex.ptr, grad_volume_cp, *args_bp)

            # Voxel weighting
            if voxel_weighting is not None:
                voxel_weighting(grad_volume_cp.shape, grad_volume_cp, *args_bp)  # C A^T R (Ax - y)

            # Convert to torch.Tensor
            grad_volume[c.slice][c.write_slice] = dlpack.from_dlpack(grad_volume_cp).to(volume.device)[c.write_slice]
        grad_volume = grad_volume / relaxation  # learning rate will be refactored again in optimizer.step
        grad_volume = grad_volume.unsqueeze(0)  # reintroduce num_particles dimension

        # Numerical geometry gradient
        grad_views = torch.zeros_like(views)
        for c in chunks:
            volume_cp = cp.asarray(volume[c.slice].detach())
            volume_tex = projector.create_texture(volume_cp)
            args_fp = RayTraceProjector.args_fp(ctx, volume, grad_sino_cp, ctx.centers_time, projection_indices,
                                                ctx.voxel_scale, ctx.trajectory, views, ctx.sampling_rate)
            grad_views += RayTraceProjector.numeric_geom_gradient(projector, grad_sino_cp, ctx.views_requires_grad,
                                                                 grad_output[0].device, (volume_tex.ptr,),
                                                                 sinogram.shape, args_fp, eps = 1e-3, bounds = 1)

        return None, None, None, grad_volume, None, None, None, grad_views, None, None


class RayTraceLargeCTSimulation(RayTraceCTSimulation):
    torch_function = RayTraceChunkedProjector


class SIRTLargeCTSimulation(SIRTCTSimulation):
    torch_function = SIRTLargeProjector

if __name__ == '__main__':
    projector = ProjectorKernel()
    backprojector = BackprojectorKernel()
    rayweighting = RayweightingKernel()
    voxelweighting = VoxelweightingKernel()
