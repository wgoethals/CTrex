typedef unsigned int uint;
#include <helper_math.h>
#include "raytracing.h"

// temporal interpolation of the voxel's attenuation
__forceinline__ __device__ float step_function(float attenuation_start, float attenuation_end,
                                               float time_event, float projection_time) {
    float attenuation = (attenuation_start * clamp(0.5f + time_event - projection_time, 0.f, 1.f)
                         + attenuation_end * clamp(0.5f + projection_time - time_event, 0.f, 1.f));
    return attenuation;
}

extern "C" __global__ void event_backprojection(
    // large data structures
    cudaTextureObject_t sinoTex,
    float* grad_volume0,
    float* grad_volume1,
    float* grad_time_step,
    float* volume0,
    float* volume1,
    float* time_step_volume,
    // metadata, same structure as static_projection.cu
    float* view_stack,
    float3* voi_centers,
    uint* projection_indices,
    uint width,
    uint height,
    uint depth,
    float voxel_scale,
    float voxel_size,
    float pixel_size,
    float step_size,
    uint num_projections_subset,
    uint detector_width,
    uint detector_height,
    uint roi_u_start,
    uint roi_v_start,
    uint detector_rwidth,
    uint detector_rheight,
    uint voxel_cost
    ) {
    uint3 stride = make_uint3(blockDim.x*gridDim.x, blockDim.y*gridDim.y, blockDim.z*gridDim.z);
    float3 signs = make_float3(1.f, -1.f, -1.f);
    float3 vol_rshape = make_float3(width, height, depth);  // roi
    float3 vol_shape = make_float3(detector_width, detector_width, detector_height);  // standard
    float OVERCORRECT = 123.456789f;

    for (uint x = blockDim.x * blockIdx.x + threadIdx.x; x < width; x += stride.x) {
        for (uint y = blockDim.y * blockIdx.y + threadIdx.y; y < height; y += stride.y) {
            for (uint z = blockDim.z * blockIdx.z + threadIdx.z; z < depth; z += stride.z) {
                float3 voxel = make_float3(x, y, z);
                uint voxel_index = z * height * width + y * width + x;
                float3 pixel = make_float3(-1.f, -1.f, -1.f);  // will be overwritten
                uint subview = 0;
                int subset_index;
                uint num_subviews = 1;
                float weight = 1.f;
                float correction = 0.f;
                uint bounds = 5;
                float mu_ti, mu_ti_o;  // current value of (overcorrected) mode
                float projection_time;

//                 Find new step function with optimal cost
//                 cost = sum(mu_ti - mu(ti)) / num_projections_subset;
//                 best_cost = inf;
//                 compute sqr1, lin1, num0, num1 // (see explanation below)
//                 for t01_i in range(1, num_projections_subset):
//                     update sqr0, lin0, sqr1, lin1, num0, num1 // (see explanation below)
//                     // some math to convert the cost into terms that can be updated by rolling updates
//                     cost = (sum(mu_ti[ti < t01_i] - mu_0) + sum(mu_ti[t01_i <= ti] - mu_1)) / num_projections_subset;
//                     cost = Var0(mu_ti) * num0 + Var1(mu_ti) * num1; // variance but not normalized since num0 != num1
//                     cost = E0(mu_ti**2) * num0 - E0(mu_ti)**2 * num0 + E1(mu_ti**2) * num1 - E1(mu_ti)**2 * num1;  // expectation
//                     cost = sqr0 - lin0**2 / num0 + sqr1 - lin1**2 / num1 // square and linear sums
//                     if cost < best_cost:
//                         t01 = (projection_indices[ti - 1] + projection_indices[ti]) / 2;
//                         mu0 = lin0 / num0;
//                         mu1 = lin1 / num1;

                float mu0_old = volume0[voxel_index];
                float mu1_old = volume1[voxel_index];
                float t01_old = time_step_volume[voxel_index];
                float mu0_new = 0.f;
                float mu1_new = 0.f;
                float t01_new = t01_old;

                float num = 0.f;    float num0 = 0.f;   float num1 = 0.f;  // number of pixels in view
                float lin = 0.f;    float lin0 = 0.f;   float lin1 = 0.f;  // sum of linear corrected mu
                float sqr = 0.f;    float sqr0 = 0.f;   float sqr1 = 0.f;  // sum of square corrected mu
                float lin_o = 0.f;  float sqr_o = 0.f;  // sum of linear and squared overcorrected mu

                for (subset_index = 0; subset_index < num_projections_subset; subset_index ++) {
                    projection_time = float(projection_indices[subset_index]);
                    float3 voi_center = voi_centers[subset_index];
                    pixel = project_voxel(voxel, view_stack, subset_index, signs, voi_center, voxel_size * voxel_scale, pixel_size,
                                          detector_width, detector_height, roi_u_start, roi_v_start);
                    if (! pixel_in_bounds(pixel, detector_rwidth, detector_rheight)) {
                        correction = 0;
                    } else {
                        correction = - tex3D<float>(sinoTex,pixel.x + 0.5f, subset_index + 0.5f, pixel.y + 0.5f);  // delta
                    }
                    mu_ti = step_function(mu0_old, mu1_old, t01_old, projection_time) + correction;
                    mu_ti_o = step_function(mu0_old, mu1_old, t01_old, projection_time) + OVERCORRECT * correction;
                    num += 1;  lin += mu_ti;   sqr += mu_ti * mu_ti;
                    lin_o += mu_ti_o;   sqr_o += mu_ti_o * mu_ti_o;
                    if (projection_time < t01_old) {
                        num0 += 1;  lin0 += mu_ti;
                    } else {
                        num1 += 1;  lin1 += mu_ti;
                    }
                } // end first loop over projection indices

                if (num0 < 1 || num1 < 1) continue;
                // update mu with values before sweeping t01 to do a kind of alternating optimization, because the update is not relaxed yet
                // some safe values without updating t01, in case there is no better solution
                mu0_new = lin0 / num0;
                mu1_new = lin1 / num1;

                // reinitialize rolling sums
                num0 = 0; lin0 = 0; sqr0 = 0;
                num1 = num; lin1 = lin_o; sqr1 = sqr_o;
                float best_cost = 1.e30; // very big value
                float cost = 0.f;

                for (subset_index = 0; subset_index < num_projections_subset - bounds; subset_index ++) {
                    projection_time = float(projection_indices[subset_index]);
//                     correction = local_corrections[(subset_index) % (2 * bounds)];  // use middle value
                    float3 voi_center = voi_centers[subset_index];
                    pixel = project_voxel(voxel, view_stack, subset_index, signs, voi_center, voxel_size * voxel_scale, pixel_size,
                                          detector_width, detector_height, roi_u_start, roi_v_start);
                    if (! pixel_in_bounds(pixel, detector_rwidth, detector_rheight)) {
                        correction = 0;
                    } else {
                        correction = - tex3D<float>(sinoTex,pixel.x + 0.5f, subset_index + 0.5f, pixel.y + 0.5f);  // delta
                    }
                    correction *= OVERCORRECT;  // overcorrect for step time estimation

                    mu_ti = step_function(mu0_old, mu1_old, t01_old, projection_time) + correction;
                    num0 += 1;  lin0 += mu_ti;   sqr0 += mu_ti * mu_ti;
                    num1 -= 1;  lin1 -= mu_ti;   sqr1 -= mu_ti * mu_ti;

                    if (subset_index < bounds) continue;

                    if (num0 == 0 || num1 == 0) continue;
                    
                    if (voxel_cost == 1) {  // sum of squared differences
                        cost = sqr0 - lin0 * lin0 / num0 + sqr1 - lin1 * lin1 / num1;
                    } else if (voxel_cost == 2) {  // sum of variances: 2
                    cost = (sqr0 - lin0 * lin0 / num0) / num0 + (sqr1 - lin1 * lin1 / num1) / num1;
                    } else if (voxel_cost == 3) {  // mean shift
                        cost = 0;
                    }
//                     if ((x == 45) && (y == 115) && (z == 187)) {
//                         printf("\n projection_time: %5.3f\n mu_old: %5.3f\n mu_ti: %5.3f\n correction: %5.3f\n cost: %5.3f\n mu_new: %5.3f\n",
//                                 projection_time,
//                                 step_function(mu0_old, mu1_old, t01_old, projection_time),
//                                 mu_ti,
//                                 correction,
//                                 cost,
//                                 step_function(mu0_new, mu1_new, t01_new, projection_time));
//                     }
                    if ((cost < best_cost)
                     && ((num0 > 0.1 * num_projections_subset) && (num1 > 0.1 * num_projections_subset))){
                        best_cost = cost;
//                         Only t01_new is updated: alternating optimization to avoid updating mu0 and mu1 with a non-existent t01_new when learning_rate_t01 is very low
//                         mu0_new = lin0 / num0;
//                         mu1_new = lin1 / num1;
                        t01_new = 0.5f * float(projection_indices[subset_index] + projection_indices[subset_index + 1]);
                    }
                } // end loop over projection indices

                // finetune t01 with local imbalance in correction terms


//                 interpret like SIRT backprojection with a correction to the static mean.
//                 mu_new = lin / num
//                         = sum(mu_old - correction) / num
//                         = mu_old - mean_correction
//                 => mu0_old - mu0_new = mean_correction
                grad_volume0[voxel_index] = mu0_old - mu0_new;
                grad_volume1[voxel_index] = mu1_old - mu1_new;
//                 grad_time_step[voxel_index] = t01_old - t01_new;
                grad_time_step[voxel_index] = (t01_old - t01_new) * min(1.f, abs((mu1_old - mu0_old)));
            }
        }
    }
}