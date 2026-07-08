typedef unsigned int uint;
#include <helper_math.h>
#include "raytracing.h"
// #include "helper_text.h"

// temporal interpolation of the voxel's attenuation
__forceinline__ __device__ float step_function(float attenuation_start, float attenuation_end,
                                               float time_event, float projection_time) {
    float attenuation = (attenuation_start * clamp(0.5f + time_event - projection_time, 0.f, 1.f)
                         + attenuation_end * clamp(0.5f + projection_time - time_event, 0.f, 1.f));
    return attenuation;
}

extern "C" __global__ void event_projection(
    // large data structures
    cudaTextureObject_t volume0Tex,
    cudaTextureObject_t volume1Tex,
    cudaTextureObject_t time_stepTex,
    float* sinogram,
    // metadata, same structure as static_projection.cu
    float* view_stack,
    float3* voi_centers,
    float3* box_min,
    float3* box_max,
    uint* projection_indices,
    uint num_subviews,
    uint detector_rheight,
    uint num_projections_subset,
    uint detector_rwidth,
    uint detector_height,
    uint detector_width,
    float pixel_size,
    float step_size,
    float voxel_scale,
    float voxel_size,
    uint roi_u_start,
    uint roi_v_start
    ) {
    uint3 stride = make_uint3(blockDim.x*gridDim.x,blockDim.y*gridDim.y, blockDim.z*gridDim.z);
    float3 signs = make_float3(1.f, -1.f, -1.f);
    float min_distance, max_distance;

    for (uint row = blockDim.x * blockIdx.x + threadIdx.x; row < detector_rheight; row += stride.x) {
        for (uint subset_index = blockDim.y * blockIdx.y + threadIdx.y; subset_index < num_projections_subset; subset_index += stride.y) {
            for (uint col = blockDim.z * blockIdx.z + threadIdx.z; col < detector_rwidth; col += stride.z) {
                float acc = 0.f;
                float attenuation_start, attenuation_end, transition_time, projection_time, val;
                uint ray_index = row * num_projections_subset * detector_rwidth + subset_index * detector_rwidth + col;
                float2 pixel = make_float2(col + roi_u_start, row + roi_v_start);  // u,v
                float2 pixel_mm = pixel_in_mm(pixel, detector_width, detector_height, pixel_size, signs);
                for (uint subview = 0; subview < num_subviews; subview ++) {
                    uint subview_index = subset_index * num_subviews + subview;
                    projection_time = projection_indices[subset_index] + (subview + 0.5f) / num_subviews;
                    float3 voi_center = voi_centers[0];
                    float3 origin = ray_origin(view_stack, subview_index);
                    float3 direction = ray_direction(pixel_mm, view_stack, subview_index);
                    direction = normalize(direction);
                    int hit = intersect_box(origin, direction, *box_min, *box_max, &min_distance, &max_distance);
                    if(!hit) continue;
                    uint num_steps = int(floorf((max_distance - min_distance) / step_size));
                    float new_step_size = max((max_distance - min_distance - 1 * step_size) / num_steps,
                                              0.5f * step_size); // don't let it become zero or negative

                    for (float step = min_distance + 0.5 * new_step_size; step <= max_distance - 0.5 * new_step_size; step += new_step_size) {
                        float3 pos = origin + step * direction;
                        pos = world_to_voxel(pos, signs, voi_center, voxel_size * voxel_scale);
                        attenuation_start = tex3D<float>(volume0Tex, pos.x + 0.5f, pos.y + 0.5f, pos.z + 0.5f);
                        attenuation_end = tex3D<float>(volume1Tex, pos.x + 0.5f, pos.y + 0.5f, pos.z + 0.5f);
                        transition_time = tex3D<float>(time_stepTex, pos.x + 0.5f, pos.y + 0.5f, pos.z + 0.5f);
                        val = step_function(attenuation_start, attenuation_end, transition_time, projection_time);
                        acc += val * new_step_size;
                    }
                }
                sinogram[ray_index] += acc / num_subviews / 10.f;  // 1/mm to 1/cm
            }
        }
    }
}