#pragma once
#include <cuda_fp16.h>
#include <mma.h>

// Experimental warp-specialized pair kernel for FP16. Warps 0-1 reconstruct
// one forward pre-GELU activation with SIMT FMA. Warps 2-3 compute the odd
// backward dX and dW GEMMs with WMMA tensor instructions. All three outputs
// are independent once the odd layer's GELU derivative has been applied.
__global__ void fp16_fused_recovery_backward_pair(
    const half* even_weights, const half* even_input, half* recovered_z,
    float* recovered_z_float, bool tensor_forward,
    const half* odd_weights, const half* odd_input, const half* odd_dz,
    float* odd_dx, float* odd_dw, unsigned long long* warp_times,
    int width, int rows) {
    namespace wmma = nvcuda::wmma;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if(lane==0) warp_times[blockIdx.x*8+warp*2]=clock64();
    if (warp < 2 && tensor_forward) {
        int tiles=(width/16)*(rows/16);
        for(int task=blockIdx.x*2+warp;task<tiles;task+=gridDim.x*2) {
            int row=(task/(rows/16))*16;
            int column=(task%(rows/16))*16;
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
            wmma::fragment<wmma::accumulator,16,16,16,float> sum;
            wmma::fill_fragment(sum,0.0f);
            for(int k=0;k<width;k+=16) {
                wmma::load_matrix_sync(a,even_weights+k+row*width,width);
                wmma::load_matrix_sync(b,even_input+k+column*width,width);
                wmma::mma_sync(sum,a,b,sum);
            }
            wmma::store_matrix_sync(recovered_z_float+row+column*width,
                                    sum,width,wmma::mem_col_major);
        }
    } else if (warp < 2) {
        int total = width * rows;
        int step = gridDim.x * 64;
        for (int output = blockIdx.x * 64 + warp * 32 + lane; output < total; output += step) {
            int row = output % width;
            int column = output / width;
            float accum = 0.0f;
            for (int k = 0; k < width; ++k) {
                accum = fmaf(__half2float(even_weights[k + row * width]),
                             __half2float(even_input[k + column * width]), accum);
            }
            recovered_z[output] = __float2half(accum);
        }
    } else {
        int tensor_warp = warp - 2;
        int dx_tiles = (width / 16) * (rows / 16);
        int dw_tiles = (width / 16) * (width / 16);
        for (int task = blockIdx.x * 2 + tensor_warp;
             task < dx_tiles + dw_tiles; task += gridDim.x * 2) {
            bool dx_task = task < dx_tiles;
            int tile = dx_task ? task : task - dx_tiles;
            int columns = dx_task ? rows / 16 : width / 16;
            int row = (tile / columns) * 16;
            int column = (tile % columns) * 16;
            int depth = dx_task ? width : rows;
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::col_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b_col;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_row;
            wmma::fragment<wmma::accumulator,16,16,16,float> sum;
            wmma::fill_fragment(sum,0.0f);
            for (int k = 0; k < depth; k += 16) {
                if (dx_task) {
                    wmma::load_matrix_sync(a,odd_weights + row + k * width,width);
                    wmma::load_matrix_sync(b_col,odd_dz + k + column * width,width);
                    wmma::mma_sync(sum,a,b_col,sum);
                } else {
                    wmma::load_matrix_sync(a,odd_input + row + k * width,width);
                    wmma::load_matrix_sync(b_row,odd_dz + column + k * width,width);
                    wmma::mma_sync(sum,a,b_row,sum);
                }
            }
            float* output = dx_task ? odd_dx : odd_dw;
            wmma::store_matrix_sync(output + row + column * width,sum,width,wmma::mem_col_major);
        }
    }
    if(lane==0) warp_times[blockIdx.x*8+warp*2+1]=clock64();
}

__global__ void fp16_fused_pair_cast(const float* z_float,half* z,bool tensor_forward,
                                     const float* dx_float,half* dx,
                                     const float* dw_float,half* dw,
                                     size_t dx_elements,size_t dw_elements) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(tensor_forward && i<dx_elements) z[i]=__float2half(z_float[i]);
    if(i<dx_elements) dx[i]=__float2half(dx_float[i]);
    if(i<dw_elements) dw[i]=__float2half(dw_float[i]);
}
