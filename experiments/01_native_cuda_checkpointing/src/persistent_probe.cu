// Independent FP32 SIMT and FP16 tensor work in persistent CTAs.
// This is a hardware feasibility probe, not a replacement for the layer GEMMs.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace wmma = nvcuda::wmma;

static void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call)

// mode 0: SIMT warps only; 1: tensor warps only; 2: both in one CTA.
__global__ void persistent_pair(const half* a, const half* b, float* simt_out,
                                float* tensor_out, int iterations, int mode) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if ((mode == 0 || mode == 2) && warp < 2) {
        float x = __half2float(a[lane]);
        float y = __half2float(b[lane]);
        float accum = x;
        #pragma unroll 1
        for (int i = 0; i < iterations; ++i) {
            accum = fmaf(accum, 0.9999f, y);
        }
        simt_out[blockIdx.x * 64 + warp * 32 + lane] = accum;
    }
    if ((mode == 1 || mode == 2) && warp >= 2) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> cf;
        wmma::load_matrix_sync(af, a, 16);
        wmma::load_matrix_sync(bf, b, 16);
        wmma::fill_fragment(cf, 0.0f);
        #pragma unroll 1
        for (int i = 0; i < iterations; ++i) {
            wmma::mma_sync(cf, af, bf, cf);
        }
        wmma::store_matrix_sync(tensor_out + (blockIdx.x * 2 + warp - 2) * 256,
                                cf, 16, wmma::mem_row_major);
    }
}

static float time_one(cudaStream_t stream, const half* a, const half* b,
                      float* simt, float* tensor, int blocks, int iterations, int mode) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start, stream));
    persistent_pair<<<blocks, 128, 0, stream>>>(a, b, simt, tensor, iterations, mode);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop, stream)); CHECK(cudaEventSynchronize(stop));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    return ms;
}

static float time_two(cudaStream_t s0, cudaStream_t s1, const half* a, const half* b,
                      float* simt, float* tensor, int blocks, int iterations) {
    cudaEvent_t start, done1, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreateWithFlags(&done1, cudaEventDisableTiming));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start, s0));
    CHECK(cudaStreamWaitEvent(s1, start));
    persistent_pair<<<blocks, 128, 0, s0>>>(a, b, simt, tensor, iterations, 0);
    persistent_pair<<<blocks, 128, 0, s1>>>(a, b, simt, tensor, iterations, 1);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(done1, s1)); CHECK(cudaStreamWaitEvent(s0, done1));
    CHECK(cudaEventRecord(stop, s0)); CHECK(cudaEventSynchronize(stop));
    float ms = 0; CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(done1)); CHECK(cudaEventDestroy(stop));
    return ms;
}

int main(int argc, char** argv) {
    int blocks = argc > 1 ? std::atoi(argv[1]) : 36;
    int iterations = argc > 2 ? std::atoi(argv[2]) : 100000;
    int repeats = argc > 3 ? std::atoi(argv[3]) : 20;
    if (blocks < 1 || iterations < 1 || repeats < 1) return 2;
    cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU=%s SMs=%d blocks=%d iterations=%d repeats=%d\n",
           prop.name, prop.multiProcessorCount, blocks, iterations, repeats);
    half host[256]; for (int i = 0; i < 256; ++i) host[i] = __float2half(0.001f);
    half *a, *b; float *simt, *tensor;
    CHECK(cudaMalloc(&a, sizeof(host))); CHECK(cudaMalloc(&b, sizeof(host)));
    CHECK(cudaMalloc(&simt, blocks * 64 * sizeof(float)));
    CHECK(cudaMalloc(&tensor, blocks * 512 * sizeof(float)));
    CHECK(cudaMemcpy(a, host, sizeof(host), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, host, sizeof(host), cudaMemcpyHostToDevice));
    cudaStream_t s0, s1; CHECK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    cudaFuncAttributes attr{}; CHECK(cudaFuncGetAttributes(&attr, persistent_pair));
    printf("kernel_regs_per_thread=%d static_shared_bytes=%zu\n", attr.numRegs, attr.sharedSizeBytes);
    for (int i = 0; i < 4; ++i) {
        time_one(s0, a, b, simt, tensor, blocks, iterations, 0);
        time_one(s0, a, b, simt, tensor, blocks, iterations, 1);
        time_two(s0, s1, a, b, simt, tensor, blocks, iterations);
        time_one(s0, a, b, simt, tensor, blocks, iterations, 2);
    }
    double sums[4]{};
    for (int i = 0; i < repeats; ++i) {
        sums[0] += time_one(s0, a, b, simt, tensor, blocks, iterations, 0);
        sums[1] += time_one(s0, a, b, simt, tensor, blocks, iterations, 1);
        sums[2] += time_two(s0, s1, a, b, simt, tensor, blocks, iterations);
        sums[3] += time_one(s0, a, b, simt, tensor, blocks, iterations, 2);
    }
    float sample = 0;
    CHECK(cudaMemcpy(&sample, tensor, sizeof(sample), cudaMemcpyDeviceToHost));
    double value = __half2float(host[0]);
    double tensor_expected = 16.0 * value * value * iterations;
    if (!std::isfinite(sample) || std::fabs(sample - tensor_expected) > tensor_expected * 0.05) {
        fprintf(stderr, "bad tensor output: %.6g expected %.6g\n", sample, tensor_expected); return 1;
    }
    CHECK(cudaMemcpy(&sample, simt, sizeof(sample), cudaMemcpyDeviceToHost));
    double decay = std::pow(0.9999, iterations);
    double simt_expected = value * decay + value * (1.0 - decay) / 0.0001;
    if (!std::isfinite(sample) || std::fabs(sample - simt_expected) > simt_expected * 0.01) {
        fprintf(stderr, "bad SIMT output: %.6g expected %.6g\n", sample, simt_expected); return 1;
    }
    printf("simt_only_ms=%.4f tensor_only_ms=%.4f two_streams_ms=%.4f fused_cta_ms=%.4f\n",
           sums[0]/repeats, sums[1]/repeats, sums[2]/repeats, sums[3]/repeats);
    CHECK(cudaStreamDestroy(s0)); CHECK(cudaStreamDestroy(s1));
    CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(simt)); CHECK(cudaFree(tensor));
}
