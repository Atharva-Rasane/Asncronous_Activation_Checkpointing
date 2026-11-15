#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// One layer, FP16 inputs and FP32 outputs/accumulation. Each launch performs
// exactly one GEMM: forward W^T X, input gradient W dZ, or weight gradient X dZ^T.
constexpr int C=512, M=128, CTAS=32, THREADS=128, WARPS=4;
enum Operation { FORWARD=0, DX=1, DW=2 };

static void check(cudaError_t e) {
    if(e!=cudaSuccess) {fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));std::exit(1);}
}

__global__ void init_half(half* p,size_t n,int seed) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) p[i]=__float2half(((int)((i*17+seed*13)%101)-50)/2048.0f);
}

__global__ void gemm_probe(const half* w,const half* x,const half* dz,
                           float* out,unsigned long long* clocks,
                           int operation,bool tensor) {
    namespace wm=nvcuda::wmma;
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    if(lane==0) clocks[blockIdx.x*WARPS*2+warp*2]=clock64();
    int cols=operation==DW?C:M;
    int depth=operation==DW?M:C;
    if(!tensor) {
        for(int i=blockIdx.x*THREADS+threadIdx.x;i<C*cols;i+=gridDim.x*THREADS) {
            int row=i%C,col=i/C;
            float sum=0;
            for(int k=0;k<depth;k++) {
                float a=operation==FORWARD?__half2float(w[k+row*C]):
                        operation==DX?__half2float(w[row+k*C]):__half2float(x[row+k*C]);
                float b=operation==DW?__half2float(dz[col+k*C]):__half2float(dz[k+col*C]);
                if(operation==FORWARD) b=__half2float(x[k+col*C]);
                sum=fmaf(a,b,sum);
            }
            out[i]=sum;
        }
    } else {
        int tiles=(C/16)*(cols/16);
        for(int task=blockIdx.x*WARPS+warp;task<tiles;task+=gridDim.x*WARPS) {
            int row=(task/(cols/16))*16,col=(task%(cols/16))*16;
            wm::fragment<wm::matrix_a,16,16,16,half,wm::col_major> a_col;
            wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a_row;
            wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b_col;
            wm::fragment<wm::matrix_b,16,16,16,half,wm::row_major> b_row;
            wm::fragment<wm::accumulator,16,16,16,float> sum;
            wm::fill_fragment(sum,0.0f);
            for(int k=0;k<depth;k+=16) {
                if(operation==FORWARD) {
                    wm::load_matrix_sync(a_row,w+k+row*C,C);
                    wm::load_matrix_sync(b_col,x+k+col*C,C);
                    wm::mma_sync(sum,a_row,b_col,sum);
                } else if(operation==DX) {
                    wm::load_matrix_sync(a_col,w+row+k*C,C);
                    wm::load_matrix_sync(b_col,dz+k+col*C,C);
                    wm::mma_sync(sum,a_col,b_col,sum);
                } else {
                    wm::load_matrix_sync(a_col,x+row+k*C,C);
                    wm::load_matrix_sync(b_row,dz+col+k*C,C);
                    wm::mma_sync(sum,a_col,b_row,sum);
                }
            }
            wm::store_matrix_sync(out+row+col*C,sum,C,wm::mem_col_major);
        }
    }
    if(lane==0) clocks[blockIdx.x*WARPS*2+warp*2+1]=clock64();
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])/2;
}

int main() {
    half *w,*x,*dz;
    float *out,*reference;
    unsigned long long* clocks;
    check(cudaMalloc(&w,(size_t)C*C*sizeof(half)));
    check(cudaMalloc(&x,(size_t)C*M*sizeof(half)));
    check(cudaMalloc(&dz,(size_t)C*M*sizeof(half)));
    check(cudaMalloc(&out,(size_t)C*C*sizeof(float)));
    check(cudaMalloc(&reference,(size_t)C*C*sizeof(float)));
    check(cudaMalloc(&clocks,CTAS*WARPS*2*sizeof(unsigned long long)));
    init_half<<<(C*C+255)/256,256>>>(w,(size_t)C*C,1);
    init_half<<<(C*M+255)/256,256>>>(x,(size_t)C*M,2);
    init_half<<<(C*M+255)/256,256>>>(dz,(size_t)C*M,3);
    check(cudaDeviceSynchronize());
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    std::vector<unsigned long long> hostclocks(CTAS*WARPS*2);
    for(int op=0;op<3;op++) for(int backend=0;backend<2;backend++) {
        auto launch=[&](float* dst) {gemm_probe<<<CTAS,THREADS>>>(w,x,dz,dst,clocks,op,backend==1);check(cudaGetLastError());};
        for(int i=0;i<5;i++) launch(out);
        check(cudaDeviceSynchronize());
        std::vector<double> cycles,us;
        for(int i=0;i<20;i++) {
            check(cudaEventRecord(begin));launch(out);check(cudaEventRecord(end));check(cudaEventSynchronize(end));
            float ms;check(cudaEventElapsedTime(&ms,begin,end));us.push_back(ms*1000);
            check(cudaMemcpy(hostclocks.data(),clocks,hostclocks.size()*sizeof(clocks[0]),cudaMemcpyDeviceToHost));
            for(int j=0;j<CTAS*WARPS;j++) cycles.push_back(double(hostclocks[j*2+1]-hostclocks[j*2]));
        }
        if(backend==0) check(cudaMemcpy(reference,out,(size_t)C*C*sizeof(float),cudaMemcpyDeviceToDevice));
        double error=0,norm=0;
        if(backend==1) {
            size_t count=(size_t)C*(op==DW?C:M);
            std::vector<float> a(count),b(count);
            check(cudaMemcpy(a.data(),out,count*sizeof(float),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(),reference,count*sizeof(float),cudaMemcpyDeviceToHost));
            for(size_t j=0;j<count;j++) {error+=double(a[j]-b[j])*(a[j]-b[j]);norm+=double(b[j])*b[j];}
        }
        printf("%s,%s,%.0f,%.2f,%.8f\n",
               op==FORWARD?"forward_WtX":op==DX?"backward_dX":"backward_dW",
               backend==0?"CUDA_SIMT":"Tensor_WMMA",median(cycles),median(us),
               backend==0?0:sqrt(error/norm));
    }
    check(cudaFree(w));check(cudaFree(x));check(cudaFree(dz));
    check(cudaFree(out));check(cudaFree(reference));check(cudaFree(clocks));
    check(cudaEventDestroy(begin));check(cudaEventDestroy(end));
}
