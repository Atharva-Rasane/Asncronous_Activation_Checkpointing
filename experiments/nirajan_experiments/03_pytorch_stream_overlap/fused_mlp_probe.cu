#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "../../01_native_cuda_checkpointing/src/fused_pair.cuh"

// One independent FP16 linear forward and one FP16 linear backward (dX,dW).
// All paths produce FP32 outputs, and all use WMMA Tensor Core arithmetic.
constexpr int C=512, M=128, CTAS=32, THREADS=128;
enum Op { FORWARD=0, DX=1, DW=2 };
static void ck(cudaError_t e) { if(e!=cudaSuccess) {fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));std::exit(1);} }

__global__ void init_half(half* p,size_t n,int seed) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) p[i]=__float2half(((int)((i*17+seed*13)%101)-50)/2048.0f);
}

__global__ void separate_wmma_gemm(const half* wf,const half* xf,
    const half* wb,const half* xb,const half* dz,
    float* out,int operation) {
    namespace wm=nvcuda::wmma;
    int warp=threadIdx.x/32;
    int cols=operation==DW?C:M;
    int depth=operation==DW?M:C;
    int tiles=(C/16)*(cols/16);
    for(int task=blockIdx.x*4+warp;task<tiles;task+=gridDim.x*4) {
        int row=(task/(cols/16))*16,col=(task%(cols/16))*16;
        wm::fragment<wm::matrix_a,16,16,16,half,wm::col_major> a_col;
        wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a_row;
        wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b_col;
        wm::fragment<wm::matrix_b,16,16,16,half,wm::row_major> b_row;
        wm::fragment<wm::accumulator,16,16,16,float> sum;
        wm::fill_fragment(sum,0.0f);
        for(int k=0;k<depth;k+=16) {
            if(operation==FORWARD) {
                wm::load_matrix_sync(a_row,wf+k+row*C,C);
                wm::load_matrix_sync(b_col,xf+k+col*C,C);
                wm::mma_sync(sum,a_row,b_col,sum);
            } else if(operation==DX) {
                wm::load_matrix_sync(a_col,wb+row+k*C,C);
                wm::load_matrix_sync(b_col,dz+k+col*C,C);
                wm::mma_sync(sum,a_col,b_col,sum);
            } else {
                wm::load_matrix_sync(a_col,xb+row+k*C,C);
                wm::load_matrix_sync(b_row,dz+col+k*C,C);
                wm::mma_sync(sum,a_col,b_row,sum);
            }
        }
        wm::store_matrix_sync(out+row+col*C,sum,C,wm::mem_col_major);
    }
}

struct Results { float *f,*dx,*dw; };
static void copy_results(const Results& r,std::vector<float>& f,std::vector<float>& dx,std::vector<float>& dw) {
    ck(cudaMemcpy(f.data(),r.f,f.size()*sizeof(float),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(dx.data(),r.dx,dx.size()*sizeof(float),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(dw.data(),r.dw,dw.size()*sizeof(float),cudaMemcpyDeviceToHost));
}
static double max_abs(const std::vector<float>& a,const std::vector<float>& b) {
    double m=0;for(size_t i=0;i<a.size();++i)m=std::max(m,(double)std::abs(a[i]-b[i]));return m;
}
static double med(std::vector<double> x) {
    std::sort(x.begin(),x.end());return (x[x.size()/2]+x[(x.size()-1)/2])/2;
}

int main(int argc,char** argv) {
    int repeats=51,warmup=10;
    bool profile=false;
    std::string output="experiments/nirajan_experiments/03_pytorch_stream_overlap/results/fused_mlp_comparison.csv";
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--repeats")&&i+1<argc) repeats=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--warmup")&&i+1<argc) warmup=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--output")&&i+1<argc) output=argv[++i];
        else if(!strcmp(argv[i],"--profile")) profile=true;
    }
    half *wf,*xf,*wb,*xb,*dz;
    ck(cudaMalloc(&wf,C*C*sizeof(half)));ck(cudaMalloc(&xf,C*M*sizeof(half)));
    ck(cudaMalloc(&wb,C*C*sizeof(half)));ck(cudaMalloc(&xb,C*M*sizeof(half)));
    ck(cudaMalloc(&dz,C*M*sizeof(half)));
    init_half<<<(C*C+255)/256,256>>>(wf,C*C,1);
    init_half<<<(C*M+255)/256,256>>>(xf,C*M,2);
    init_half<<<(C*C+255)/256,256>>>(wb,C*C,3);
    init_half<<<(C*M+255)/256,256>>>(xb,C*M,4);
    init_half<<<(C*M+255)/256,256>>>(dz,C*M,5);
    Results separate,fused;
    for(auto* r:{&separate,&fused}) {
        ck(cudaMalloc(&r->f,C*M*sizeof(float)));
        ck(cudaMalloc(&r->dx,C*M*sizeof(float)));
        ck(cudaMalloc(&r->dw,C*C*sizeof(float)));
    }
    unsigned long long* warp_times;ck(cudaMalloc(&warp_times,CTAS*8*sizeof(unsigned long long)));
    cudaStream_t sf,sb;ck(cudaStreamCreate(&sf));ck(cudaStreamCreate(&sb));
    cudaEvent_t origin,fe,be,done;
    for(auto* e:{&origin,&fe,&be,&done})ck(cudaEventCreate(e));
    auto launch=[&](int mode)->double {
        ck(cudaEventRecord(origin));
        if(mode==2) {
            ck(cudaStreamWaitEvent(sf,origin));
            fp16_fused_recovery_backward_pair<<<CTAS,THREADS,0,sf>>>(
                wf,xf,nullptr,fused.f,true,wb,xb,dz,fused.dx,fused.dw,warp_times,C,M);
            ck(cudaGetLastError());
            ck(cudaEventRecord(done,sf));ck(cudaEventSynchronize(done));
            float ms;ck(cudaEventElapsedTime(&ms,origin,done));return ms;
        }
        ck(cudaStreamWaitEvent(sf,origin));ck(cudaStreamWaitEvent(sb,origin));
        separate_wmma_gemm<<<CTAS,THREADS,0,sf>>>(wf,xf,wb,xb,dz,separate.f,FORWARD);
        ck(cudaGetLastError());ck(cudaEventRecord(fe,sf));
        if(mode==0)ck(cudaStreamWaitEvent(sb,fe));
        separate_wmma_gemm<<<CTAS,THREADS,0,sb>>>(wf,xf,wb,xb,dz,separate.dx,DX);
        ck(cudaGetLastError());
        separate_wmma_gemm<<<CTAS,THREADS,0,sb>>>(wf,xf,wb,xb,dz,separate.dw,DW);
        ck(cudaGetLastError());ck(cudaEventRecord(be,sb));
        ck(cudaEventSynchronize(fe));ck(cudaEventSynchronize(be));
        float f,b;ck(cudaEventElapsedTime(&f,origin,fe));ck(cudaEventElapsedTime(&b,origin,be));
        return std::max(f,b);
    };
    for(int i=0;i<warmup;++i)for(int mode=0;mode<3;++mode)launch(mode);
    launch(0);launch(2);
    std::vector<float> sfwd(C*M),sdx(C*M),sdw(C*C),ffwd(C*M),fdx(C*M),fdw(C*C);
    copy_results(separate,sfwd,sdx,sdw);copy_results(fused,ffwd,fdx,fdw);
    double ef=max_abs(sfwd,ffwd),ex=max_abs(sdx,fdx),ew=max_abs(sdw,fdw);
    printf("VALIDATION max_abs forward %.9g dX %.9g dW %.9g\n",ef,ex,ew);
    if(ef>1e-3||ex>1e-3||ew>1e-3) {fprintf(stderr,"Validation failed\n");return 2;}
    std::vector<unsigned long long> clocks(CTAS*8);
    ck(cudaMemcpy(clocks.data(),warp_times,clocks.size()*sizeof(clocks[0]),cudaMemcpyDeviceToHost));
    std::vector<double> warp_overlaps;
    for(int block=0;block<CTAS;++block) {
        auto* t=clocks.data()+block*8;
        auto forward_start=std::min(t[0],t[2]),forward_end=std::max(t[1],t[3]);
        auto backward_start=std::min(t[4],t[6]),backward_end=std::max(t[5],t[7]);
        auto overlap=std::min(forward_end,backward_end)>std::max(forward_start,backward_start)
            ?std::min(forward_end,backward_end)-std::max(forward_start,backward_start):0;
        warp_overlaps.push_back((double)overlap);
    }
    printf("FUSED_WARP_INTERVAL_OVERLAP median %.0f SM cycles, positive %d/%d blocks\n",
        med(warp_overlaps),(int)std::count_if(warp_overlaps.begin(),warp_overlaps.end(),
        [](double v){return v>0;}),CTAS);
    if(profile) {
        for(int mode=0;mode<3;++mode) {
            const char* name=mode==0?"SERIAL separate WMMA":mode==1?"TWO STREAMS separate WMMA":"FUSED one kernel WMMA";
            nvtxRangePushA(name);double ms=launch(mode);nvtxRangePop();
            printf("PROFILE %s %.4f ms\n",name,ms);
        }
        return 0;
    }
    std::ofstream file(output);
    file<<"round,mode,gpu_ms\n";
    std::vector<double> values[3];
    for(int i=0;i<repeats;++i)for(int offset=0;offset<3;++offset) {
        int mode=(i+offset)%3;
        double ms=launch(mode);values[mode].push_back(ms);
        file<<i+1<<','<<(mode==0?"serial":mode==1?"two_streams":"fused")<<','<<ms<<'\n';
    }
    file.close();
    for(int mode=0;mode<3;++mode)
        printf("MEDIAN %s %.4f ms (%d rounds)\n",mode==0?"serial":mode==1?"two_streams":"fused",med(values[mode]),repeats);
    printf("FUSED_MINUS_TWO_STREAMS %.4f ms\n",med(values[2])-med(values[1]));
    return 0;
}
