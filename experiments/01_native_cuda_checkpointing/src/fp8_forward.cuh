// Native cuBLASLt E4M3 forward matmul: FP16 output, FP32 accumulation.
// Weights are packed once; activation conversion is included in forward/replay.
#pragma once
#include <cuda_fp8.h>
#ifdef ENABLE_HYBRID_RECONSTRUCTION
#include "hybrid_reconstruction.cuh"
inline int hybrid_simt_percent=50;
#endif

struct Fp16MatmulPlan {
    cublasLtHandle_t handle;
    void* workspace;
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t a,b,c,d;
    cublasLtMatmulAlgo_t algorithm;
    Fp16MatmulPlan(cublasLtHandle_t h,void* ws,int m,int n,int k,bool ta,bool tb,
                   cublasComputeType_t compute_type=CUBLAS_COMPUTE_32F):handle(h),workspace(ws) {
        cublasCheck(cublasLtMatmulDescCreate(&operation,compute_type,CUDA_R_32F));
        auto trans_a=ta?CUBLAS_OP_T:CUBLAS_OP_N,trans_b=tb?CUBLAS_OP_T:CUBLAS_OP_N;
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSA,&trans_a,sizeof(trans_a)));
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSB,&trans_b,sizeof(trans_b)));
        cublasCheck(cublasLtMatrixLayoutCreate(&a,CUDA_R_16F,ta?k:m,ta?m:k,ta?k:m));
        cublasCheck(cublasLtMatrixLayoutCreate(&b,CUDA_R_16F,tb?n:k,tb?k:n,tb?n:k));
        cublasCheck(cublasLtMatrixLayoutCreate(&c,CUDA_R_16F,m,n,m));
        cublasCheck(cublasLtMatrixLayoutCreate(&d,CUDA_R_16F,m,n,m));
        cublasLtMatmulPreference_t preference;
        cublasCheck(cublasLtMatmulPreferenceCreate(&preference));
        cublasCheck(cublasLtMatmulPreferenceSetAttribute(preference,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &cublaslt_workspace_size,sizeof(cublaslt_workspace_size)));
        cublasLtMatmulHeuristicResult_t result{};
        int returned=0;
        cublasCheck(cublasLtMatmulAlgoGetHeuristic(handle,operation,a,b,c,d,preference,1,&result,&returned));
        cublasCheck(cublasLtMatmulPreferenceDestroy(preference));
        if(!returned || result.state!=CUBLAS_STATUS_SUCCESS) {fprintf(stderr,"No FP16 backward algorithm\n");std::exit(1);}
        algorithm=result.algo;
    }
    void multiply(const half* lhs,const half* rhs,half* output,cudaStream_t stream) {
        float alpha=1.0f,beta=0.0f;
        cublasCheck(cublasLtMatmul(handle,operation,&alpha,lhs,a,rhs,b,&beta,output,c,output,d,
                                 &algorithm,workspace,cublaslt_workspace_size,stream));
    }
    ~Fp16MatmulPlan() {
        cublasCheck(cublasLtMatmulDescDestroy(operation));
        cublasCheck(cublasLtMatrixLayoutDestroy(a));cublasCheck(cublasLtMatrixLayoutDestroy(b));
        cublasCheck(cublasLtMatrixLayoutDestroy(c));cublasCheck(cublasLtMatrixLayoutDestroy(d));
    }
};

__global__ void quantize_fp8(const half* input,__nv_fp8_e4m3* output,size_t count,float multiplier,
                            unsigned long long* clipped,unsigned long long* nonfinite) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) {
        float v=__half2float(input[i])*multiplier;
        if(!isfinite(v)) atomicAdd(nonfinite,1ULL);
        else if(fabsf(v)>448.0f) atomicAdd(clipped,1ULL);
        output[i]=__nv_fp8_e4m3(v);
    }
}

__global__ void dequantize_fp8(const __nv_fp8_e4m3* input,half* output,size_t count,float scale) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) output[i]=__float2half((float)input[i]*scale);
}

struct Fp8Weights {
    __nv_fp8_e4m3* packed;
    float* dequant;
    unsigned long long *clipped,*nonfinite;
    int width,layers;
    static float input_multiplier(int layer) {return std::ldexp(16.0f,layer/2);}
    Fp8Weights(const half* weights,int layer_count,int channels):width(channels),layers(layer_count) {
        size_t count=(size_t)layers*channels*channels;
        cudaCheck(cudaMalloc((void**)&packed,count*sizeof(__nv_fp8_e4m3)));
        cudaCheck(cudaMalloc((void**)&dequant,(layers+1)*sizeof(float)));
        cudaCheck(cudaMalloc((void**)&clipped,sizeof(unsigned long long)));
        cudaCheck(cudaMalloc((void**)&nonfinite,sizeof(unsigned long long)));
        cudaCheck(cudaMemset(clipped,0,sizeof(unsigned long long)));
        cudaCheck(cudaMemset(nonfinite,0,sizeof(unsigned long long)));
        std::vector<float> scales(layers+1);
        scales[0]=1.0f/1024.0f;
        for(int l=0;l<layers;++l) scales[l+1]=1.0f/input_multiplier(l);
        cudaCheck(cudaMemcpy(dequant,scales.data(),scales.size()*sizeof(float),cudaMemcpyHostToDevice));
        quantize_fp8<<<(unsigned)CEIL_DIV(count,256),256>>>(weights,packed,count,1024.0f,clipped,nonfinite);
        cudaCheck(cudaGetLastError());cudaCheck(cudaDeviceSynchronize());
    }
    ~Fp8Weights() {cudaCheck(cudaFree(packed));cudaCheck(cudaFree(dequant));cudaCheck(cudaFree(clipped));cudaCheck(cudaFree(nonfinite));}
};

struct Fp8Matmul {
    Fp8Weights& weights;
    cublasLtHandle_t handle;
    void* workspace;
    __nv_fp8_e4m3* inputs;
    unsigned long long *clipped,*nonfinite;
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t a,b,c,d;
    cublasLtMatmulAlgo_t algorithm;
    size_t count;
    half *simt_weights=nullptr,*simt_input=nullptr;
    Fp16MatmulPlan* simt_plan=nullptr;
#ifdef ENABLE_HYBRID_RECONSTRUCTION
    cudaStream_t hybrid_stream=nullptr;
    cudaEvent_t hybrid_fork=nullptr,hybrid_join=nullptr;
#endif
    Fp8Matmul(Fp8Weights& w,cublasLtHandle_t h,void* ws,int channels,int rows,bool enable_simt=false):
        weights(w),handle(h),workspace(ws),count((size_t)rows*channels) {
        cudaCheck(cudaMalloc((void**)&inputs,count*sizeof(__nv_fp8_e4m3)));
        cudaCheck(cudaMalloc((void**)&clipped,sizeof(unsigned long long)));
        cudaCheck(cudaMalloc((void**)&nonfinite,sizeof(unsigned long long)));
        cudaCheck(cudaMemset(clipped,0,sizeof(unsigned long long)));
        cudaCheck(cudaMemset(nonfinite,0,sizeof(unsigned long long)));
        cublasCheck(cublasLtMatmulDescCreate(&operation,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        auto trans=CUBLAS_OP_T,normal=CUBLAS_OP_N;
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSB,&normal,sizeof(normal)));
        const float* scale_a=weights.dequant;
        const float* scale_b=weights.dequant+1;
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&scale_a,sizeof(scale_a)));
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&scale_b,sizeof(scale_b)));
        cublasCheck(cublasLtMatrixLayoutCreate(&a,CUDA_R_8F_E4M3,channels,channels,channels));
        cublasCheck(cublasLtMatrixLayoutCreate(&b,CUDA_R_8F_E4M3,channels,rows,channels));
        cublasCheck(cublasLtMatrixLayoutCreate(&c,CUDA_R_16F,channels,rows,channels));
        cublasCheck(cublasLtMatrixLayoutCreate(&d,CUDA_R_16F,channels,rows,channels));
        cublasLtMatmulPreference_t preference;
        cublasCheck(cublasLtMatmulPreferenceCreate(&preference));
        cublasCheck(cublasLtMatmulPreferenceSetAttribute(preference,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &cublaslt_workspace_size,sizeof(cublaslt_workspace_size)));
        cublasLtMatmulHeuristicResult_t result{};
        int returned=0;
        cublasCheck(cublasLtMatmulAlgoGetHeuristic(handle,operation,a,b,c,d,preference,1,&result,&returned));
        cublasCheck(cublasLtMatmulPreferenceDestroy(preference));
        if(!returned || result.state!=CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr,"No native FP8 algorithm for %d x %d x %d on this GPU\n",channels,rows,channels);
            std::exit(1);
        }
        algorithm=result.algo;
#ifdef ENABLE_CUDA_CORE_FORWARD
        if(enable_simt) {
            size_t weight_count=(size_t)weights.layers*channels*channels;
            cudaCheck(cudaMalloc((void**)&simt_weights,weight_count*sizeof(half)));
            cudaCheck(cudaMalloc((void**)&simt_input,count*sizeof(half)));
            dequantize_fp8<<<(unsigned)CEIL_DIV(weight_count,256),256>>>(weights.packed,simt_weights,weight_count,1.0f/1024.0f);
            cudaCheck(cudaGetLastError());
            cudaCheck(cudaDeviceSynchronize());
#ifndef ENABLE_HYBRID_RECONSTRUCTION
            simt_plan=new Fp16MatmulPlan(handle,workspace,channels,rows,channels,true,false,CUBLAS_COMPUTE_32F_PEDANTIC);
#else
            cudaCheck(cudaStreamCreateWithFlags(&hybrid_stream,cudaStreamNonBlocking));
            cudaCheck(cudaEventCreateWithFlags(&hybrid_fork,cudaEventDisableTiming));
            cudaCheck(cudaEventCreateWithFlags(&hybrid_join,cudaEventDisableTiming));
#endif
        }
#endif
    }
    void forward(int layer,const half* x,half* z,cudaStream_t stream) {
        quantize_fp8<<<(unsigned)CEIL_DIV(count,256),256,0,stream>>>(x,inputs,count,Fp8Weights::input_multiplier(layer),clipped,nonfinite);
        cudaCheck(cudaGetLastError());
        const float* scale_b=weights.dequant+1+layer;
        cublasCheck(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&scale_b,sizeof(scale_b)));
        float alpha=1.0f,beta=0.0f;
        cublasCheck(cublasLtMatmul(handle,operation,&alpha,
                                 weights.packed+(size_t)layer*weights.width*weights.width,a,
                                 inputs,b,&beta,z,c,z,d,&algorithm,
                                 workspace,cublaslt_workspace_size,stream));
    }
    void forward_simt(int layer,const half* x,half* z,cudaStream_t stream) {
        if(!simt_plan) {fprintf(stderr,"SIMT forward plan unavailable\n");std::exit(1);}
        quantize_fp8<<<(unsigned)CEIL_DIV(count,256),256,0,stream>>>(x,inputs,count,Fp8Weights::input_multiplier(layer),clipped,nonfinite);
        cudaCheck(cudaGetLastError());
        dequantize_fp8<<<(unsigned)CEIL_DIV(count,256),256,0,stream>>>(inputs,simt_input,count,
                                                             1.0f/Fp8Weights::input_multiplier(layer));
        cudaCheck(cudaGetLastError());
        simt_plan->multiply(simt_weights+(size_t)layer*weights.width*weights.width,simt_input,z,stream);
    }
#ifdef ENABLE_HYBRID_RECONSTRUCTION
    void forward_hybrid(int layer,const half* x,half* z,cudaStream_t stream) {
        if(!hybrid_stream) {fprintf(stderr,"Hybrid recovery unavailable\n");std::exit(1);}
        if(hybrid_simt_percent==0) {forward(layer,x,z,stream);return;}
        int rows=(int)(count/weights.width);
        int simt_rows=(int)std::lround((double)rows*hybrid_simt_percent/100.0/8.0)*8;
        simt_rows=std::max(8,std::min(rows,simt_rows));
        int tensor_rows=rows-simt_rows;
        quantize_fp8<<<(unsigned)CEIL_DIV(count,256),256,0,stream>>>(x,inputs,count,
                            Fp8Weights::input_multiplier(layer),clipped,nonfinite);
        cudaCheck(cudaGetLastError());
        dequantize_fp8<<<(unsigned)CEIL_DIV(count,256),256,0,stream>>>(inputs,simt_input,count,
                                            1.0f/Fp8Weights::input_multiplier(layer));
        cudaCheck(cudaGetLastError());
        cudaCheck(cudaEventRecord(hybrid_fork,stream));
        cudaCheck(cudaStreamWaitEvent(hybrid_stream,hybrid_fork,0));
        const half* w=simt_weights+(size_t)layer*weights.width*weights.width;
        launch_reconstruction_half<HybridSimtGemm>(w,simt_input,z,weights.width,simt_rows,tensor_rows,hybrid_stream);
        if(tensor_rows) launch_reconstruction_half<HybridTensorGemm>(w,simt_input,z,weights.width,tensor_rows,0,stream);
        cudaCheck(cudaEventRecord(hybrid_join,hybrid_stream));
        cudaCheck(cudaStreamWaitEvent(stream,hybrid_join,0));
    }
#endif
    ~Fp8Matmul() {
#ifdef ENABLE_HYBRID_RECONSTRUCTION
        if(hybrid_stream) cudaCheck(cudaStreamDestroy(hybrid_stream));
        if(hybrid_fork) cudaCheck(cudaEventDestroy(hybrid_fork));
        if(hybrid_join) cudaCheck(cudaEventDestroy(hybrid_join));
#endif
        delete simt_plan;
        if(simt_weights) cudaCheck(cudaFree(simt_weights));
        if(simt_input) cudaCheck(cudaFree(simt_input));
        cublasCheck(cublasLtMatmulDescDestroy(operation));
        cublasCheck(cublasLtMatrixLayoutDestroy(a));cublasCheck(cublasLtMatrixLayoutDestroy(b));
        cublasCheck(cublasLtMatrixLayoutDestroy(c));cublasCheck(cublasLtMatrixLayoutDestroy(d));
        cudaCheck(cudaFree(inputs));cudaCheck(cudaFree(clipped));cudaCheck(cudaFree(nonfinite));
    }
};
