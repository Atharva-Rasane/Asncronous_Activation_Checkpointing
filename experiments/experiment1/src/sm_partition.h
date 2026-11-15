// CUDA 12.4 Driver API spatial SM partitions. Resources share the primary context.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>
__global__ void partition_smid_probe(unsigned* ids) {
    unsigned smid;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
    if(threadIdx.x==0 && smid<1024) atomicExch(ids+smid,1);
    unsigned long long begin=clock64();
    while(clock64()-begin<10000) {}
}
inline void driver_check(CUresult result,const char* operation) {
    if(result!=CUDA_SUCCESS) {
        const char* name=nullptr;cuGetErrorName(result,&name);
        fprintf(stderr,"%s failed: %s (%d)\n",operation,name?name:"unknown",result);std::exit(1);
    }
}
#define DRIVER_CHECK(call) driver_check((call),#call)
struct SmPartition {
    CUcontext primary{},compute_context{},recovery_context{};
    CUgreenCtx compute_green{},recovery_green{};
    cudaStream_t compute_stream{},recovery_stream{};
    unsigned compute_sms=0,recovery_sms=0;
    unsigned reserved_sms=0,shared_sms=0,exclusive_recovery_sms=0;
    bool hybrid=false,priority_only=false;
    int backward_priority=0,recovery_priority=0;
    unsigned observed_compute=0,observed_recovery=0;
    void verify_smids() {
        unsigned* device_ids;cudaCheck(cudaMalloc((void**)&device_ids,1024*sizeof(unsigned)));
        unsigned compute_ids[1024]{},recovery_ids[1024]{};
        for(int kind=0;kind<2;++kind) {
            cudaCheck(cudaMemset(device_ids,0,1024*sizeof(unsigned)));cudaCheck(cudaDeviceSynchronize());
            auto stream=kind ? recovery_stream : compute_stream;
            partition_smid_probe<<<2048,64,0,stream>>>(device_ids);
            cudaCheck(cudaGetLastError());cudaCheck(cudaStreamSynchronize(stream));
            cudaCheck(cudaMemcpy(kind ? recovery_ids : compute_ids,device_ids,1024*sizeof(unsigned),cudaMemcpyDeviceToHost));
        }
        for(int i=0;i<1024;++i) {
            observed_compute+=compute_ids[i];observed_recovery+=recovery_ids[i];
            if(compute_ids[i] && recovery_ids[i]) ++shared_sms;
            if(recovery_ids[i] && !compute_ids[i]) ++exclusive_recovery_sms;
        }
        cudaCheck(cudaFree(device_ids));
        if(observed_compute!=compute_sms || observed_recovery!=recovery_sms) {
            fprintf(stderr,"SM probe did not visit exactly the provisioned SM counts\n");std::exit(1);
        }
        if((hybrid && (shared_sms!=compute_sms || exclusive_recovery_sms!=reserved_sms)) ||
           (priority_only && (shared_sms!=compute_sms || exclusive_recovery_sms!=0)) ||
           (!hybrid && !priority_only && shared_sms!=0)) {
            fprintf(stderr,"Physical SM layout does not match requested policy\n");std::exit(1);
        }
        printf("Verified physical SM IDs: backward %u, recovery %u, shared %u, recovery-only %u\n",
               observed_compute,observed_recovery,shared_sms,exclusive_recovery_sms);
    }
    explicit SmPartition(unsigned requested,bool hybrid_=false,bool priority_only_=false) : hybrid(hybrid_),priority_only(priority_only_) {
        DRIVER_CHECK(cuCtxGetCurrent(&primary));
        CUdevice device;DRIVER_CHECK(cuCtxGetDevice(&device));
        CUdevResource whole{},part{},remaining{};
        DRIVER_CHECK(cuDeviceGetDevResource(device,&whole,CU_DEV_RESOURCE_TYPE_SM));
        if(priority_only) {
            compute_sms=recovery_sms=whole.sm.smCount;
            compute_context=recovery_context=primary;
        } else {
            unsigned groups=1;
            DRIVER_CHECK(cuDevSmResourceSplitByCount(&part,&groups,&whole,&remaining,0,requested));
            reserved_sms=part.sm.smCount;
            recovery_sms=hybrid ? whole.sm.smCount : part.sm.smCount;
            compute_sms=remaining.sm.smCount;
            if(groups!=1 || !recovery_sms || !compute_sms) {fprintf(stderr,"Invalid SM split\n");std::exit(1);}
            CUdevResourceDesc rd{},cd{};
            DRIVER_CHECK(cuDevResourceGenerateDesc(&rd,hybrid ? &whole : &part,1));
            DRIVER_CHECK(cuDevResourceGenerateDesc(&cd,&remaining,1));
            DRIVER_CHECK(cuGreenCtxCreate(&recovery_green,rd,device,CU_GREEN_CTX_DEFAULT_STREAM));
            DRIVER_CHECK(cuGreenCtxCreate(&compute_green,cd,device,CU_GREEN_CTX_DEFAULT_STREAM));
            DRIVER_CHECK(cuCtxFromGreenCtx(&recovery_context,recovery_green));
            DRIVER_CHECK(cuCtxFromGreenCtx(&compute_context,compute_green));
        }
        int least_priority,greatest_priority;
        cudaCheck(cudaDeviceGetStreamPriorityRange(&least_priority,&greatest_priority));
        backward_priority=(hybrid || priority_only) ? greatest_priority : 0;
        recovery_priority=(hybrid || priority_only) ? least_priority : 0;
        DRIVER_CHECK(cuCtxSetCurrent(recovery_context));
        cudaCheck(cudaStreamCreateWithPriority(&recovery_stream,cudaStreamNonBlocking,recovery_priority));
        DRIVER_CHECK(cuCtxSetCurrent(compute_context));
        cudaCheck(cudaStreamCreateWithPriority(&compute_stream,cudaStreamNonBlocking,backward_priority));
        DRIVER_CHECK(cuCtxSetCurrent(primary));
        int observed_priority;
        cudaCheck(cudaStreamGetPriority(compute_stream,&observed_priority));
        if(observed_priority!=backward_priority) {fprintf(stderr,"Backward priority mismatch\n");std::exit(1);}
        cudaCheck(cudaStreamGetPriority(recovery_stream,&observed_priority));
        if(observed_priority!=recovery_priority) {fprintf(stderr,"Recovery priority mismatch\n");std::exit(1);}
        CUgreenCtx observed{};
        DRIVER_CHECK(cuStreamGetGreenCtx((CUstream)recovery_stream,&observed));
        if(observed!=recovery_green) {fprintf(stderr,"Recovery stream is not partitioned\n");std::exit(1);}
        DRIVER_CHECK(cuStreamGetGreenCtx((CUstream)compute_stream,&observed));
        if(observed!=compute_green) {fprintf(stderr,"Backward stream is not partitioned\n");std::exit(1);}
        printf("SM partition: recovery %u, backward %u (device %u)\n",recovery_sms,compute_sms,whole.sm.smCount);
        verify_smids();
    }
    ~SmPartition() {
        DRIVER_CHECK(cuCtxSetCurrent(primary));
        cudaCheck(cudaStreamSynchronize(compute_stream));
        cudaCheck(cudaStreamSynchronize(recovery_stream));
        cudaCheck(cudaStreamDestroy(compute_stream));cudaCheck(cudaStreamDestroy(recovery_stream));
        if(compute_green) DRIVER_CHECK(cuGreenCtxDestroy(compute_green));
        if(recovery_green) DRIVER_CHECK(cuGreenCtxDestroy(recovery_green));
    }
};
