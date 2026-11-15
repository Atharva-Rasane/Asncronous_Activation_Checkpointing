// Repeated Dense -> GELU layers; BF16 or native FP8-forward/FP16-backward.
// No embeddings, attention, normalization, bias, or output head.
#define TESTING
#include "llm.c/train_gpt2.cu"
#ifdef ENABLE_FP16_SIMT_RECOVERY
#include "hybrid_reconstruction.cuh"
#endif
#include "sm_partition.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <vector>
#ifdef ENABLE_FP8_FORWARD
#include "fp8_forward.cuh"
static constexpr const char* tensor_precision="E4M3 FP8 forward GEMMs; FP16 backward GEMMs and stored tensors; FP32 accumulation; loss scale 1024";
#else
#ifdef ENABLE_FP32
static constexpr const char* tensor_precision="FP32 weights, activations, gradients and GEMMs; TF32 disabled";
static int fp32_recovery_chunk_rows=0;
#elif defined(ENABLE_FP16_SIMT_RECOVERY)
static constexpr const char* tensor_precision="FP16 storage and GEMMs; FP32 accumulation; CUDA-core FP16 recovery, tensor-core FP16 backward; loss scale 1024";
#else
static constexpr const char* tensor_precision="BF16 tensors; FP32 GEMM accumulation";
#endif
#endif
#if defined(ENABLE_FP8_FORWARD) || defined(ENABLE_FP16_SIMT_RECOVERY)
static constexpr float terminal_loss_scale=1024.0f;
#else
static constexpr float terminal_loss_scale=1.0f;
#endif

struct Buffers {
    std::vector<void*> pointers;
    template<class T> T* get(size_t count) {
        T* p;
        cudaCheck(cudaMalloc((void**)&p,count*sizeof(T)));
        pointers.push_back(p);
        return p;
    }
    ~Buffers() { for(auto p:pointers) cudaCheck(cudaFree(p)); }
};

__device__ unsigned mix_bits(unsigned x) {
    x^=x>>16; x*=0x7feb352dU; x^=x>>15; x*=0x846ca68bU; x^=x>>16;
    return x;
}
__global__ void initialize_values(floatX* out,size_t count,unsigned seed,float scale) {
    for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=(size_t)gridDim.x*blockDim.x) {
        unsigned h=mix_bits((unsigned)i+seed);
        out[i]=(floatX)(((h>>8)*(1.0f/16777216.0f)*2.0f-1.0f)*scale);
    }
}
__global__ void fill_terminal_gradient(floatX* out,size_t count) {
    for(size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=(size_t)gridDim.x*blockDim.x)
        out[i]=(floatX)(terminal_loss_scale/count);
}

struct Context {
    cudaStream_t stream;
    cublasLtHandle_t handle;
    void* workspace;
#ifdef ENABLE_FP8_FORWARD
    Fp8Matmul* fp8=nullptr;
    Fp16MatmulPlan *input_gradient=nullptr,*weight_gradient=nullptr;
    void configure(Fp8Weights& weights,int width,int rows,bool simt=false) {
        fp8=new Fp8Matmul(weights,handle,workspace,width,rows,simt);
        input_gradient=new Fp16MatmulPlan(handle,workspace,width,rows,width,false,false);
        weight_gradient=new Fp16MatmulPlan(handle,workspace,width,width,rows,false,true);
    }
#endif
    Context(Buffers& b,cudaStream_t s):stream(s) {
        cublasCheck(cublasLtCreate(&handle));
        workspace=b.get<char>(cublaslt_workspace_size);
    }
    void select() { cublaslt_handle=handle;cublaslt_workspace=workspace; }
    ~Context() {
#ifdef ENABLE_FP8_FORWARD
        delete fp8;
        delete input_gradient;delete weight_gradient;
#endif
        cublasCheck(cublasLtDestroy(handle));
    }
};

static const char* mode_names[]={"base","sync","async"};

struct IdenticalRunner {
    int mode,L,C,M;
    size_t n,weight_stride;
    floatX *weights,*weight_grads,*x,*temporary_output;
    std::array<floatX*,2> gradient,slots;
    std::vector<floatX*> saved;
    Buffers buffers;
    cudaStream_t stream,recovery_stream;
    SmPartition* partition=nullptr;
    Context *compute,*recovery;
    std::array<cudaEvent_t,2> ready,consumed;
    cudaEvent_t begin,forward_done,done;
    float forward_ms=0,backward_ms=0;
    int replay_count=0;
    int lookahead=1;
#ifdef ENABLE_FP8_FORWARD
    Fp8Weights* fp8_weights;
#endif
    IdenticalRunner(int mode_,int layers,int width,int tokens,floatX* w,floatX* dw,SmPartition* partition_=nullptr):
        mode(mode_),L(layers),C(width),M(tokens),n((size_t)tokens*width),
        weight_stride((size_t)width*width),weights(w),weight_grads(dw) {
        cudaCheck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        partition=mode==2 ? partition_ : nullptr;
        if(partition) recovery_stream=partition->recovery_stream;
        else cudaCheck(cudaStreamCreateWithFlags(&recovery_stream,cudaStreamNonBlocking));
        compute=new Context(buffers,stream);recovery=new Context(buffers,recovery_stream);
#ifdef ENABLE_FP8_FORWARD
        fp8_weights=new Fp8Weights(weights,L,C);
        compute->configure(*fp8_weights,C,M);
        recovery->configure(*fp8_weights,C,M,
#ifdef ENABLE_CUDA_CORE_FORWARD
                            mode==2
#else
                            false
#endif
                            );
#endif
        x=buffers.get<floatX>((L+1)*n);
        temporary_output=buffers.get<floatX>(n);
        for(int i=0;i<2;++i) {
            gradient[i]=buffers.get<floatX>(n);
            slots[i]=buffers.get<floatX>(n);
            cudaCheck(cudaEventCreateWithFlags(&ready[i],cudaEventDisableTiming));
            cudaCheck(cudaEventCreateWithFlags(&consumed[i],cudaEventDisableTiming));
        }
        saved.resize(L,nullptr);
        for(int l=0;l<L;++l) if(mode==0 || l%2) saved[l]=buffers.get<floatX>(n);
        cudaCheck(cudaEventCreate(&begin));
        cudaCheck(cudaEventCreate(&forward_done));
        cudaCheck(cudaEventCreate(&done));
        set_input(0);
    }
    void set_input(unsigned variant) {
        initialize_values<<<256,256,0,stream>>>(x,n,1009+variant*7919,1.0f);
        cudaCheck(cudaGetLastError());
        cudaCheck(cudaStreamSynchronize(stream));
    }
    void forward(int l,floatX* z,floatX* output,Context& context) {
        NvtxRange range("Forward",l);
        context.select();
#ifdef ENABLE_FP8_FORWARD
#ifdef ENABLE_HYBRID_RECONSTRUCTION
        if(mode==2 && &context==recovery) context.fp8->forward_hybrid(l,x+l*n,z,context.stream);
        else
#else
#ifdef ENABLE_CUDA_CORE_FORWARD
        if(mode==2 && &context==recovery) context.fp8->forward_simt(l,x+l*n,z,context.stream);
        else
#endif
#endif
        context.fp8->forward(l,x+l*n,z,context.stream);
#else
#ifdef ENABLE_FP16_SIMT_RECOVERY
        if(mode==2 && &context==recovery) {
#ifdef ENABLE_FP16_SIMT_RECOVERY_SMALL_TILE
            launch_reconstruction_half<SmallTileSimtGemm>(weights+l*weight_stride,x+l*n,z,C,M,0,context.stream);
#elif defined(ENABLE_FP16_SIMT_RECOVERY_LARGE_TILE)
            launch_reconstruction_half<LargeTileSimtGemm>(weights+l*weight_stride,x+l*n,z,C,M,0,context.stream);
#else
            launch_reconstruction_half<HybridSimtGemm>(weights+l*weight_stride,x+l*n,z,C,M,0,context.stream);
#endif
        } else
#endif
#ifdef ENABLE_FP32
        if(mode==2 && &context==recovery && fp32_recovery_chunk_rows>0) {
            for(int row=0;row<M;row+=fp32_recovery_chunk_rows) {
                int count=std::min(fp32_recovery_chunk_rows,M-row);
                matmul_cublaslt(z+(size_t)row*C,weights+l*weight_stride,x+l*n+(size_t)row*C,nullptr,
                               C,count,C,context.stream,true,false,0,0,0,0,false,nullptr,false,
#ifdef ENABLE_FP32_TF32_BACKWARD
                               true
#else
                               false
#endif
                               );
            }
        } else
#endif
            matmul_cublaslt(z,weights+l*weight_stride,x+l*n,nullptr,
                           C,M,C,context.stream,true,false,0,0,0,0,false,nullptr,false,
#ifdef ENABLE_FP32_TF32_BACKWARD
                           true
#else
                           false
#endif
                           );
#endif
        gelu_forward(output,z,(int)n,context.stream);
    }
    void backward(int l,floatX* z,floatX* incoming,floatX* outgoing,Context& context) {
        context.select();
        gelu_backward_inplace(incoming,z,(int)n,context.stream);
#ifdef ENABLE_FP8_FORWARD
        context.input_gradient->multiply(weights+l*weight_stride,incoming,outgoing,context.stream);
        context.weight_gradient->multiply(x+l*n,incoming,weight_grads+l*weight_stride,context.stream);
#else
        matmul_cublaslt(outgoing,weights+l*weight_stride,incoming,nullptr,
                       C,M,C,context.stream,false,false,0,0,0,0,false,nullptr,true);
        matmul_cublaslt(weight_grads+l*weight_stride,x+l*n,incoming,nullptr,
                       C,C,M,context.stream,false,true,0,0,0,0,false,nullptr,true);
#endif
    }
    int slot(int l) { return (l/2)%2; }
    void replay(int l) {
        auto& context=mode==2 ? *recovery : *compute;
        int s=slot(l);
        if(mode==2) cudaCheck(cudaStreamWaitEvent(context.stream,consumed[s],0));
        NvtxRange range("Recovery",l);
        forward(l,slots[s],temporary_output,context);
        cudaCheck(cudaEventRecord(ready[s],context.stream));
        ++replay_count;
    }
    double step() {
        replay_count=0;
        for(auto e:consumed) cudaCheck(cudaEventRecord(e,stream));
        cudaCheck(cudaDeviceSynchronize());
        auto started=std::chrono::steady_clock::now();
        cudaCheck(cudaEventRecord(begin,stream));
        for(int l=0;l<L;++l) forward(l,saved[l] ? saved[l] : slots[0],x+(l+1)*n,*compute);
        cudaCheck(cudaEventRecord(forward_done,stream));
        cudaStream_t full_stream=stream;
        if(partition) {
            stream=partition->compute_stream;
            compute->stream=stream;
            cudaCheck(cudaStreamWaitEvent(stream,forward_done,0));
        }
        if(mode==2) {
            cudaCheck(cudaStreamWaitEvent(recovery_stream,forward_done,0));
            replay(L-2);
            if(lookahead==2 && L>=4) replay(L-4);
        }
        compute->select();
        fill_terminal_gradient<<<256,256,0,stream>>>(gradient[0],n);
        int current=0;
        for(int l=L-1;l>=0;--l) {
            if(mode && l%2==0) {
                if(mode==1) replay(l);
                cudaCheck(cudaStreamWaitEvent(stream,ready[slot(l)],0));
            }
            NvtxRange range("Backward",l);
            backward(l,saved[l] ? saved[l] : slots[slot(l)],gradient[current],gradient[1-current],*compute);
            current=1-current;
            if(mode==2 && l%2==0) {
                cudaCheck(cudaEventRecord(consumed[slot(l)],stream));
                int next=l-2*lookahead;
                if(next>=0) replay(next);
            }
        }
        cudaCheck(cudaEventRecord(done,stream));
        cudaCheck(cudaDeviceSynchronize());
        double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        cudaCheck(cudaEventElapsedTime(&forward_ms,begin,forward_done));
        cudaCheck(cudaEventElapsedTime(&backward_ms,forward_done,done));
        stream=full_stream;compute->stream=full_stream;
        if(replay_count!=(mode ? L/2 : 0)) {fprintf(stderr,"Wrong replay count\n");exit(1);}
        return elapsed;
    }
    ~IdenticalRunner() {
        cudaCheck(cudaDeviceSynchronize());
        delete compute;delete recovery;
#ifdef ENABLE_FP8_FORWARD
        delete fp8_weights;
#endif
        for(auto e:ready) cudaCheck(cudaEventDestroy(e));
        for(auto e:consumed) cudaCheck(cudaEventDestroy(e));
        cudaCheck(cudaEventDestroy(begin));cudaCheck(cudaEventDestroy(forward_done));cudaCheck(cudaEventDestroy(done));
        cudaCheck(cudaStreamDestroy(stream));
        if(!partition) cudaCheck(cudaStreamDestroy(recovery_stream));
    }
};

#ifdef ENABLE_FP8_FORWARD
static void check_fp8_forward(IdenticalRunner& run,const std::filesystem::path& output) {
    Buffers reference;
    auto w=reference.get<half>(run.weight_stride),x=reference.get<half>(run.n),z=reference.get<half>(run.n);
    run.forward(0,run.saved[0],run.x+run.n,*run.compute);
    dequantize_fp8<<<(unsigned)CEIL_DIV(run.weight_stride,256),256,0,run.stream>>>(run.fp8_weights->packed,w,run.weight_stride,1.0f/1024);
    dequantize_fp8<<<(unsigned)CEIL_DIV(run.n,256),256,0,run.stream>>>(run.compute->fp8->inputs,x,run.n,1.0f/Fp8Weights::input_multiplier(0));
    cudaCheck(cudaGetLastError());
    Fp16MatmulPlan reference_plan(run.compute->handle,run.compute->workspace,run.C,run.M,run.C,true,false);
    reference_plan.multiply(w,x,z,run.stream);
    cudaCheck(cudaStreamSynchronize(run.stream));
    std::vector<half> expected(run.n),actual(run.n);
    cudaCheck(cudaMemcpy(expected.data(),z,run.n*sizeof(half),cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(actual.data(),run.saved[0],run.n*sizeof(half),cudaMemcpyDeviceToHost));
    double error=0,norm=0,max_error=0;
    for(size_t i=0;i<run.n;++i) {
        double a=(float)actual[i],b=(float)expected[i];
        if(!std::isfinite(a) || !std::isfinite(b)) {fprintf(stderr,"Nonfinite FP8 reference check\n");std::exit(1);}
        double e=a-b;error+=e*e;norm+=b*b;max_error=std::max(max_error,fabs(e));
    }
    double relative=sqrt(error/std::max(norm,1e-30));
    std::ofstream result(output/"forward_reference.json");
    result<<std::setprecision(10)<<"{\"reference\":\"FP16 GEMM on dequantized FP8 operands; FP32 accumulation\","
          <<"\"elements\":"<<run.n<<",\"relative_l2_error\":"<<relative<<",\"max_abs_error\":"<<max_error<<",\"relative_l2_limit\":0.005}\n";
    if(!norm || relative>0.005) {fprintf(stderr,"FP8 reference failed: relative L2 %g\n",relative);std::exit(1);}
    printf("PASS native FP8 vs dequantized FP16 reference: relative L2 %.9g\n",relative);fflush(stdout);
}
#endif

// Only layer zero is executed here; the second allocated layer is unused.
static void calibrate_sms(int width,int tokens,const std::filesystem::path& output) {
    Buffers model;
    size_t parameters=(size_t)2*width*width,n=(size_t)tokens*width,stride=(size_t)width*width;
    auto weights=model.get<floatX>(parameters),grads=model.get<floatX>(parameters);
    initialize_values<<<1024,256>>>(weights,parameters,42,sqrtf(6.0f/width));
    cudaCheck(cudaGetLastError());cudaCheck(cudaDeviceSynchronize());
    IdenticalRunner run(0,2,width,tokens,weights,grads);
    auto prepare=[&](Context& context) {
        fill_terminal_gradient<<<256,256,0,context.stream>>>(run.gradient[0],n);
        cudaCheck(cudaGetLastError());
    };
    auto fwd=[&](Context& context) {run.forward(0,run.saved[0],run.x+n,context);};
    auto bwd=[&](Context& context) {run.backward(0,run.saved[0],run.gradient[0],run.gradient[1],context);};
    auto read=[&](std::vector<floatX>& values) {
        cudaCheck(cudaDeviceSynchronize());
        cudaCheck(cudaMemcpy(values.data(),grads,stride*sizeof(floatX),cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(values.data()+stride,run.gradient[1],n*sizeof(floatX),cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(values.data()+stride+n,run.x+n,n*sizeof(floatX),cudaMemcpyDeviceToHost));
    };
    fwd(*run.compute);prepare(*run.compute);bwd(*run.compute);
    std::vector<floatX> reference(stride+2*n),actual(stride+2*n);
    read(reference);
    for(int i=0;i<32;++i) {fwd(*run.compute);prepare(*run.compute);bwd(*run.compute);}
    cudaCheck(cudaDeviceSynchronize());
    std::ofstream raw(output/"calibration_samples.csv");
    raw<<"trial,position,role,requested_sms,actual_sms,phase,sample,ms\n"<<std::setprecision(10);
    std::ofstream checks(output/"calibration_validation.csv");
    checks<<"trial,requested_sms,actual_sms,gradient_elements,input_gradient_elements,output_elements,exact_mismatches,physical_sm_layout_verified\n";
    cudaEvent_t begin,end;cudaCheck(cudaEventCreate(&begin));cudaCheck(cudaEventCreate(&end));
    std::mt19937 random(42);
    for(int trial=1;trial<=4;++trial) {
        std::vector<int> sizes;
        // Two primary full-device controls bracket randomly ordered partitions.
        for(int sms=4;sms<=deviceProp.multiProcessorCount-4;sms+=2) sizes.push_back(sms);
        std::shuffle(sizes.begin(),sizes.end(),random);
        sizes.insert(sizes.begin(),deviceProp.multiProcessorCount);sizes.push_back(deviceProp.multiProcessorCount);
        for(size_t position=0;position<sizes.size();++position) {
            int requested=sizes[position];
            SmPartition* split=requested==deviceProp.multiProcessorCount ? nullptr : new SmPartition(requested);
            Buffers workspace;
            Context* context=split ? new Context(workspace,split->recovery_stream) : run.compute;
#ifdef ENABLE_FP8_FORWARD
            if(split) context->configure(*run.fp8_weights,width,tokens);
#endif
            int actual_sms=split ? split->recovery_sms : deviceProp.multiProcessorCount;
            fwd(*context);prepare(*context);bwd(*context);read(actual);
            size_t mismatches=0;
            for(size_t i=0;i<actual.size();++i) mismatches+=!std::isfinite((float)actual[i]) || (float)actual[i]!=(float)reference[i];
            checks<<trial<<','<<requested<<','<<actual_sms<<','<<stride<<','<<n<<','<<n<<','<<mismatches<<','<<(split?1:0)<<'\n';
            if(mismatches) {fprintf(stderr,"Calibration gradient/output mismatch at %d SMs: %zu\n",actual_sms,mismatches);std::exit(1);}
            for(int i=0;i<64;++i) {fwd(*context);prepare(*context);bwd(*context);}
            cudaCheck(cudaStreamSynchronize(context->stream));
            double sums[2]{};
            for(int stage=0;stage<3;++stage) {
                Context& measured=stage==1 ? *context : *run.compute;
                int measured_sms=stage==1 ? actual_sms : deviceProp.multiProcessorCount;
                const char* role=stage==1 ? "target" : (stage==0 ? "full_before" : "full_after");
                for(int i=0;i<8;++i) {fwd(measured);prepare(measured);bwd(measured);}
                cudaCheck(cudaStreamSynchronize(measured.stream));
                for(int sample=0;sample<24;++sample) {
                    for(int p=0;p<2;++p) {
                        int phase=(sample+trial+p)%2;
                        if(phase) prepare(measured); // Reset outside the timed interval.
                        cudaCheck(cudaEventRecord(begin,measured.stream));
                        if(phase) bwd(measured);else fwd(measured);
                        cudaCheck(cudaEventRecord(end,measured.stream));cudaCheck(cudaEventSynchronize(end));
                        float ms;cudaCheck(cudaEventElapsedTime(&ms,begin,end));
                        if(stage==1) sums[phase]+=ms;
                        raw<<trial<<','<<position<<','<<role<<','<<requested<<','<<measured_sms<<','<<(phase?"backward":"forward")<<','<<sample+1<<','<<ms<<'\n';
                    }
                }
            }
            printf("Calibration trial %d: %d SMs, forward %.4f, backward %.4f ms\n",trial,actual_sms,sums[0]/24,sums[1]/24);fflush(stdout);
            if(split) {delete context;delete split;}
        }
    }
    cudaCheck(cudaEventDestroy(begin));cudaCheck(cudaEventDestroy(end));
    std::ofstream config(output/"calibration_config.json");
    config<<"{\"width\":"<<width<<",\"tokens\":"<<tokens<<",\"device_sms\":"<<deviceProp.multiProcessorCount
          <<",\"trials\":4,\"samples_per_partition_per_trial\":24,\"single_layer\":true,"
          <<"\"method\":\"Randomized partition order; full-device controls immediately before and after every target allocation; fixed layer-0 inputs and weights; backward incoming gradient reset outside timing; exact parameter/input gradients and output checks for every allocation\"}\n";
}

int main(int argc,char** argv) {
#ifdef ENABLE_FP8_FORWARD
    int layers=24,width=768,tokens=128,rounds=24,steps=10;
#else
    int layers=16,width=2048,tokens=2048,rounds=24,steps=10;
#endif
    bool profile=false,calibrate=false;
    int recovery_sms=0,lookahead=1;
#ifdef ENABLE_FP8_FORWARD
    std::filesystem::path output="experiments/01_native_cuda_checkpointing/results/mixed_precision";
#else
    std::filesystem::path output="experiments/01_native_cuda_checkpointing/results/identical_layers";
#endif
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--layers") && i+1<argc) layers=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--width") && i+1<argc) width=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--tokens") && i+1<argc) tokens=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--rounds") && i+1<argc) rounds=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--steps") && i+1<argc) steps=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--output") && i+1<argc) output=argv[++i];
        else if(!strcmp(argv[i],"--profile-launches")) profile=true;
        else if(!strcmp(argv[i],"--calibrate-sms")) calibrate=true;
        else if(!strcmp(argv[i],"--recovery-sms") && i+1<argc) recovery_sms=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--lookahead") && i+1<argc) lookahead=atoi(argv[++i]);
        else {fprintf(stderr,"Usage: identical_layers.exe [--layers even] [--width N] [--tokens N] [--rounds N] [--steps N] [--output dir] [--recovery-sms N] [--lookahead 1|2] [--calibrate-sms] [--profile-launches]\n");return 1;}
    }
    if(layers<2 || layers%2 || width<64 || width%64 || tokens<64 || tokens%64 || rounds<1 || steps<2) return 1;
    if(lookahead!=1 && lookahead!=2) return 1;
    std::filesystem::create_directories(output);
    char empty[]="",method[]="mpi";
    multi_gpu_config=multi_gpu_config_init(-1,-1,-1,empty,empty,method);
    common_start(false,true);
#ifdef ENABLE_FP8_FORWARD
    if(deviceProp.major*10+deviceProp.minor<89) {fprintf(stderr,"Native FP8 requires compute capability 8.9 or newer\n");return 1;}
#endif
    auto original_handle=cublaslt_handle;auto original_workspace=cublaslt_workspace;
    if(calibrate) {
        calibrate_sms(width,tokens,output);
        cublaslt_handle=original_handle;cublaslt_workspace=original_workspace;
        GPT2 unused;gpt2_init_common(&unused);common_free(unused);return 0;
    }
    if(recovery_sms<0 || recovery_sms>deviceProp.multiProcessorCount-4 || (recovery_sms && recovery_sms<4) || recovery_sms%2) return 1;
    SmPartition* partition=recovery_sms ? new SmPartition(recovery_sms) : nullptr;
    Buffers model;
    size_t parameters=(size_t)layers*width*width,n=(size_t)tokens*width;
    floatX* weights=model.get<floatX>(parameters);
    floatX* grads=model.get<floatX>(parameters);
    initialize_values<<<1024,256>>>(weights,parameters,42,sqrtf(6.0f/width));
    cudaCheck(cudaGetLastError());cudaCheck(cudaDeviceSynchronize());
    std::array<IdenticalRunner*,3> runs;
    for(int mode=0;mode<3;++mode) runs[mode]=new IdenticalRunner(mode,layers,width,tokens,weights,grads,partition);
    runs[2]->lookahead=lookahead;
#ifdef ENABLE_FP8_FORWARD
    check_fp8_forward(*runs[0],output);
#endif
    printf("%d identical Dense -> GELU layers, tokens=%d, width=%d, parameters=%zu\n",layers,tokens,width,parameters);
    fflush(stdout);
    std::ofstream validation(output/"validation.json");
    validation<<"{\"device\":\""<<deviceProp.name<<"\",\"layers\":"<<layers<<",\"width\":"<<width
              <<",\"tokens\":"<<tokens<<",\"parameters\":"<<parameters
              <<",\"async_backward_sms\":"<<(partition?partition->compute_sms:deviceProp.multiProcessorCount)
              <<",\"async_recovery_sms\":"<<(partition?partition->recovery_sms:deviceProp.multiProcessorCount)
              <<",\"disjoint_sm_layout_verified\":"<<(partition?"true":"false")
              <<",\"async_lookahead\":"<<lookahead
              <<",\"checkpoint\":\"even-indexed layers\",\"objective\":\"loss_scale * mean of final output\",\"loss_scale\":"<<terminal_loss_scale
              <<",\"precision\":\""<<tensor_precision<<"\",\"checks\":[";
    std::vector<floatX> reference(parameters+n),actual(parameters+n);
    for(int batch=0;batch<(profile?1:3);++batch) {
        for(int mode=0;mode<3;++mode) {
            runs[mode]->set_input(batch);runs[mode]->step();
            cudaCheck(cudaMemcpy(actual.data(),grads,parameters*sizeof(floatX),cudaMemcpyDeviceToHost));
            cudaCheck(cudaMemcpy(actual.data()+parameters,runs[mode]->x+layers*n,n*sizeof(floatX),cudaMemcpyDeviceToHost));
            if(mode==0) reference=actual;
            size_t mismatches=0;double norm=0;
            for(size_t i=0;i<actual.size();++i) {
                float a=(float)actual[i],b=(float)reference[i];
                mismatches+=!std::isfinite(a) || a!=b;
                if(i<parameters) norm+=(double)b*b;
            }
            if(mismatches || norm==0) {fprintf(stderr,"FAIL %s input %d: %zu mismatches, reference norm %g\n",mode_names[mode],batch,mismatches,norm);return 1;}
            validation<<(batch || mode ? "," : "")<<"{\"mode\":\""<<mode_names[mode]<<"\",\"input\":"<<batch
                      <<",\"gradient_elements\":"<<parameters<<",\"output_elements\":"<<n<<",\"exact_mismatches\":"<<mismatches<<"}";
            printf("PASS %s input %d: %zu exact gradients and %zu outputs\n",mode_names[mode],batch,parameters,n);fflush(stdout);
        }
    }
    validation<<"]}\n";validation.close();
    reference.clear();reference.shrink_to_fit();actual.clear();actual.shrink_to_fit();
    for(int mode=0;mode<3;++mode) {
        runs[mode]->set_input(0);
        for(int i=0;i<(profile?2:10);++i) runs[mode]->step();
    }
    if(profile) {
        cudaCheck(cudaProfilerStart());runs[0]->step();cudaCheck(cudaProfilerStop());
    } else {
        std::ofstream raw(output/"samples.csv");
        raw<<"round,sample,mode,wall_ms,forward_ms,backward_ms\n"<<std::setprecision(10);
        std::array<std::vector<double>,3> wall,forward,backward;
        std::vector<std::array<int,3>> orders;
        std::array<int,3> order={0,1,2};
        do { orders.push_back(order); } while(std::next_permutation(order.begin(),order.end()));
        for(int round=0;round<rounds;++round) {
            for(int mode:orders[round%orders.size()]) for(int sample=0;sample<steps;++sample) {
                double ms=runs[mode]->step();
                wall[mode].push_back(ms);forward[mode].push_back(runs[mode]->forward_ms);backward[mode].push_back(runs[mode]->backward_ms);
                raw<<round+1<<','<<sample+1<<','<<mode_names[mode]<<','<<ms<<','<<runs[mode]->forward_ms<<','<<runs[mode]->backward_ms<<'\n';
            }
            printf("Round %d/%d\n",round+1,rounds);fflush(stdout);
        }
        std::ofstream summary(output/"summary.csv");
        summary<<"mode,samples,wall_ms,wall_std_ms,forward_ms,backward_ms\n"<<std::setprecision(10);
        auto mean=[](const std::vector<double>& x){return std::accumulate(x.begin(),x.end(),0.0)/x.size();};
        for(int mode=0;mode<3;++mode) {
            double avg=mean(wall[mode]),var=0;for(auto x:wall[mode])var+=(x-avg)*(x-avg);
            summary<<mode_names[mode]<<','<<wall[mode].size()<<','<<avg<<','<<sqrt(var/(wall[mode].size()-1))<<','<<mean(forward[mode])<<','<<mean(backward[mode])<<'\n';
            printf("%s: forward %.3f, backward %.3f, wall %.3f ms\n",mode_names[mode],mean(forward[mode]),mean(backward[mode]),avg);
        }
    }
#ifdef ENABLE_FP8_FORWARD
    std::ofstream quantization(output/"quantization.json");
    quantization<<"{\"weight_quantization_multiplier\":1024,\"input_quantization_multiplier\":\"16 * 2^floor(layer/2)\",\"conversion_is_timed\":true,\"modes\":[";
    for(int mode=0;mode<3;++mode) {
        auto* r=runs[mode];
        unsigned long long clipped=0,nonfinite=0,value=0;
        for(auto pointer:{r->fp8_weights->clipped,r->compute->fp8->clipped,r->recovery->fp8->clipped}) {
            cudaCheck(cudaMemcpy(&value,pointer,sizeof(value),cudaMemcpyDeviceToHost));clipped+=value;
        }
        for(auto pointer:{r->fp8_weights->nonfinite,r->compute->fp8->nonfinite,r->recovery->fp8->nonfinite}) {
            cudaCheck(cudaMemcpy(&value,pointer,sizeof(value),cudaMemcpyDeviceToHost));nonfinite+=value;
        }
        quantization<<(mode?",":"")<<"{\"mode\":\""<<mode_names[mode]<<"\",\"clipped_values\":"<<clipped<<",\"nonfinite_values\":"<<nonfinite<<"}";
        if(nonfinite) {fprintf(stderr,"Nonfinite FP8 inputs\n");return 1;}
    }
    quantization<<"]}\n";
#endif
    for(auto r:runs) delete r;
    delete partition;
    cublaslt_handle=original_handle;cublaslt_workspace=original_workspace;
    GPT2 unused;gpt2_init_common(&unused);common_free(unused);
    return 0;
}
