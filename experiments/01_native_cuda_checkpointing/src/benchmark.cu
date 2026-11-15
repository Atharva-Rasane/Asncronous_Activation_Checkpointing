// GPT-2 activation-checkpoint experiment using llm.c's MIT-licensed CUDA kernels.
// All modes share forward/backward kernels; only activation storage and recovery scheduling differ.
#define TESTING
#include "llm.c/train_gpt2.cu"
#include "sm_partition.h"
#include <array>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <vector>

static size_t allocated_bytes = 0;
template<class T> T* allocate(size_t count) {
    T* pointer;
    cudaCheck(cudaMalloc((void**)&pointer, count * sizeof(T)));
    allocated_bytes += count * sizeof(T);
    return pointer;
}

struct Storage {
    std::vector<void*> pointers;
    template<class T> T* get(size_t count) {
        T* p = allocate<T>(count);
        pointers.push_back(p);
        return p;
    }
    void release(void* p) {
        auto it=std::find(pointers.begin(),pointers.end(),p);
        if(it!=pointers.end()) pointers.erase(it);
        cudaCheck(cudaFree(p));
    }
    ~Storage() { for (void* p : pointers) cudaCheck(cudaFree(p)); }
};

struct Activations {
    floatX *ln1, *qkvr, *att, *atty, *residual2, *ln2, *fch, *gelu;
    float *mean1, *rstd1, *mean2, *rstd2;
    Activations(Storage& s, size_t n, size_t nt, size_t attention) {
        ln1=s.get<floatX>(n); qkvr=s.get<floatX>(3*n); att=s.get<floatX>(attention);
        atty=s.get<floatX>(n); residual2=s.get<floatX>(n); ln2=s.get<floatX>(n);
        fch=s.get<floatX>(4*n); gelu=s.get<floatX>(4*n);
        mean1=s.get<float>(nt); rstd1=s.get<float>(nt);
        mean2=s.get<float>(nt); rstd2=s.get<float>(nt);
        // The upstream causal softmax only writes its lower triangle.
        cudaCheck(cudaMemset(att, 0, attention*sizeof(floatX)));
    }
};

struct Execution {
    cudaStream_t stream;
    cublasLtHandle_t handle;
    void* workspace;
    floatX* scratch;
    Execution(Storage& s, cudaStream_t stream_, size_t scratch_count) : stream(stream_) {
        cublasCheck(cublasLtCreate(&handle));
        workspace=s.get<char>(cublaslt_workspace_size);
        scratch=s.get<floatX>(scratch_count);
    }
    void select() {
        // Host submission is single-threaded. cuBLAS binds the selected workspace
        // and handle to each launch; GPU work on the two streams remains independent.
        cublaslt_handle=handle;
        cublaslt_workspace=workspace;
    }
    ~Execution() { cublasCheck(cublasLtDestroy(handle)); }
};

struct Runner {
    GPT2& m;
    int mode, B, T, C, H, L;
    size_t n, nt, attention, memory_bytes;
    Storage storage;
    cudaStream_t recovery_stream;
    Execution *compute, *recovery;
    std::vector<Activations*> retained;
    std::vector<Activations*> schedule_pool;
    std::array<Activations*,2> slots;
    std::array<cudaEvent_t,2> ready, consumed;
    cudaEvent_t forward_ready;
    cudaEvent_t step_start, step_done;
    float last_forward_ms=0, last_backward_ms=0;
    floatX *residuals, *recovery_output, *lnf, *logits, *dresidual, *dl_btc, *dl4, *dqkvr, *datt, *attention_scratch;
    float *lnf_mean, *lnf_rstd, *losses, *loss_sum, *back_scratch;
    float* host_loss;
    int *device_inputs, *device_targets;
    std::vector<int> inputs, targets, workload;
    std::vector<int4> buckets;
    int recovered = 0;
    SmPartition* partition=nullptr;
    int profile_phase=0; // Diagnostic only: 1=forward, 2=backward.
    std::vector<cudaEvent_t> recovery_begin, recovery_end, backward_begin, backward_end;

    Runner(GPT2& model, int mode_, int batch=1, int length=128, SmPartition* partition_=nullptr, int schedule_slots=0) : m(model), mode(mode_), B(batch), T(length),
        C(m.config.channels), H(m.config.num_heads), L(m.config.num_layers),
        n((size_t)B*T*C), nt(B*T), attention((size_t)B*H*T*T) {
        size_t before=allocated_bytes;
        partition=mode==2 ? partition_ : nullptr;
        if(partition) recovery_stream=partition->recovery_stream;
        else cudaCheck(cudaStreamCreateWithFlags(&recovery_stream, cudaStreamNonBlocking));
        compute=new Execution(storage, main_stream, std::max(4*n, attention));
        recovery=new Execution(storage, recovery_stream, std::max(4*n, attention));
        retained.resize(L, nullptr);
        for(int l=0; l<L; ++l) if(!schedule_slots && (mode==0 || l%2==1))
            retained[l]=new Activations(storage, n, nt, attention);
        schedule_pool.resize(schedule_slots,nullptr);
        for(auto& activation:schedule_pool) activation=new Activations(storage,n,nt,attention);
        for(int slot=0; slot<2; ++slot) {
            slots[slot]=schedule_slots ? nullptr : new Activations(storage, n, nt, attention);
            cudaCheck(cudaEventCreateWithFlags(&ready[slot], cudaEventDisableTiming));
            cudaCheck(cudaEventCreateWithFlags(&consumed[slot], cudaEventDisableTiming));
        }
        cudaCheck(cudaEventCreate(&forward_ready));
        cudaCheck(cudaEventCreate(&step_start));
        cudaCheck(cudaEventCreate(&step_done));
        residuals=storage.get<floatX>((L+1)*n);
        recovery_output=storage.get<floatX>(n);
        lnf=storage.get<floatX>(n); lnf_mean=storage.get<float>(nt); lnf_rstd=storage.get<float>(nt);
        logits=storage.get<floatX>(nt*m.config.padded_vocab_size);
        dresidual=storage.get<floatX>(n); dl_btc=storage.get<floatX>(n); dl4=storage.get<floatX>(4*n);
        dqkvr=storage.get<floatX>(3*n); datt=storage.get<floatX>(attention); attention_scratch=storage.get<floatX>(n);
        // Sized for LN partial reductions, bias reductions, and encoder metadata.
        back_scratch=storage.get<float>(std::max(4*n, (size_t)4*C*deviceProp.multiProcessorCount+32));
        losses=storage.get<float>(nt); loss_sum=storage.get<float>(1);
        cudaCheck(cudaMallocHost((void**)&host_loss, sizeof(float)));
        device_inputs=storage.get<int>(nt); device_targets=storage.get<int>(nt);
        inputs.resize(nt); targets.resize(nt);
        size_t groups=CEIL_DIV(C, (WARP_SIZE*x128::size));
        workload.resize(nt*groups); buckets.resize(nt*groups);
        for(int l=0; l<L; ++l) {
            cudaEvent_t rb,re,bb,be;
            cudaCheck(cudaEventCreate(&rb)); cudaCheck(cudaEventCreate(&re));
            cudaCheck(cudaEventCreate(&bb)); cudaCheck(cudaEventCreate(&be));
            recovery_begin.push_back(rb); recovery_end.push_back(re);
            backward_begin.push_back(bb); backward_end.push_back(be);
        }
        set_inputs(0);
        memory_bytes=allocated_bytes-before;
        cudaCheck(cudaDeviceSynchronize());
    }

    void set_inputs(int variant) {
        for(size_t i=0; i<nt; ++i) {
            inputs[i]=(int)((i*17+variant*131)%m.config.vocab_size);
            targets[i]=(inputs[i]+1)%m.config.vocab_size;
        }
        cudaCheck(cudaMemcpy(device_inputs, inputs.data(), nt*sizeof(int), cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(device_targets, targets.data(), nt*sizeof(int), cudaMemcpyHostToDevice));
    }

    void block_forward(int l, Activations& a, floatX* output, Execution& execution, bool state_only=false) {
        NvtxRange range("Forward",l);
        execution.select();
        auto s=execution.stream;
        auto p=m.params;
        floatX* input=residuals+l*n;
        floatX* scratch=execution.scratch;
        layernorm_forward(a.ln1,a.mean1,a.rstd1,input,p.ln1w+l*C,p.ln1b+l*C,B,T,C,s);
        matmul_forward_cublaslt(scratch,a.ln1,p.qkvw+l*3*C*C,p.qkvb+l*3*C,B,T,C,3*C,s);
        attention_forward(a.atty,a.qkvr,a.att,scratch,B,T,C,H,s);
        matmul_forward_cublaslt(scratch,a.atty,p.attprojw+l*C*C,p.attprojb+l*C,B,T,C,C,s);
        fused_residual_forward5(a.residual2,a.ln2,a.mean2,a.rstd2,input,scratch,
                               p.ln2w+l*C,p.ln2b+l*C,B*T,C,s);
        matmul_forward_cublaslt(a.gelu,a.ln2,p.fcw+l*4*C*C,p.fcb+l*4*C,B,T,C,4*C,s,a.fch,0);
        // Checkpoint replay needs the saved intermediates through GELU. The final
        // projection/residual output is already retained at the block boundary.
        if(!state_only) {
            matmul_forward_cublaslt(scratch,a.gelu,p.fcprojw+l*4*C*C,p.fcprojb+l*C,B,T,4*C,C,s);
            residual_forward(output,a.residual2,scratch,(int)n,s);
        }
    }

    void block_backward(int l, Activations& a) {
        compute->select();
        auto p=m.params; auto g=m.grads; auto s=main_stream;
        matmul_backward(dl4,g.fcprojw+l*4*C*C,g.fcprojb+l*C,dresidual,a.gelu,
                        p.fcprojw+l*4*C*C,back_scratch,B,T,4*C,C,s,a.fch,0);
        matmul_backward(dl_btc,g.fcw+l*4*C*C,g.fcb+l*4*C,dl4,a.ln2,
                        p.fcw+l*4*C*C,back_scratch,B,T,C,4*C,s);
        layernorm_backward(dresidual,g.ln2w+l*C,g.ln2b+l*C,back_scratch,dl_btc,
                           a.residual2,p.ln2w+l*C,a.mean2,a.rstd2,B,T,C,s);
        matmul_backward(dl_btc,g.attprojw+l*C*C,g.attprojb+l*C,dresidual,a.atty,
                        p.attprojw+l*C*C,back_scratch,B,T,C,C,s);
        attention_backward(dl4,dqkvr,datt,attention_scratch,dl_btc,a.qkvr,a.att,B,T,C,H,s);
        matmul_backward(dl_btc,g.qkvw+l*3*C*C,g.qkvb+l*3*C,dl4,a.ln1,
                        p.qkvw+l*3*C*C,back_scratch,B,T,C,3*C,s);
        layernorm_backward(dresidual,g.ln1w+l*C,g.ln1b+l*C,back_scratch,dl_btc,
                           residuals+l*n,p.ln1w+l*C,a.mean1,a.rstd1,B,T,C,s);
    }

    int slot_for(int l) const { return (l/2)%2; }
    void recover(int l, bool trace) {
        int slot=slot_for(l);
        Execution& e=mode==2 ? *recovery : *compute;
        if(mode==2) cudaCheck(cudaStreamWaitEvent(e.stream,consumed[slot],0));
        NvtxRange range("Recovery",l);
        if(trace) cudaCheck(cudaEventRecord(recovery_begin[l],e.stream));
        block_forward(l,*slots[slot],recovery_output,e);
        if(trace) cudaCheck(cudaEventRecord(recovery_end[l],e.stream));
        cudaCheck(cudaEventRecord(ready[slot],e.stream));
        ++recovered;
    }

    double step(bool trace=false) {
        recovered=0;
        cudaCheck(cudaMemsetAsync(m.grads_memory,0,m.num_parameters_bytes,main_stream));
        cudaCheck(cudaMemsetAsync(losses,0,nt*sizeof(float),main_stream));
        cudaCheck(cudaMemsetAsync(dresidual,0,n*sizeof(floatX),main_stream));
        for(int slot=0; slot<2; ++slot) cudaCheck(cudaEventRecord(consumed[slot],main_stream));
        cudaCheck(cudaDeviceSynchronize());
        auto start=std::chrono::steady_clock::now();
        if(profile_phase==1) cudaCheck(cudaProfilerStart());
        cudaCheck(cudaEventRecord(step_start,main_stream));
        compute->select();
        auto p=m.params; auto g=m.grads;
        encoder_forward(residuals,device_inputs,p.wte,p.wpe,B,T,C,main_stream);
        for(int l=0; l<L; ++l) {
            Activations& a=retained[l] ? *retained[l] : *slots[0];
            block_forward(l,a,residuals+(l+1)*n,*compute);
        }
        layernorm_forward(lnf,lnf_mean,lnf_rstd,residuals+L*n,p.lnfw,p.lnfb,B,T,C,main_stream);
        matmul_forward_cublaslt(logits,lnf,p.wte,nullptr,B,T,C,m.config.padded_vocab_size,main_stream);
        fused_classifier(logits,losses,1.0f/(B*T),device_targets,B,T,m.config.vocab_size,
                         m.config.padded_vocab_size,True,main_stream);
        cudaCheck(cudaEventRecord(forward_ready,main_stream));
        if(profile_phase==1) {
            cudaCheck(cudaStreamSynchronize(main_stream));
            cudaCheck(cudaProfilerStop());
        }
        if(profile_phase==2) {
            cudaCheck(cudaStreamSynchronize(main_stream));
            cudaCheck(cudaProfilerStart());
        }
        cudaStream_t full_stream=main_stream;
        if(partition) {
            main_stream=partition->compute_stream;
            compute->stream=main_stream;
            cudaCheck(cudaStreamWaitEvent(main_stream,forward_ready,0));
        }
        if(mode==2) {
            cudaCheck(cudaStreamWaitEvent(recovery_stream,forward_ready,0));
            recover((L-1)/2*2,trace);
        }
        compute->select();
        matmul_backward(dl_btc,g.wte,nullptr,logits,lnf,p.wte,back_scratch,B,T,C,
                        m.config.padded_vocab_size,main_stream);
        layernorm_backward(dresidual,g.lnfw,g.lnfb,back_scratch,dl_btc,residuals+L*n,
                           p.lnfw,lnf_mean,lnf_rstd,B,T,C,main_stream);
        for(int l=L-1; l>=0; --l) {
            if(mode && l%2==0) {
                int slot=slot_for(l);
                if(mode==1) recover(l,trace);
                cudaCheck(cudaStreamWaitEvent(main_stream,ready[slot],0));
            }
            NvtxRange range("Backward",l);
            if(trace) cudaCheck(cudaEventRecord(backward_begin[l],main_stream));
            block_backward(l,retained[l] ? *retained[l] : *slots[slot_for(l)]);
            if(trace) cudaCheck(cudaEventRecord(backward_end[l],main_stream));
            if(mode==2 && l%2==0) {
                cudaCheck(cudaEventRecord(consumed[slot_for(l)],main_stream));
                if(l>=2) recover(l-2,trace);
            }
        }
        compute->select();
        encoder_backward(g.wte,g.wpe,(floatX*)back_scratch,workload.data(),buckets.data(),
                         dresidual,device_inputs,inputs.data(),B,T,C,12345,main_stream);
        global_sum_deterministic(loss_sum,losses,B*T,main_stream);
        cudaCheck(cudaMemcpyAsync(host_loss,loss_sum,sizeof(float),cudaMemcpyDeviceToHost,main_stream));
        cudaCheck(cudaEventRecord(step_done,main_stream));
        cudaCheck(cudaDeviceSynchronize());
        if(profile_phase==2) cudaCheck(cudaProfilerStop());
        cudaCheck(cudaEventQuery(step_done));
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        cudaCheck(cudaEventElapsedTime(&last_forward_ms,step_start,forward_ready));
        cudaCheck(cudaEventElapsedTime(&last_backward_ms,forward_ready,step_done));
        main_stream=full_stream;
        compute->stream=full_stream;
        if(recovered != (mode ? (L+1)/2 : 0)) { fprintf(stderr,"Incorrect recovery count\n"); exit(1); }
        return ms;
    }

    ~Runner() {
        cudaCheck(cudaDeviceSynchronize());
        for(auto p:retained) delete p;
        for(int i=0;i<2;++i) {
            delete slots[i]; cudaCheck(cudaEventDestroy(ready[i])); cudaCheck(cudaEventDestroy(consumed[i]));
        }
        for(auto p:schedule_pool) delete p;
        cudaCheck(cudaEventDestroy(forward_ready));
        cudaCheck(cudaEventDestroy(step_start)); cudaCheck(cudaEventDestroy(step_done));
        for(int l=0;l<L;++l) {
            cudaCheck(cudaEventDestroy(recovery_begin[l])); cudaCheck(cudaEventDestroy(recovery_end[l]));
            cudaCheck(cudaEventDestroy(backward_begin[l])); cudaCheck(cudaEventDestroy(backward_end[l]));
        }
        delete compute; delete recovery;
        if(!partition) cudaCheck(cudaStreamDestroy(recovery_stream));
        cudaCheck(cudaFreeHost(host_loss));
    }
};

static const char* names[]={"base","sync","async"};

int main(int argc,char** argv) {
    int rounds=12, steps=10, validation_batches=3, batch_size=1, sequence_length=128;
    std::string descriptor="d12";
    int recovery_sms=0;
    std::string sm_policy="disjoint";
    std::string profile_phase,profile_mode="base";
    bool use_tf32=false;
    std::filesystem::path output="experiments/01_native_cuda_checkpointing/results";
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--output") && i+1<argc) output=argv[++i];
        else if(!strcmp(argv[i],"--rounds") && i+1<argc) rounds=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--steps") && i+1<argc) steps=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--model") && i+1<argc) descriptor=argv[++i];
        else if(!strcmp(argv[i],"--batch-size") && i+1<argc) batch_size=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--sequence-length") && i+1<argc) sequence_length=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--recovery-sms") && i+1<argc) recovery_sms=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--sm-policy") && i+1<argc) sm_policy=argv[++i];
        else if(!strcmp(argv[i],"--profile-phase") && i+1<argc) profile_phase=argv[++i];
        else if(!strcmp(argv[i],"--profile-mode") && i+1<argc) profile_mode=argv[++i];
        else if(!strcmp(argv[i],"--tf32")) use_tf32=true;
        else { fprintf(stderr,"Usage: benchmark.exe [--model d6|d12|d24|d36] [--batch-size N] [--sequence-length N] [--sm-policy disjoint|hybrid|priority] [--recovery-sms N] [--output directory] [--rounds N] [--steps N]\n"); return 1; }
    }
    if(rounds<1 || steps<2) return 1;
    if(batch_size<1 || sequence_length<64 || sequence_length>1024 || sequence_length%64) {
        fprintf(stderr,"Batch must be positive; sequence length must be a multiple of 64 in [64,1024].\n"); return 1;
    }
    if(!profile_phase.empty() && profile_phase!="forward" && profile_phase!="backward") return 1;
    if(profile_mode!="base" && profile_mode!="sync" && profile_mode!="async") return 1;
    if(!profile_phase.empty()) validation_batches=1;
    if(recovery_sms<0) return 1;
    if(sm_policy!="disjoint" && sm_policy!="hybrid" && sm_policy!="priority") return 1;
    if(sm_policy=="hybrid" && recovery_sms==0) return 1;
    if(sm_policy=="priority" && recovery_sms!=0) return 1;
    if(descriptor!="d6" && descriptor!="d12" && descriptor!="d24" && descriptor!="d36") {
        fprintf(stderr,"Supported models: d6, d12, d24, d36\n"); return 1;
    }
    if(descriptor!="d12" && output==std::filesystem::path("experiments/01_native_cuda_checkpointing/results"))
        output/=descriptor;
    if(sm_policy=="priority") output/="priority";
    else if(recovery_sms>0) output/=((sm_policy=="hybrid" ? "hybrid_" : "partition_")+std::to_string(recovery_sms));
    std::filesystem::create_directories(output);
    char empty[]="", method[]="mpi";
    multi_gpu_config=multi_gpu_config_init(-1,-1,-1,empty,empty,method);
    common_start(use_tf32,true);
    // common_free owns these globals, so restore them after our stream-local contexts.
    auto original_handle=cublaslt_handle; void* original_workspace=cublaslt_workspace;
    GPT2 m; gpt2_init_common(&m); gpt_build_from_descriptor(&m,descriptor.c_str());
    printf("Model %s: %zu padded parameters, %d layers, %d channels\n",descriptor.c_str(),m.num_parameters,m.config.num_layers,m.config.channels); fflush(stdout);
    m.grads_memory=malloc_and_point_parameters(&m.grads,m.param_elements,m.param_sizeof);
    SmPartition* partition=(recovery_sms>0 || sm_policy=="priority") ?
        new SmPartition(recovery_sms,sm_policy=="hybrid",sm_policy=="priority") : nullptr;
    std::array<Runner*,3> runs;
    for(int mode=0;mode<3;++mode) runs[mode]=new Runner(m,mode,batch_size,sequence_length,partition);
    std::ofstream validation(output/"validation.json");
    validation << std::setprecision(10) << "{\n  \"device\": \"" << deviceProp.name
               << "\",\n  \"model\": \"random GPT-2 " << descriptor << "\",\n"
               << "  \"model_descriptor\": \"" << descriptor << "\", \"parameter_elements\": " << m.num_parameters
               << ", \"layers\": " << m.config.num_layers << ", \"channels\": " << m.config.channels << ",\n"
               << "  \"recovery_sms\": " << (partition?partition->recovery_sms:0)
               << ", \"backward_sms\": " << (partition?partition->compute_sms:deviceProp.multiProcessorCount) << ",\n"
               << "  \"sm_policy\": \"" << (partition?sm_policy:"shared") << "\",\n"
               << "  \"reserved_recovery_sms\": " << (partition?partition->exclusive_recovery_sms:0) << ",\n"
               << "  \"shared_sms\": " << (partition?partition->shared_sms:deviceProp.multiProcessorCount) << ",\n"
               << "  \"sm_layout_verified\": " << (partition?"true":"false") << ",\n"
               << "  \"backward_priority\": " << (partition?partition->backward_priority:0)
               << ", \"recovery_priority\": " << (partition?partition->recovery_priority:0) << ",\n"
               << "  \"sm_ids_verified_disjoint\": " << (partition && !partition->hybrid && !partition->priority_only?"true":"false") << ",\n"
               << "  \"precision\": \""
#ifdef ENABLE_FP32
               << (use_tf32 ? "FP32 storage; TF32 tensor-core GEMMs" : "FP32 storage; IEEE FP32 CUDA-core GEMMs")
#else
               << "BF16 weights, activations and gradients; FP32 accumulation"
#endif
               << "\",\n"
               << "  \"batch_size\": " << batch_size << ", \"sequence_length\": " << sequence_length << ", \"optimizer\": false,\n"
               << "  \"timing\": \"synchronized forward + backward + loss transfer; gradient clearing excluded\",\n"
               << "  \"gradient_rtol\": 0.02, \"gradient_atol\": 0.00001,\n  \"checks\": [\n";
    std::vector<floatX> reference(m.num_parameters), actual(m.num_parameters);
    for(int batch=0;batch<validation_batches;++batch) {
        float reference_loss=0;
        for(int mode=0;mode<3;++mode) {
            runs[mode]->set_inputs(batch); runs[mode]->step();
            float loss=*runs[mode]->host_loss/(batch_size*sequence_length);
            cudaCheck(cudaMemcpy(actual.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
            if(mode==0) { reference=actual; reference_loss=loss; }
            size_t bad=0; double max_error=0, norm_error=0, norm_ref=0;
            for(size_t i=0;i<actual.size();++i) {
                float a=(float)actual[i], b=(float)reference[i];
                double error=fabs((double)a-b);
                bad += !std::isfinite(a) || !std::isfinite(b) || error>1e-5+0.02*fabs(b);
                max_error=std::max(max_error,error); norm_error+=error*error; norm_ref+=(double)b*b;
            }
            if(!std::isfinite(loss) || norm_ref==0 || fabs(loss-reference_loss)>1e-5 || bad) {
                fprintf(stderr,"FAIL %s batch %d: bad=%zu max_error=%g loss=%g reference_loss=%g\n",
                        names[mode],batch,bad,max_error,loss,reference_loss); return 1;
            }
            printf("PASS %s batch %d: loss %.6f, %zu gradients, max error %.9g\n",
                   names[mode],batch,loss,actual.size(),max_error); fflush(stdout);
            validation << (batch || mode ? ",\n" : "") << "    {\"mode\": \"" << names[mode]
                       << "\", \"batch\": " << batch << ", \"loss\": " << loss
                       << ", \"gradient_elements_checked\": " << actual.size()
                       << ", \"max_abs_gradient_error\": " << max_error
                       << ", \"relative_l2_error\": " << sqrt(norm_error/std::max(norm_ref,1e-30)) << "}";
        }
    }
    validation << "\n  ],\n  \"mode_allocation_bytes\": {";
    for(int mode=0;mode<3;++mode) validation << (mode ? ", " : "") << '"' << names[mode] << "\": " << runs[mode]->memory_bytes;
    validation << "}\n}\n"; validation.close();
    reference.clear(); reference.shrink_to_fit(); actual.clear(); actual.shrink_to_fit();
    for(int mode=0;mode<3;++mode) {
        runs[mode]->set_inputs(0);
        if(!profile_phase.empty() && profile_mode!=names[mode]) continue;
        for(int i=0;i<(profile_phase.empty()?10:2);++i) runs[mode]->step();
    }
    if(!profile_phase.empty()) {
        int target=profile_mode=="base" ? 0 : (profile_mode=="sync" ? 1 : 2);
        reference.resize(m.num_parameters);actual.resize(m.num_parameters);
        cudaCheck(cudaMemcpy(reference.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
        runs[target]->profile_phase=profile_phase=="forward" ? 1 : 2;
        runs[target]->step();
        cudaCheck(cudaMemcpy(actual.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
        size_t mismatches=0;
        for(size_t i=0;i<reference.size();++i) mismatches+=!std::isfinite((float)actual[i]) || (float)actual[i]!=(float)reference[i];
        std::ofstream result(output/"profile_validation.json");
        result << "{\"phase\": \"" << profile_phase << "\", \"mode\": \"" << profile_mode
               << "\", \"parameter_elements\": " << m.num_parameters << ", \"exact_gradient_mismatches\": " << mismatches << "}\n";
        if(mismatches) {fprintf(stderr,"Profile step gradient mismatch: %zu\n",mismatches);return 1;}
        printf("PASS profile %s %s: %zu exact gradient elements\n",profile_phase.c_str(),profile_mode.c_str(),m.num_parameters);
        for(auto* r:runs) delete r;
        delete partition;
        cublaslt_handle=original_handle;cublaslt_workspace=original_workspace;
        gpt2_free(&m);common_free(m);
        return 0;
    }
    std::ofstream raw(output/"samples.csv"); raw << "round,sample,mode,wall_ms,forward_ms,backward_ms\n" << std::setprecision(10);
    std::array<std::vector<double>,3> measurements;
    std::array<std::vector<double>,3> forward_measurements, backward_measurements;
    std::vector<std::array<int,3>> orders;
    std::array<int,3> order={0,1,2}; do { orders.push_back(order); } while(std::next_permutation(order.begin(),order.end()));
    for(int round=0;round<rounds;++round) {
        for(int mode:orders[round%orders.size()]) for(int sample=0;sample<steps;++sample) {
            double ms=runs[mode]->step(); measurements[mode].push_back(ms);
            forward_measurements[mode].push_back(runs[mode]->last_forward_ms);
            backward_measurements[mode].push_back(runs[mode]->last_backward_ms);
            raw << round+1 << ',' << sample+1 << ',' << names[mode] << ',' << ms << ','
                << runs[mode]->last_forward_ms << ',' << runs[mode]->last_backward_ms << '\n';
        }
        printf("Round %d/%d\n",round+1,rounds); fflush(stdout);
    }
    std::ofstream summary(output/"summary.csv"); summary << "mode,samples,wall_ms,wall_std_ms,forward_ms,backward_ms,total_measured_iteration_ms\n" << std::setprecision(10);
    for(int mode=0;mode<3;++mode) {
        auto& values=measurements[mode]; double mean=std::accumulate(values.begin(),values.end(),0.0)/values.size();
        double variance=0; for(double x:values) variance+=(x-mean)*(x-mean);
        double sd=sqrt(variance/(values.size()-1));
        double forward=std::accumulate(forward_measurements[mode].begin(),forward_measurements[mode].end(),0.0)/values.size();
        double backward=std::accumulate(backward_measurements[mode].begin(),backward_measurements[mode].end(),0.0)/values.size();
        double total=std::accumulate(values.begin(),values.end(),0.0);
        summary << names[mode] << ',' << values.size() << ',' << mean << ',' << sd << ',' << forward << ',' << backward << ',' << total << '\n';
        printf("%s: %.3f +/- %.3f ms; forward %.3f, backward %.3f ms\n",names[mode],mean,sd,forward,backward);
    }
    // CUDA event intervals demonstrate concurrent operation windows, not individual-kernel overlap.
    std::ofstream overlap(output/"operation_windows.csv"); overlap << "mode,kind,layer,start_ms,end_ms\n";
    for(int mode=1;mode<3;++mode) {
        runs[mode]->step(true);
        auto* r=runs[mode];
        for(int l=0;l<r->L;++l) {
            float begin,end;
            if(l%2==0) {
                cudaCheck(cudaEventElapsedTime(&begin,r->forward_ready,r->recovery_begin[l]));
                cudaCheck(cudaEventElapsedTime(&end,r->forward_ready,r->recovery_end[l]));
                overlap << names[mode] << ",recovery," << l << ',' << begin << ',' << end << '\n';
            }
            cudaCheck(cudaEventElapsedTime(&begin,r->forward_ready,r->backward_begin[l]));
            cudaCheck(cudaEventElapsedTime(&end,r->forward_ready,r->backward_end[l]));
            overlap << names[mode] << ",backward," << l << ',' << begin << ',' << end << '\n';
        }
    }
    for(auto* r:runs) delete r;
    delete partition;
    cublaslt_handle=original_handle; cublaslt_workspace=original_workspace;
    gpt2_free(&m); common_free(m);
    return 0;
}
