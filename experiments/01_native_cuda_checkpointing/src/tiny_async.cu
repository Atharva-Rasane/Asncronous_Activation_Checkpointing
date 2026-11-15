// Small, exactly-counted async checkpoint workload for Nsight Systems.
// Explicit CUDA streams keep forward, recovery, and backward visible as separate rows.
// Uses the selected precision for the same base, sync, and async algorithms.
#define main identical_benchmark_main
#include "identical_layers.cu"
#undef main
#ifdef ENABLE_FP16_FUSED_PAIR
#include "fused_pair.cuh"
#endif
#include <thread>
#include <atomic>
#include <immintrin.h>

struct TinyAsyncRunner : IdenticalRunner {
    cudaStream_t backward_stream;
    cudaEvent_t forward_fork,pair_done,odd_done;
    std::thread recovery_worker;
    std::atomic<int> job_number{0},queued_number{0};
    std::atomic<bool> stop_worker{false};
    int pending_layer=-1;
    bool use_graphs=true;
    bool serialize_recovery=false;
    std::vector<cudaGraph_t> backward_graphs,recovery_graphs;
    std::vector<cudaGraphExec_t> backward_execs,recovery_execs;
#ifdef ENABLE_FP16_FUSED_PAIR
    float *fused_z_float=nullptr,*fused_dx_float=nullptr,*fused_dw_float=nullptr;
    unsigned long long* fused_warp_times=nullptr;
    bool fused_forward_tensor=false;
#endif
    TinyAsyncRunner(int layers,int width,int rows,floatX* weights,floatX* grads,bool graphs=true):
        IdenticalRunner(2,layers,width,rows,weights,grads) {
        use_graphs=graphs;
        lookahead=1;
        cudaCheck(cudaStreamCreateWithFlags(&backward_stream,cudaStreamNonBlocking));
        cudaCheck(cudaEventCreateWithFlags(&forward_fork,cudaEventDisableTiming));
        cudaCheck(cudaEventCreateWithFlags(&pair_done,cudaEventDisableTiming));
        cudaCheck(cudaEventCreateWithFlags(&odd_done,cudaEventDisableTiming));
#ifdef ENABLE_FP16_FUSED_PAIR
        fused_z_float=buffers.get<float>(n);
        fused_dx_float=buffers.get<float>(n);
        fused_dw_float=buffers.get<float>(weight_stride);
        fused_warp_times=buffers.get<unsigned long long>((size_t)(L/2)*32*8);
#endif
        nvtxNameCudaStreamA(stream,"Initial forward only");
        nvtxNameCudaStreamA(recovery_stream,"Checkpoint forward recovery");
        nvtxNameCudaStreamA(backward_stream,"Backward layer by layer");
        recovery_worker=std::thread([this] {
            int seen=0;
            for(;;) {
                int requested=job_number.load(std::memory_order_acquire);
                if(requested==seen) {
                    if(stop_worker.load(std::memory_order_relaxed)) return;
                    _mm_pause();
                    continue;
                }
                cudaCheck(cudaStreamWaitEvent(recovery_stream,pair_done,0));
                if(serialize_recovery) cudaCheck(cudaStreamWaitEvent(recovery_stream,odd_done,0));
                if(use_graphs) {
                    int layer=pending_layer;
                    int s=slot(layer);
                    cudaCheck(cudaStreamWaitEvent(recovery_stream,consumed[s],0));
                    cudaCheck(cudaGraphLaunch(recovery_execs[layer/2],recovery_stream));
                    cudaCheck(cudaEventRecord(ready[s],recovery_stream));
                    ++replay_count;
                } else replay(pending_layer);
                seen=requested;
                queued_number.store(seen,std::memory_order_release);
            }
        });
    }
    void capture_layers() {
        cudaCheck(cudaDeviceSynchronize());
        backward_graphs.resize(L,nullptr);backward_execs.resize(L,nullptr);
        recovery_graphs.resize(L/2,nullptr);recovery_execs.resize(L/2,nullptr);
        compute->stream=backward_stream;
        for(int l=L-1;l>=0;--l) {
            int current=(L-1-l)%2;
            cudaCheck(cudaStreamBeginCapture(backward_stream,cudaStreamCaptureModeGlobal));
            backward(l,saved[l]?saved[l]:slots[slot(l)],gradient[current],gradient[1-current],*compute);
            cudaCheck(cudaStreamEndCapture(backward_stream,&backward_graphs[l]));
            cudaCheck(cudaGraphInstantiate(&backward_execs[l],backward_graphs[l],0));
        }
        compute->stream=stream;
        for(int l=0;l<L;l+=2) {
            cudaCheck(cudaStreamBeginCapture(recovery_stream,cudaStreamCaptureModeGlobal));
            forward(l,slots[slot(l)],temporary_output,*recovery);
            cudaCheck(cudaStreamEndCapture(recovery_stream,&recovery_graphs[l/2]));
            cudaCheck(cudaGraphInstantiate(&recovery_execs[l/2],recovery_graphs[l/2],0));
        }
        for(auto graph:backward_execs) cudaCheck(cudaGraphUpload(graph,backward_stream));
        for(auto graph:recovery_execs) cudaCheck(cudaGraphUpload(graph,recovery_stream));
        cudaCheck(cudaDeviceSynchronize());
    }
    void enqueue() {
        replay_count=0;
        for(auto e:consumed) cudaCheck(cudaEventRecord(e,stream));
        cudaCheck(cudaEventRecord(pair_done,stream));
        cudaCheck(cudaEventRecord(begin,stream));
        {
            NvtxRange range("Initial forward");
            for(int l=0;l<L;++l) forward(l,saved[l]?saved[l]:slots[0],x+(l+1)*n,*compute);
        }
        cudaCheck(cudaEventRecord(forward_done,stream));
        cudaCheck(cudaEventRecord(forward_fork,stream));
        cudaCheck(cudaStreamWaitEvent(recovery_stream,forward_fork,0));
        cudaCheck(cudaStreamWaitEvent(backward_stream,forward_fork,0));
        if(!use_graphs) compute->stream=backward_stream;
        fill_terminal_gradient<<<256,256,0,backward_stream>>>(gradient[0],n);
        cudaCheck(cudaGetLastError());
        int current=0;
        for(int l=L-1;l>=1;l-=2) {
#ifdef ENABLE_FP16_FUSED_PAIR
            // The odd GELU derivative depends only on its saved preactivation.
            // Once applied, recovery of even l-1 and both odd GEMMs are independent.
            gelu_backward_inplace(gradient[current],saved[l],(int)n,backward_stream);
            fp16_fused_recovery_backward_pair<<<32,128,0,backward_stream>>>(
                weights+(l-1)*weight_stride,x+(l-1)*n,slots[slot(l-1)],
                fused_z_float,fused_forward_tensor,
                weights+l*weight_stride,x+l*n,gradient[current],
                fused_dx_float,fused_dw_float,
                fused_warp_times+(size_t)((L-1-l)/2)*32*8,C,M);
            cudaCheck(cudaGetLastError());
            fp16_fused_pair_cast<<<(unsigned)CEIL_DIV(weight_stride,256),256,0,backward_stream>>>(
                fused_z_float,slots[slot(l-1)],fused_forward_tensor,
                fused_dx_float,gradient[1-current],fused_dw_float,
                weight_grads+l*weight_stride,n,weight_stride);
            cudaCheck(cudaGetLastError());
            gelu_forward(temporary_output,slots[slot(l-1)],(int)n,backward_stream);
            ++replay_count;
            current=1-current;
            cudaCheck(cudaGraphLaunch(backward_execs[l-1],backward_stream));
            current=1-current;
#else
            {
                NvtxRange range("Backward",l);
                if(use_graphs) cudaCheck(cudaGraphLaunch(backward_execs[l],backward_stream));
                else backward(l,saved[l],gradient[current],gradient[1-current],*compute);
            }
            current=1-current;
            if(serialize_recovery) cudaCheck(cudaEventRecord(odd_done,backward_stream));
            pending_layer=l-1;
            int requested=job_number.fetch_add(1,std::memory_order_release)+1;
            while(queued_number.load(std::memory_order_acquire)<requested) _mm_pause();
            cudaCheck(cudaStreamWaitEvent(backward_stream,ready[slot(l-1)],0));
            {
                NvtxRange range("Backward",l-1);
                if(use_graphs) cudaCheck(cudaGraphLaunch(backward_execs[l-1],backward_stream));
                else backward(l-1,slots[slot(l-1)],gradient[current],gradient[1-current],*compute);
            }
            current=1-current;
#endif
            cudaCheck(cudaEventRecord(consumed[slot(l-1)],backward_stream));
            cudaCheck(cudaEventRecord(pair_done,backward_stream));
        }
        if(!use_graphs) compute->stream=stream;
        cudaCheck(cudaEventRecord(done,backward_stream));
        if(replay_count!=L/2) {fprintf(stderr,"Incorrect recovery count\n");std::exit(1);}
    }
    double execute() {
        auto start=std::chrono::steady_clock::now();
        enqueue();
        cudaCheck(cudaStreamSynchronize(backward_stream));
        double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        cudaCheck(cudaEventElapsedTime(&forward_ms,begin,forward_done));
        cudaCheck(cudaEventElapsedTime(&backward_ms,forward_done,done));
        return wall;
    }
    ~TinyAsyncRunner() {
        stop_worker.store(true,std::memory_order_release);
        recovery_worker.join();
        cudaCheck(cudaDeviceSynchronize());
        for(auto graph:backward_execs) if(graph) cudaCheck(cudaGraphExecDestroy(graph));
        for(auto graph:recovery_execs) if(graph) cudaCheck(cudaGraphExecDestroy(graph));
        for(auto graph:backward_graphs) if(graph) cudaCheck(cudaGraphDestroy(graph));
        for(auto graph:recovery_graphs) if(graph) cudaCheck(cudaGraphDestroy(graph));
        cudaCheck(cudaStreamDestroy(backward_stream));
        cudaCheck(cudaEventDestroy(forward_fork));
        cudaCheck(cudaEventDestroy(pair_done));
        cudaCheck(cudaEventDestroy(odd_done));
    }
};

int main(int argc,char** argv) {
    int iterations=30,warmup=10,layers=8,width=512,rows=128;
    int profile_mode=2;
    bool eager=false,serialize_paired_recovery=false,compare_schedules=false;
    bool fused_forward_tensor=false;
    int simt_percent=50;
    int recovery_chunk_rows=0;
    std::filesystem::path output="experiments/01_native_cuda_checkpointing/results/tiny_async";
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--iterations") && i+1<argc) iterations=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--warmup") && i+1<argc) warmup=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--layers") && i+1<argc) layers=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--width") && i+1<argc) width=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--tokens") && i+1<argc) rows=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--output") && i+1<argc) output=argv[++i];
        else if(!strcmp(argv[i],"--simt-percent") && i+1<argc) simt_percent=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--recovery-chunk-rows") && i+1<argc) recovery_chunk_rows=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--eager")) eager=true;
        else if(!strcmp(argv[i],"--serialize-paired-recovery")) serialize_paired_recovery=true;
        else if(!strcmp(argv[i],"--compare-schedules")) compare_schedules=true;
        else if(!strcmp(argv[i],"--fused-forward-tensor")) fused_forward_tensor=true;
        else if(!strcmp(argv[i],"--profile-mode") && i+1<argc) {
            const char* mode=argv[++i];
            if(!strcmp(mode,"base")) profile_mode=0;
            else if(!strcmp(mode,"sync")) profile_mode=1;
            else if(!strcmp(mode,"async")) profile_mode=2;
            else {fprintf(stderr,"Unknown profile mode: %s\n",mode);return 1;}
        }
        else {fprintf(stderr,"Usage: tiny_async.exe [--iterations 30] [--warmup 10] [--layers 8] [--width 512] [--tokens 128] [--output directory] [--recovery-chunk-rows N]\n");return 1;}
    }
    if(iterations<1 || warmup<0 || layers<2 || layers%2 || width<64 || width%64 || rows<64 || rows%64) return 1;
#ifdef ENABLE_FP16_FUSED_PAIR
    if(eager || compare_schedules || serialize_paired_recovery) {
        fprintf(stderr,"Fused pair prototype requires CUDA graphs and has one scheduling mode\n");
        return 1;
    }
#endif
#ifndef ENABLE_FP16_FUSED_PAIR
    if(fused_forward_tensor) {fprintf(stderr,"--fused-forward-tensor requires fused pair build\n");return 1;}
#endif
    if(simt_percent<0 || simt_percent>100) {fprintf(stderr,"SIMT percent must be 0..100\n");return 1;}
    if(recovery_chunk_rows<0 || (recovery_chunk_rows && (recovery_chunk_rows>rows || recovery_chunk_rows%16 || rows%recovery_chunk_rows))) return 1;
#ifdef ENABLE_FP32
    fp32_recovery_chunk_rows=recovery_chunk_rows;
#else
    if(recovery_chunk_rows) {fprintf(stderr,"Recovery chunks require FP32 build\n");return 1;}
#endif
#ifdef ENABLE_HYBRID_RECONSTRUCTION
    hybrid_simt_percent=simt_percent;
#endif
    std::filesystem::create_directories(output);
    char empty[]="",method[]="mpi";
    multi_gpu_config=multi_gpu_config_init(-1,-1,-1,empty,empty,method);common_start(false,true);
#ifdef ENABLE_FP32_TF32_BACKWARD
    cublas_compute=CUBLAS_COMPUTE_32F_FAST_TF32;
#endif
#ifdef ENABLE_FP8_FORWARD
    if(deviceProp.major*10+deviceProp.minor<89) {fprintf(stderr,"Native FP8 requires SM 8.9 or newer\n");return 1;}
#endif
    auto original_handle=cublaslt_handle;auto original_workspace=cublaslt_workspace;
    Buffers model;
    size_t parameters=(size_t)layers*width*width,n=(size_t)rows*width;
    auto weights=model.get<floatX>(parameters),grads=model.get<floatX>(parameters);
    initialize_values<<<1024,256>>>(weights,parameters,42,sqrtf(6.0f/width));
    cudaCheck(cudaGetLastError());cudaCheck(cudaDeviceSynchronize());
    auto baseline=new IdenticalRunner(0,layers,width,rows,weights,grads);
    auto synchronous=new IdenticalRunner(1,layers,width,rows,weights,grads);
    auto asynchronous=new TinyAsyncRunner(layers,width,rows,weights,grads,!eager);
#ifdef ENABLE_FP16_FUSED_PAIR
    asynchronous->fused_forward_tensor=fused_forward_tensor;
#endif
    asynchronous->serialize_recovery=serialize_paired_recovery;
#ifdef ENABLE_FP8_FORWARD
    check_fp8_forward(*baseline,output);
#endif
    // Initialize library kernels before the measured iterations.
    asynchronous->step();
    if(!eager) asynchronous->capture_layers();
    std::vector<floatX> reference(parameters+2*n),actual(parameters+2*n),input_zero;
    auto read=[&](IdenticalRunner& run,std::vector<floatX>& data) {
        cudaCheck(cudaMemcpy(data.data(),grads,parameters*sizeof(floatX),cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(data.data()+parameters,run.x+layers*n,n*sizeof(floatX),cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(data.data()+parameters+n,run.gradient[0],n*sizeof(floatX),cudaMemcpyDeviceToHost));
    };
    auto compare=[&](const std::vector<floatX>& expected,const std::vector<floatX>& observed,bool approximate=false) {
        size_t bad=0;double norm[3]={},error[3]={};
        for(size_t i=0;i<expected.size();++i) {
            float a=(float)observed[i],b=(float)expected[i];
            int section=i<parameters?0:i<parameters+n?1:2;
            bad+=!std::isfinite(a) || !std::isfinite(b) || (!approximate && a!=b);
            norm[section]+=(double)b*b;
            error[section]+=(double)(a-b)*(a-b);
        }
        if(bad || norm[0]==0) {fprintf(stderr,"FAIL validation: %zu mismatches; gradient norm %g\n",bad,norm[0]);std::exit(1);}
        if(approximate) {
            double relative[3];
            for(int section=0;section<3;++section) {
                relative[section]=sqrt(error[section]/std::max(norm[section],1e-30));
                double limit=
#ifdef ENABLE_FP32
                    1e-3;
#else
                    0.05;
#endif
                if(relative[section]>limit) {fprintf(stderr,"FAIL relative L2 section %d: %g\n",section,relative[section]);std::exit(1);}
            }
            printf("Pair relative L2: dW %.6g, output %.6g, dX %.6g\n",relative[0],relative[1],relative[2]);
        }
    };
    for(int input=0;input<3;++input) {
        baseline->set_input(input);baseline->step();read(*baseline,reference);
        asynchronous->set_input(input);asynchronous->execute();read(*asynchronous,actual);
        compare(reference,actual,
#ifdef ENABLE_FP32
                recovery_chunk_rows>0
#else
#if defined(ENABLE_CUDA_CORE_FORWARD) || defined(ENABLE_FP16_SIMT_RECOVERY) || defined(ENABLE_FP16_FUSED_PAIR)
                true
#else
                false
#endif
#endif
                );
        if(input==0) input_zero=reference;
        printf("PASS input %d: %zu weight gradients, %zu outputs, %zu input gradients\n",input,parameters,n,n);fflush(stdout);
    }
    synchronous->set_input(0);synchronous->step();read(*synchronous,actual);compare(input_zero,actual);
    baseline->set_input(0);
    synchronous->set_input(0);
    asynchronous->set_input(0);
    IdenticalRunner* profiled=profile_mode==0 ? baseline : profile_mode==1 ? synchronous : asynchronous;
    for(int i=0;i<warmup;++i) {
        if(profile_mode==2) asynchronous->execute(); else profiled->step();
    }
    cudaCheck(cudaDeviceSynchronize());
    printf("PROFILE: %d %s iterations, %d identical layers, width %d, rows %d, %zu parameters\n",
           iterations,profile_mode==0?"base":profile_mode==1?"sync":"async",layers,width,rows,parameters);fflush(stdout);
    std::ofstream samples(output/"samples.csv");
    samples<<"iteration,forward_gpu_ms,backward_gpu_ms,total_gpu_ms,wall_ms\n"<<std::setprecision(10);
    cudaCheck(cudaProfilerStart());
    {
        NvtxRange range(profile_mode==0?"Measured no checkpoint iterations":profile_mode==1?"Measured sync checkpoint iterations":"Measured async iterations");
        for(int i=0;i<iterations;++i) {
            NvtxRange iteration("Iteration",i+1);
            double wall=profile_mode==2 ? asynchronous->execute() : profiled->step();
            float total;cudaCheck(cudaEventElapsedTime(&total,profiled->begin,profiled->done));
            samples<<i+1<<','<<profiled->forward_ms<<','<<profiled->backward_ms<<','<<total<<','<<wall<<'\n';
        }
    }
    cudaCheck(cudaProfilerStop());
    read(*profiled,actual);compare(input_zero,actual,
#ifdef ENABLE_FP32
                                   profile_mode==2 && recovery_chunk_rows>0
#else
#if defined(ENABLE_CUDA_CORE_FORWARD) || defined(ENABLE_FP16_SIMT_RECOVERY) || defined(ENABLE_FP16_FUSED_PAIR)
                                   profile_mode==2
#else
                                   false
#endif
#endif
                                   );
    baseline->set_input(0);
    synchronous->set_input(0);
    for(int i=0;i<warmup;++i) {baseline->step();synchronous->step();asynchronous->execute();}
    std::ofstream comparison(output/"comparison.csv");
    comparison<<"mode,iteration,forward_gpu_ms,backward_gpu_ms,total_gpu_ms,wall_ms\n"<<std::setprecision(10);
    const char* names[]={"no_checkpoint","sync_checkpoint","async_checkpoint"};
    IdenticalRunner* runners[]={baseline,synchronous,asynchronous};
    double totals[3]={0,0,0};
    for(int i=0;i<iterations;++i) for(int offset=0;offset<3;++offset) {
        int mode=(i+offset)%3;
        auto* runner=runners[mode];
        double wall=mode==2 ? asynchronous->execute() : runner->step();
        float total;cudaCheck(cudaEventElapsedTime(&total,runner->begin,runner->done));
        comparison<<names[mode]<<','<<i+1<<','<<runner->forward_ms<<','<<runner->backward_ms<<','<<total<<','<<wall<<'\n';
        totals[mode]+=total;
    }
    comparison.flush();
    for(int mode=0;mode<3;++mode) printf("COMPARE %s: %.4f ms GPU/iteration (%d iterations)\n",names[mode],totals[mode]/iterations,iterations);
    if(compare_schedules) {
        std::ofstream schedules(output/"schedule_comparison.csv");
        schedules<<"schedule,round,total_gpu_ms,wall_ms\n"<<std::setprecision(10);
        double schedule_totals[2]={0,0};
        for(int i=0;i<iterations;++i) {
            for(int offset=0;offset<2;++offset) {
                int serial=(i+offset)%2;
                asynchronous->serialize_recovery=serial!=0;
                double wall=asynchronous->execute();
                float total;
                cudaCheck(cudaEventElapsedTime(&total,asynchronous->begin,asynchronous->done));
                schedules<<(serial?"serialized":"overlap")<<','<<i+1<<','<<total<<','<<wall<<'\n';
                schedule_totals[serial]+=total;
            }
        }
        for(int serial=0;serial<2;++serial)
            printf("SCHEDULE %s: %.4f ms GPU/iteration (%d rounds)\n",
                   serial?"serialized":"overlap",schedule_totals[serial]/iterations,iterations);
        asynchronous->serialize_recovery=true;
        read(*asynchronous,actual);
        compare(input_zero,actual,
#ifdef ENABLE_FP32
                recovery_chunk_rows>0
#elif defined(ENABLE_CUDA_CORE_FORWARD) || defined(ENABLE_FP16_SIMT_RECOVERY) || defined(ENABLE_FP16_FUSED_PAIR)
                true
#else
                false
#endif
                );
    }
#ifdef ENABLE_FP16_FUSED_PAIR
    {
        std::vector<unsigned long long> times((size_t)(layers/2)*32*8);
        cudaCheck(cudaMemcpy(times.data(),asynchronous->fused_warp_times,
                             times.size()*sizeof(times[0]),cudaMemcpyDeviceToHost));
        std::ofstream clocks(output/"fused_warp_intervals.csv");
        clocks<<"pair,block,simt_start_clock,simt_end_clock,tensor_start_clock,tensor_end_clock,overlap_cycles\n";
        std::vector<unsigned long long> overlaps;
        for(int pair=0;pair<layers/2;++pair) for(int block=0;block<32;++block) {
            const auto* t=times.data()+((size_t)pair*32+block)*8;
            auto simt_start=std::min(t[0],t[2]);
            auto simt_end=std::max(t[1],t[3]);
            auto tensor_start=std::min(t[4],t[6]);
            auto tensor_end=std::max(t[5],t[7]);
            auto overlap=std::min(simt_end,tensor_end)>std::max(simt_start,tensor_start)
                ?std::min(simt_end,tensor_end)-std::max(simt_start,tensor_start):0;
            overlaps.push_back(overlap);
            clocks<<pair<<','<<block<<','<<simt_start<<','<<simt_end<<','
                  <<tensor_start<<','<<tensor_end<<','<<overlap<<'\n';
        }
        std::sort(overlaps.begin(),overlaps.end());
        printf("FUSED warp interval overlap: median %llu SM clock cycles, positive %zu/%zu CTAs\n",
               overlaps[overlaps.size()/2],std::count_if(overlaps.begin(),overlaps.end(),
                   [](unsigned long long v){return v>0;}),overlaps.size());
    }
#endif
    std::ofstream validation(output/"validation.json");
    validation<<"{\"iterations\":"<<iterations<<",\"warmup_outside_capture\":"<<warmup
              <<",\"layers\":"<<layers<<",\"width\":"<<width<<",\"tokens\":"<<rows<<",\"parameters\":"<<parameters
              <<",\"precision\":\""
#ifdef ENABLE_FP32_TF32_BACKWARD
              <<"FP32 storage; IEEE FP32 forward GEMMs; TF32 tensor-core backward GEMMs"
#elif defined(ENABLE_FP16_FUSED_PAIR)
              <<"FP16 storage; FP32 accumulation; "
              <<(fused_forward_tensor?"WMMA tensor-core":"SIMT CUDA-core")
              <<" checkpoint recovery and WMMA tensor-core odd backward in one kernel"
#else
              <<tensor_precision
#endif
              <<"\",\"forward_backend\":\""
#ifdef ENABLE_FP16_FUSED_PAIR
              <<"cublaslt_fp16_tensor_cores"
#elif defined(ENABLE_CUDA_CORE_FORWARD)
#ifdef ENABLE_HYBRID_RECONSTRUCTION
              <<"cutlass_half_simt_half_tensor_recovery"
#else
              <<"cublaslt_pedantic_simt_recovery"
#endif
#elif defined(ENABLE_FP16_SIMT_RECOVERY)
#ifdef ENABLE_FP16_SIMT_RECOVERY_SMALL_TILE
              <<"cutlass_fp16_simt_small_tile_recovery"
#elif defined(ENABLE_FP16_SIMT_RECOVERY_LARGE_TILE)
              <<"cutlass_fp16_simt_large_tile_recovery"
#else
              <<"cutlass_fp16_simt_recovery"
#endif
#else
#ifdef ENABLE_FP32
#ifdef ENABLE_FP32_TF32_BACKWARD
              <<"fp32_forward_tf32_backward"
#else
              <<"cublaslt_ieee_fp32"
#endif
#else
              <<"cublaslt_tensor_cores"
#endif
#endif
              <<"\",\"cuda_graph\":"<<(!eager?"true":"false")
#ifdef ENABLE_FP16_FUSED_PAIR
              <<",\"graph_scope\":\"even_backward_only\",\"streams\":2,\"pair_backend\":\""
              <<(fused_forward_tensor?"warp_specialized_wmma_recovery_wmma_backward":"warp_specialized_simt_recovery_wmma_backward")
              <<"\",\"lookahead\":1,"
#else
              <<",\"graph_scope\":\"per_layer\",\"streams\":3,\"lookahead\":1,"
#endif
              <<"\"serialize_paired_recovery\":"<<(serialize_paired_recovery?"true":"false")
              <<",\"compare_schedules\":"<<(compare_schedules?"true":"false")<<","
              <<"\"simt_percent\":"<<simt_percent<<",\"recovery_chunk_rows\":"<<recovery_chunk_rows<<","
              <<"\"checkpointed_layers\":"<<layers/2<<",\"optimizer\":false,\"validation_inputs\":3,"
              <<"\"parameter_gradient_elements_per_input\":"<<parameters<<",\"output_elements_per_input\":"<<n
              <<",\"input_gradient_elements_per_input\":"<<n<<",\"exact_mismatches\":"
#if defined(ENABLE_CUDA_CORE_FORWARD) || defined(ENABLE_FP16_SIMT_RECOVERY) || defined(ENABLE_FP16_FUSED_PAIR)
              <<"null,\"relative_l2_limit\":0.05"
#elif defined(ENABLE_FP32)
              <<(recovery_chunk_rows?"null,\"relative_l2_limit\":0.001":"0")
#else
              <<"0"
#endif
              <<",\"post_iteration_check_passed\":true}\n";
    printf("PASS: %d measured async iterations completed; validation passed.\n",iterations);
    delete baseline;delete synchronous;
    delete asynchronous;
    cublaslt_handle=original_handle;cublaslt_workspace=original_workspace;
    GPT2 unused;gpt2_init_common(&unused);common_free(unused);
    return 0;
}
