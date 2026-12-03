// Execute Checkmate operations with Experiment 1's unchanged native kernels.
#include <cuda_runtime.h>
#include <unordered_map>
#include <algorithm>
static std::unordered_map<void*,size_t> live_allocations;
static size_t live_bytes=0, peak_bytes=0;
static cudaError_t tracked_malloc(void** p,size_t bytes) {
    auto status=cudaMalloc(p,bytes);
    if(status==cudaSuccess) {live_allocations[*p]=bytes;live_bytes+=bytes;peak_bytes=std::max(peak_bytes,live_bytes);}
    return status;
}
static cudaError_t tracked_free(void* p) {
    auto status=cudaFree(p);
    if(status==cudaSuccess) {auto it=live_allocations.find(p);if(it!=live_allocations.end()){live_bytes-=it->second;live_allocations.erase(it);}}
    return status;
}
#define cudaMalloc tracked_malloc
#define cudaFree tracked_free
#define main experiment1_main
#include "../../../01_native_cuda_checkpointing/src/benchmark.cu"
#undef main
#undef cudaMalloc
#undef cudaFree

struct Task {char kind;int layer,slot,replay;};
struct ScheduledRunner : Runner {
    std::vector<Task> tasks;
    std::vector<cudaEvent_t> pool_ready,pool_consumed;
    std::vector<float> costs;
    cudaEvent_t recovery_join,forward_fork;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t graph_exec=nullptr;
    int* pinned_workload=nullptr;
    int4* pinned_buckets=nullptr;
    bool early_stop=false;
    cudaStream_t previous_main=nullptr,priority_main=nullptr;
    ScheduledRunner(GPT2& model,int mode,const std::vector<Task>& plan,int count,int length,bool early_stop_=false,bool priority=false)
        : Runner(model,mode,1,length,nullptr,count),tasks(plan),early_stop(early_stop_) {
        for(int i=0;i<count;++i) {
            cudaEvent_t a,b;cudaCheck(cudaEventCreateWithFlags(&a,cudaEventDisableTiming));
            cudaCheck(cudaEventCreateWithFlags(&b,cudaEventDisableTiming));pool_ready.push_back(a);pool_consumed.push_back(b);
        }
        cudaCheck(cudaEventCreateWithFlags(&recovery_join,cudaEventDisableTiming));
        cudaCheck(cudaEventCreateWithFlags(&forward_fork,cudaEventDisableTiming));
        cudaCheck(cudaMallocHost((void**)&pinned_workload,workload.size()*sizeof(int)));
        cudaCheck(cudaMallocHost((void**)&pinned_buckets,buckets.size()*sizeof(int4)));
        if(priority && mode==2) {
            int least,greatest;cudaCheck(cudaDeviceGetStreamPriorityRange(&least,&greatest));
            previous_main=main_stream;
            cudaCheck(cudaStreamCreateWithPriority(&priority_main,cudaStreamNonBlocking,greatest));
            main_stream=priority_main;compute->stream=main_stream;
        }
    }
    void discard_graph() {
        if(graph_exec){cudaCheck(cudaGraphExecDestroy(graph_exec));graph_exec=nullptr;}
        if(graph){cudaCheck(cudaGraphDestroy(graph));graph=nullptr;}
    }
    void set_inputs(int variant) {
        discard_graph();
        Runner::set_inputs(variant);
    }
    void enqueue(bool calibrate,std::vector<std::array<cudaEvent_t,2>>& markers,bool capturing=false) {
        unsigned event_flags=capturing ? cudaEventRecordExternal : cudaEventRecordDefault;
        for(auto event:pool_consumed) cudaCheck(cudaEventRecord(event,main_stream));
        cudaCheck(cudaEventRecordWithFlags(step_start,main_stream,event_flags));
        compute->select();auto p=m.params;auto g=m.grads;
        encoder_forward(residuals,device_inputs,p.wte,p.wpe,B,T,C,main_stream);
        for(size_t i=0;i<tasks.size();++i) {
            auto task=tasks[i];auto stream=(task.kind=='F' && task.replay && mode==2)?recovery_stream:main_stream;
            if(calibrate) cudaCheck(cudaEventRecord(markers[i][0],stream));
            if(task.kind=='F') {
                auto& execution=(task.replay && mode==2)?*recovery:*compute;
                if(task.replay && mode==2) {
                    cudaCheck(cudaStreamWaitEvent(stream,forward_fork,0));
                    cudaCheck(cudaStreamWaitEvent(stream,pool_consumed[task.slot],0));
                }
                NvtxRange range(task.replay?"Recovery":"Initial",task.layer);
                block_forward(task.layer,*schedule_pool[task.slot],task.replay?recovery_output:residuals+(task.layer+1)*n,execution,early_stop && task.replay);
                cudaCheck(cudaEventRecord(pool_ready[task.slot],stream));
            } else if(task.kind=='H') {
                compute->select();
                layernorm_forward(lnf,lnf_mean,lnf_rstd,residuals+L*n,p.lnfw,p.lnfb,B,T,C,main_stream);
                matmul_forward_cublaslt(logits,lnf,p.wte,nullptr,B,T,C,m.config.padded_vocab_size,main_stream);
                fused_classifier(logits,losses,1.0f/(B*T),device_targets,B,T,m.config.vocab_size,m.config.padded_vocab_size,True,main_stream);
                cudaCheck(cudaEventRecordWithFlags(forward_ready,main_stream,event_flags));
                cudaCheck(cudaEventRecord(forward_fork,main_stream));
            } else if(task.kind=='D') {
                compute->select();NvtxRange range("Backward head");
                matmul_backward(dl_btc,g.wte,nullptr,logits,lnf,p.wte,back_scratch,B,T,C,m.config.padded_vocab_size,main_stream);
                layernorm_backward(dresidual,g.lnfw,g.lnfb,back_scratch,dl_btc,residuals+L*n,p.lnfw,lnf_mean,lnf_rstd,B,T,C,main_stream);
            } else if(task.kind=='B') {
                cudaCheck(cudaStreamWaitEvent(main_stream,pool_ready[task.slot],0));
                NvtxRange range("Backward",task.layer);
                block_backward(task.layer,*schedule_pool[task.slot]);
                cudaCheck(cudaEventRecord(pool_consumed[task.slot],main_stream));
            } else {fprintf(stderr,"Invalid task\n");exit(1);}
            if(calibrate) cudaCheck(cudaEventRecord(markers[i][1],stream));
        }
        compute->select();
        encoder_backward(g.wte,g.wpe,(floatX*)back_scratch,pinned_workload,pinned_buckets,dresidual,device_inputs,inputs.data(),B,T,C,12345,main_stream);
        global_sum_deterministic(loss_sum,losses,B*T,main_stream);
        cudaCheck(cudaMemcpyAsync(host_loss,loss_sum,sizeof(float),cudaMemcpyDeviceToHost,main_stream));
        if(mode==2) {
            cudaCheck(cudaEventRecord(recovery_join,recovery_stream));
            cudaCheck(cudaStreamWaitEvent(main_stream,recovery_join,0));
        }
        cudaCheck(cudaEventRecordWithFlags(step_done,main_stream,event_flags));
    }
    void capture_graph() {
        discard_graph();
        cudaCheck(cudaDeviceSynchronize());
        std::vector<std::array<cudaEvent_t,2>> markers;
        cudaCheck(cudaStreamBeginCapture(main_stream,cudaStreamCaptureModeGlobal));
        enqueue(false,markers,true);
        cudaCheck(cudaStreamEndCapture(main_stream,&graph));
        cudaCheck(cudaGraphInstantiate(&graph_exec,graph,priority_main?cudaGraphInstantiateFlagUseNodePriority:0));
    }
    double execute(bool calibrate=false) {
        cudaCheck(cudaMemsetAsync(m.grads_memory,0,m.num_parameters_bytes,main_stream));
        cudaCheck(cudaMemsetAsync(losses,0,nt*sizeof(float),main_stream));
        cudaCheck(cudaMemsetAsync(dresidual,0,n*sizeof(floatX),main_stream));
        cudaCheck(cudaDeviceSynchronize());
        std::vector<std::array<cudaEvent_t,2>> markers;
        if(calibrate) for(auto task:tasks) {
            std::array<cudaEvent_t,2> e;cudaCheck(cudaEventCreate(&e[0]));cudaCheck(cudaEventCreate(&e[1]));markers.push_back(e);
        }
        auto start=std::chrono::steady_clock::now();
        if(graph_exec && !calibrate) cudaCheck(cudaGraphLaunch(graph_exec,main_stream));
        else enqueue(calibrate,markers);
        cudaCheck(cudaDeviceSynchronize());
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        cudaCheck(cudaEventElapsedTime(&last_forward_ms,step_start,forward_ready));
        cudaCheck(cudaEventElapsedTime(&last_backward_ms,forward_ready,step_done));
        if(calibrate) {costs.clear();for(auto e:markers){float value;cudaCheck(cudaEventElapsedTime(&value,e[0],e[1]));costs.push_back(value);cudaCheck(cudaEventDestroy(e[0]));cudaCheck(cudaEventDestroy(e[1]));}}
        return ms;
    }
    ~ScheduledRunner(){discard_graph();if(priority_main){main_stream=previous_main;cudaCheck(cudaStreamDestroy(priority_main));}cudaCheck(cudaFreeHost(pinned_workload));cudaCheck(cudaFreeHost(pinned_buckets));cudaCheck(cudaEventDestroy(recovery_join));cudaCheck(cudaEventDestroy(forward_fork));for(auto e:pool_ready)cudaCheck(cudaEventDestroy(e));for(auto e:pool_consumed)cudaCheck(cudaEventDestroy(e));}
};

int main(int argc,char** argv) {
    std::string mode="base",descriptor="d36";std::filesystem::path output="experiments/nirajan_experiments/02_checkmate_schedule/results/native/base",plan_file,compare_plan;
    int steps=120,sequence_length=1024;bool profile=false,use_graph=false,early_stop=false,priority=false;
    for(int i=1;i<argc;++i) {
        if(!strcmp(argv[i],"--mode") && i+1<argc) mode=argv[++i];
        else if(!strcmp(argv[i],"--model") && i+1<argc) descriptor=argv[++i];
        else if(!strcmp(argv[i],"--output") && i+1<argc) output=argv[++i];
        else if(!strcmp(argv[i],"--plan") && i+1<argc) plan_file=argv[++i];
        else if(!strcmp(argv[i],"--compare-plan") && i+1<argc) compare_plan=argv[++i];
        else if(!strcmp(argv[i],"--steps") && i+1<argc) steps=atoi(argv[++i]);
        else if(!strcmp(argv[i],"--profile")) profile=true;
        else if(!strcmp(argv[i],"--cuda-graphs")) use_graph=true;
        else if(!strcmp(argv[i],"--replay-early-stop")) early_stop=true;
        else if(!strcmp(argv[i],"--backward-priority")) priority=true;
        else if(!strcmp(argv[i],"--sequence-length") && i+1<argc) sequence_length=atoi(argv[++i]);
        else {fprintf(stderr,"Invalid argument\n");return 1;}
    }
    if(steps<2 || sequence_length<4 || sequence_length%4 || (mode!="base" && mode!="sync" && mode!="async"))return 1;
    if(!compare_plan.empty() && (mode!="async" || use_graph)){fprintf(stderr,"Paired comparison requires eager async mode\n");return 1;}
    std::filesystem::create_directories(output);
    char empty[]="",method[]="mpi";multi_gpu_config=multi_gpu_config_init(-1,-1,-1,empty,empty,method);common_start(false,true);
    auto original_handle=cublaslt_handle;void* original_workspace=cublaslt_workspace;
    GPT2 m;gpt2_init_common(&m);gpt_build_from_descriptor(&m,descriptor.c_str());
    if(sequence_length>m.config.max_seq_len){fprintf(stderr,"Sequence length %d exceeds model context %d\n",sequence_length,m.config.max_seq_len);return 1;}
    m.grads_memory=malloc_and_point_parameters(&m.grads,m.param_elements,m.param_sizeof);
    int L=m.config.num_layers,count=L;std::vector<Task> base_plan,plan;
    for(int l=0;l<L;++l)base_plan.push_back({'F',l,l,0});
    base_plan.push_back({'H',-1,-1,0});base_plan.push_back({'D',-1,-1,0});
    for(int l=L-1;l>=0;--l)base_plan.push_back({'B',l,l,0});
    if(mode=="base") plan=base_plan;
    else {std::ifstream input(plan_file);if(!(input>>count)||count<1)return 1;Task task;while(input>>task.kind>>task.layer>>task.slot>>task.replay)plan.push_back(task);if(plan.empty())return 1;}
    std::vector<Task> sync_plan;
    if(!compare_plan.empty()) {
        int sync_count;std::ifstream input(compare_plan);
        if(!(input>>sync_count)||sync_count>count||sync_count<1)return 1;
        Task task;while(input>>task.kind>>task.layer>>task.slot>>task.replay)sync_plan.push_back(task);
        if(sync_plan.empty())return 1;
    }
    std::vector<floatX> reference(m.num_parameters),actual(m.num_parameters);
    std::array<float,3> reference_loss;
    {
        ScheduledRunner reference_run(m,0,base_plan,L,sequence_length);
        for(int batch=0;batch<3;++batch) {
            reference_run.set_inputs(batch);reference_run.execute();reference_loss[batch]=*reference_run.host_loss/(float)sequence_length;
            cudaCheck(cudaMemcpy(reference.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
            std::ofstream f(output/("reference_"+std::to_string(batch)+".bin"),std::ios::binary);f.write((char*)reference.data(),m.num_parameters_bytes);
        }
    }
    // The reference activation pool has been released. Validate the selected
    // replay/execution policy against the full original 32-MiB-workspace run.
    std::ofstream validation(output/"validation.json");validation<<"{\"mode\":\""<<mode<<"\",\"checks\":[";
    {
        ScheduledRunner run(m,mode=="async"?2:mode=="sync"?1:0,plan,count,sequence_length,early_stop,priority);
        for(int batch=0;batch<3;++batch) {
            run.set_inputs(batch);
            if(use_graph){run.execute();run.capture_graph();}
            run.execute();
            auto file=output/("reference_"+std::to_string(batch)+".bin");std::ifstream f(file,std::ios::binary);f.read((char*)reference.data(),m.num_parameters_bytes);f.close();if(batch!=0)std::filesystem::remove(file);
            cudaCheck(cudaMemcpy(actual.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
            size_t bad=0;double error=0;
            for(size_t i=0;i<actual.size();++i){float a=(float)actual[i],b=(float)reference[i];bad+=!std::isfinite(a)||!std::isfinite(b)||a!=b;error=std::max(error,fabs((double)a-b));}
            float loss=*run.host_loss/(float)sequence_length;if(bad || !std::isfinite(loss) || loss!=reference_loss[batch]) {fprintf(stderr,"FAIL %s batch %d: %zu mismatches\n",mode.c_str(),batch,bad);return 1;}
            validation<<(batch?",":"")<<"{\"batch\":"<<batch<<",\"gradient_elements\":"<<actual.size()<<",\"max_abs_error\":"<<error<<"}";
            printf("PASS %s batch %d: %zu exact gradients\n",mode.c_str(),batch,actual.size());fflush(stdout);
        }
        validation<<"]}\n";validation.close();reference.clear();reference.shrink_to_fit();actual.clear();actual.shrink_to_fit();
        run.set_inputs(0);
        if(use_graph){run.execute();run.capture_graph();}
        for(int i=0;i<10;++i)run.execute();
        if(mode=="base") {
            std::vector<double> costs(plan.size(),0.0);
            for(int j=0;j<10;++j){run.execute(true);for(size_t i=0;i<costs.size();++i)costs[i]+=run.costs[i]/10;}
            std::ofstream cost(output/"costs.csv");cost<<"kind,layer,ms\n";for(size_t i=0;i<plan.size();++i)cost<<plan[i].kind<<','<<plan[i].layer<<','<<costs[i]<<'\n';
        }
        peak_bytes=live_bytes;
        std::ofstream breakdown(output/"memory_breakdown.csv");breakdown<<"category,bytes,mib\n"<<std::setprecision(12);
        size_t reported=0;
        auto category=[&](const char* name,size_t bytes){breakdown<<name<<','<<bytes<<','<<bytes/1048576.0<<'\n';reported+=bytes;};
        category("weights",m.num_parameters_bytes);category("gradients",m.num_parameters_bytes);
        size_t workspace_count=3;
        category("explicit cuBLASLt workspaces",workspace_count*cublaslt_workspace_size);
        category("block activation pool",count*((15*run.n+run.attention)*sizeof(floatX)+4*run.nt*sizeof(float)));
        category("boundary residuals",(run.L+1)*run.n*sizeof(floatX));
        category("logits",run.nt*m.config.padded_vocab_size*sizeof(floatX));
        category("other fixed buffers",live_bytes-reported);
        std::ofstream setup(output/"configuration.json");setup<<"{\"backward_priority\":"<<(priority?"true":"false")<<",\"replay_early_stop\":"<<(early_stop?"true":"false")<<",\"cuda_graphs\":"<<(use_graph?"true":"false")<<",\"compact\":false,\"workspace_mib\":32,\"pool_slots\":"<<count<<",\"layers\":"<<L<<",\"model_descriptor\":\""<<descriptor<<"\",\"sequence_length\":"<<sequence_length<<",\"batch_size\":1,\"reference_workspace_mib\":32,\"parameter_bytes\":"<<m.num_parameters_bytes<<"}\n";
        std::ofstream raw(output/"samples.csv");raw<<"iteration,mode,wall_ms,forward_ms,backward_ms\n"<<std::setprecision(10);
        std::vector<double> wall,forward,backward;
        auto loop_start=std::chrono::steady_clock::now();
        for(int i=0;i<steps;++i){double ms=run.execute();wall.push_back(ms);forward.push_back(run.last_forward_ms);backward.push_back(run.last_backward_ms);raw<<i+1<<','<<mode<<','<<ms<<','<<run.last_forward_ms<<','<<run.last_backward_ms<<'\n';}
        double total=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-loop_start).count();
        // Check repeated slot/event reuse, not just the initial validation steps.
        reference.resize(m.num_parameters);actual.resize(m.num_parameters);
        auto reference_file=output/"reference_0.bin";std::ifstream final_reference(reference_file,std::ios::binary);
        final_reference.read((char*)reference.data(),m.num_parameters_bytes);final_reference.close();std::filesystem::remove(reference_file);
        cudaCheck(cudaMemcpy(actual.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
        size_t final_bad=0;for(size_t i=0;i<actual.size();++i)final_bad+=!std::isfinite((float)actual[i]) || (float)actual[i]!=(float)reference[i];
        bool loss_equal=std::isfinite(*run.host_loss) && *run.host_loss/(float)sequence_length==reference_loss[0];
        std::ofstream final_check(output/"postrun_validation.json");final_check<<"{\"gradient_elements\":"<<actual.size()<<",\"exact_mismatches\":"<<final_bad<<",\"loss_exact\":"<<(loss_equal?"true":"false")<<",\"iterations\":"<<steps<<"}\n";final_check.close();
        if(final_bad || !loss_equal){fprintf(stderr,"FAIL postrun %s: %zu gradient mismatches\n",mode.c_str(),final_bad);return 1;}
        printf("PASS postrun %s: %zu exact gradients after %d iterations\n",mode.c_str(),actual.size(),steps);
        auto mean=[](const std::vector<double>& v){return std::accumulate(v.begin(),v.end(),0.0)/v.size();};
        size_t block_bytes=(15*run.n+run.attention)*sizeof(floatX)+4*run.nt*sizeof(float);
        std::ofstream summary(output/"summary.csv");summary<<std::setprecision(10)<<"mode,iterations,total_training_ms,sum_iteration_ms,mean_iteration_ms,mean_forward_ms,mean_backward_ms,peak_allocated_bytes,block_activation_bytes,pool_slots\n";
        summary<<mode<<','<<steps<<','<<total<<','<<std::accumulate(wall.begin(),wall.end(),0.0)<<','<<mean(wall)<<','<<mean(forward)<<','<<mean(backward)<<','<<peak_bytes<<','<<count*block_bytes<<','<<count<<'\n';
        printf("%s: total %.3f ms, iteration %.3f ms, backward %.3f ms, tracked GPU peak %.3f MiB\n",mode.c_str(),total,mean(wall),mean(backward),peak_bytes/1048576.0);fflush(stdout);
        if(!sync_plan.empty()) {
            // Reuse one physical pool to fit in VRAM and eliminate separate-run
            // drift. Both policies use identical inputs, weights and replay rules.
            std::ofstream paired(output/"paired_samples.csv");
            paired<<"round,mode,iteration,wall_ms,forward_ms,backward_ms\n"<<std::setprecision(10);
            std::ofstream checks(output/"paired_validation.json");checks<<"{\"gradient_elements\":"<<m.num_parameters<<",\"checks\":[";
            bool first=true;
            for(int round=0;round<12;++round) {
                for(int pos=0;pos<2;++pos) {
                    bool asynchronous=((round+pos)%2)==1;
                    run.mode=asynchronous?2:1;run.tasks=asynchronous?plan:sync_plan;
                    for(int warmup=0;warmup<2;++warmup)run.execute();
                    double round_total=0;
                    for(int i=0;i<10;++i) {
                        double ms=run.execute();round_total+=ms;
                        paired<<round<<','<<(asynchronous?"async":"sync")<<','<<i<<','<<ms<<','<<run.last_forward_ms<<','<<run.last_backward_ms<<'\n';
                    }
                    if(round==0||round==11) {
                        cudaCheck(cudaMemcpy(actual.data(),m.grads_memory,m.num_parameters_bytes,cudaMemcpyDeviceToHost));
                        size_t bad=0;for(size_t i=0;i<actual.size();++i)bad+=!std::isfinite((float)actual[i])||(float)actual[i]!=(float)reference[i];
                        bool same_loss=*run.host_loss/(float)sequence_length==reference_loss[0];
                        checks<<(first?"":",")<<"{\"round\":"<<round<<",\"mode\":\""<<(asynchronous?"async":"sync")<<"\",\"exact_mismatches\":"<<bad<<",\"loss_exact\":"<<(same_loss?"true":"false")<<"}";
                        first=false;
                        if(bad||!same_loss){fprintf(stderr,"FAIL paired validation\n");return 1;}
                    }
                    printf("paired round %d %s: %.3f ms\n",round,asynchronous?"async":"sync",round_total/10);fflush(stdout);
                }
            }
            checks<<"]}\n";
            run.mode=2;run.tasks=plan;
        }
        reference.clear();reference.shrink_to_fit();actual.clear();actual.shrink_to_fit();
        if(profile){cudaCheck(cudaProfilerStart());for(int i=0;i<2;++i){NvtxRange label(mode.c_str());run.execute();}cudaCheck(cudaProfilerStop());}
    }
    cublaslt_handle=original_handle;cublaslt_workspace=original_workspace;gpt2_free(&m);common_free(m);
    return 0;
}
