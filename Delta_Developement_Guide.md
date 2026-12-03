# Delta development guide

## Run this repository on Delta

The smoke job exercises this repository's single-GPU activation checkpointing experiments. The Actuary incident history below covers a separate workload.

Stage this checkout on Delta in shared project or scratch storage. On the login node, use `module avail` to select a CUDA toolkit (12.4 or newer for the green context declarations) and a compatible GCC. Activate a Python environment with CUDA-enabled PyTorch, `cvxpy`, `scipy` with MILP support, and `toposort`. Install dependencies before requesting a GPU. Keep the same environment for compilation and execution, and keep toolkit driver stubs out of `LD_LIBRARY_PATH`.

From the checkout root, set `DELTA_ACCOUNT` to your GPU allocation account and `RUN_PARENT` to an existing writable shared directory. If the Python environment is outside `PATH`, export `PYTHON` as its absolute interpreter path before submitting.

```bash
sbatch --account="$DELTA_ACCOUNT" --partition=gpuA100x4 \
  experiments/delta-smoke.sbatch "$PWD" "$RUN_PARENT"
```

The job detects the allocated GPU architecture and builds the three Linux executables on the compute node. It runs a small native GPT-2 benchmark, generates and validates synchronous and asynchronous Checkmate plans, and exercises both the PyTorch stream benchmark and the fused CUDA probe. It leaves validation artifacts and reports in a fresh directory under `RUN_PARENT`. For a pass, require Slurm `COMPLETED` with exit code `0:0` and the final `Delta smoke passed.` line in `checkpoint-smoke-JOB_ID.log`. The short run checks execution and correctness. Run longer measurements separately for performance claims and qualify optional modes such as SM partitioning and FP8 on their intended hardware.

See the [NCSA Delta job guide](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html) for allocation and partition options.

This is the incident register for the Actuary Delta checkpoint validation campaign through November 18, 2026. Repeated errors with the same cause are grouped. Each entry identifies the failure boundary, what changed, and the strongest verification available. GCP and local results are identified separately where they led to a Delta fix.

## Before using an allocation

1. Keep the submitted source and launch scripts immutable. Record the Actuary revision, native pins, overlay hashes, image digest, model, rank layout, precision, checkpoint destination, and failure schedule.
2. Match the launcher to the allocated node count and verify GPU placement. Use the target container for the native build and runtime. An executable source-mounted wrapper must dispatch builds separately from training and pass rank, CUDA, NCCL, and baseline environment variables.
3. Budget GPU, host, and disk peaks separately. Include live training state, temporary pack/restore allocations, every retained copy, staging, and runtime overhead. Check job and step cgroups. Check the actual Lustre pool and project quota in addition to filesystem free space.
4. Use a fresh run directory and unique socket identities. Keep automatic correctness runs free of profiling and separate preflight training unless the experiment calls for those. If a readiness run is needed, give it a separate namespace.
5. Preserve the allocation during development. Run trainers as separate Slurm steps under a coordinator and verify the old steps have exited before launching replacements. A wall-time request is a maximum. A batch script that exits early gives up its allocation.
6. Preserve Slurm accounting, the coordinator log, all rank and holder logs, actual failure events, and result and audit JSON. Select a complete committed generation shared by every rank. Check that every rank actually loaded it and made finite, strictly increasing updates. Keep failures and fallback runs in the record.

Useful read-only checks inside the relevant environment:

```sh
squeue -j JOB_ID
squeue --start -j JOB_ID
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,NodeList
scontrol show job JOB_ID
lfs project -d RUN_DIRECTORY
lfs getstripe RUN_DIRECTORY
lfs quota -p PROJECT_ID --pool POOL MOUNT
```

Priority or Resources is a pending reason. A zero-runtime cancellation supplies no training evidence. Inspect the first worker/build error before attributing a downstream coordinator exception, timeout, NCCL reset, or failed result write.

## Slurm, deployment and shared storage

| Incident / symptom | Cause and failure boundary | Change and verification |
|---|---|---|
| CheckFreq 23616671 exited before training | The submitted launcher asserted a host count of 2 or 4, while Delta granted three. | The newer launcher accepts at least two hosts and computes compatible rank divisors. Historical small Delta CheckFreq ran successfully on three nodes. |
| Gemini 23616571 reported an existing recovery socket | Preflight and timed training used the same incident-0 socket identity. | Include the run/output identity in the socket name and isolate or skip duplicate preflight. A later passing Delta run launched without preflight. |
| PCcheck 23673594 reported `runtime.py: unrecognized arguments: build` | The shared profiling wrapper treated a native build's `--out` as a trainer log and routed the builder into training. | Exclude the `build` subcommand from profiling and turn profiling off in correctness runs. PCcheck and DataStates shell dispatch regressions passed. |
| PCcheck 23616597 could not load `libpmem.so.1` | The rank's runtime lacked the PMEM shared library. The job exited before recovery. | Build for Delta in the baseline container, include the dependency, and load the library on participating nodes. Delta 23804079 completed a native build and GPU recovery with the pinned checkout and recorded overlays. |
| DataStates 23616598 reported missing `CMakeCache.txt` and quota errors | The build lost or lacked its configured build directory. The batch also reported quota exhaustion. The evidence does not prove the latter caused the former. | Use a fresh writable build directory, target-built native package, and sufficient quota. The later Delta native build ran successfully. |
| DataStates pin missing in the staged clone | The staged repository did not contain the expected native commit. | Transfer the pinned history in a Git bundle and verify the detached revision. |
| Staging failed on a Hugging Face cache file with mode 0600 | The shared weights snapshot contained downloader metadata owned by another user and unreadable to the job. | Skip the cache metadata directory during staging. Preserve and verify the model files the trainer reads. |
| Older Delta step stdout/stderr disappeared from node-local `/tmp` | Slurm step output and user processes likely saw different private temporary-directory views. Trainer-written files still existed. | Write Slurm step console logs to the shared run folder. Keep trainer events separately. See the transport notes for the namespace hypothesis. |
| Free-port probe returned invalid JSON on a large run | Separate nodes' stdout interleaved when a long JSON line exceeded a Slurm I/O message boundary. | Bound each probe line and assemble bounded records on the coordinator. |
| Delta maintenance rejected CheckFreq submissions | The site scheduler wrapper rejected the request before an allocation existed. | Preserve and verify the staged release, then retry when service returns with approval for a new submission. The rejection does not qualify the workload. |
| Wrong job partition, pending Priority, or no start estimate | An interactive partition name alone does not imply an interactive shell, or immediate placement of three nodes. | Check submission type, partition, resources, and accounting. Use an active scoped allocation for development steps. |
| Profiles rejected numeric PCcheck memory ratio, found in GCP | The trainer flag schema expects a string value. | Generate `"1.0"`, validate the profile, and check rank assignment before launch. |
| ByteCheckpoint postprocessing exited 126 on GCP | A live shell script was replaced while being read, invalidating its current read position. | Deploy immutable scripts or atomically replace them. Independently rerun the audit and preserve the original exit. |

## Gemini

| Incident / symptom | Cause and failure boundary | Change and verification |
|---|---|---|
| 23269126 refused host memory | Own copies, replicas, retained generations, and trainer buffers exceeded admission. | Keep admission enabled. Account by owner and phase, and use shared holder pages where supported. The exact main32 configuration still requires a measured fit. |
| First or later GPU checkpoint out of memory | Packing briefly held two full GPU allocations, or native tensor views kept the prior send pack alive. | Pack into one final allocation and clear completed send references only after synchronization. Release obsolete loaded CPU trees after native initialization. Shared receive uses holder-backed pages instead of copying payloads to a second CPU allocation. |
| 23692507 reported a socket timeout after native step 4 | The own-GPU export began and never reached its CPU-copy completion marker. The exact CUDA operation that stalled is unresolved. | Export ordering and hard-link retention reduced work but did not fix the stall. Move recoverable state out of trainers into independent CPU holders. |
| 23711966 timed out waiting for ranks 2 and 3 | Those ranks entered communication abort and never logged completion. NCCL logged an ALLREDUCE timeout. Concurrent collectives and abort are a plausible explanation. The logs do not identify the exact internal lock. | Stop relying on a failed trainer's CUDA context or abort acknowledgment to retrieve state. Export from independent holders. Standard Phase 1 completed on Delta 23803655. |
| Whole-node loss left an incomplete job with one peer per rank | The lost holders contained the surviving owners' only copies. A survivor could hold the lost owners' state without covering every owner. An unpaired single-node job has no independent remote copy. | Use distinct physical remote peers. The three-node variant stores each rank on both other nodes and retains one completed generation. Preserve the old generation during replacement until all ranks have published the new one. |
| Python 3.8 holder stopped answering on GCP | An idle `socket.timeout` fell through to the general `OSError` branch and ended the accept loop while the process stayed alive. | Catch `socket.timeout` explicitly in both accept loops. Regression exercised the legacy distinction. |
| GCP Slurm setup and smoke failures | The old image used `/etc/slurm-llnl`, the NFS export directory had to be made, CPU topology was mismatched, combined step reservations blocked launch, and retries reused dead sockets. FastSocket also logged network retries. | Configure the installed Slurm version, create the export, match actual CPU topology, reserve holder and trainer memory together, and key sockets by run. GCP proved shared CUDA writes on two hosts. Native verification moved to Delta. |
| Delta first shared capture raised missing `peer_rank` | The holder needed the owner before native Gemini initialized its communication group. | Compute the expected peer before acquisition, check physical placement, then verify native assignment matches. The eight-rank FP32 smoke restored exact next AdamW updates after SIGKILL. |
| Delta smoke holder ping failed with missing `ckptnode` | The source archive lacked the package imported by the holder resource probe. | Include it in the source bundle. The later Phase 1 run recorded CPU-only holders and enforced memory limits. |
| Coordinator exited while sourcing `/etc/profile` | First, strict unset-variable handling rejected `HISTCONTROL`. Then a false conditional in the site timeout script exited under `set -e`. | Use the available module initialization without re-sourcing the site profile. The rerun reached staging and trainer launch. |
| Holder ping exceeded 10 seconds | The deadline included Slurm launch and container startup for a short Python request. | Allow a longer request deadline and use the host interpreter for the exact standard-library socket client. Keep the trainer and holder containerized. |
| Initial Phase 1 launcher ignored F4 | The loop hardcoded a 600-second window and three failures even when the trace requested 900 seconds and four. | Use the requested window and trace event count. Four-event regression passed. |
| Eight-GiB trainer reservation was too small for restore | Export load, concatenation, and unpack can overlap at three payloads per rank. Four slots are needed per two-peer holder during safe replacement. | Raise small-model trainer reservation to 32 GiB and budget the holder separately. Streaming export later avoided restore concatenation. Full-model admission remains separate. |
| Recovery after interruption during global publication could strand old slots | Some holders had locally published newer state while others had only the previous common generation. | Select the restored common generation on restart, drop stale pending/newer entries, and test that the next batch can commit. |
| 24044517 v2 F3 PyTorch writer reported `unexpected pos`; v3 reported `Errno 122` | The peer buffers survived. Export hit the NVMe Lustre pool quota. Global quota and a tiny write succeeded while the specific SSD pool was near its 550 GiB hard limit. | Use bounded streaming writes with checksums and HDD Lustre handoffs. HDD export produced all 12 rank files. Verify the exact pool before launching. |
| 24044517 v4 refused restart after successful export | The 10-second stop deadline expired before Slurm confirmed all old trainer steps had exited. | Allow 60 seconds and retain the no-duplicate-launch check. The focused F3 retry restored all 12 ranks and recorded updates 4–6. |
| Focused F3 coordinator timed out | Its five-minute step limit fired near the allocation's one-hour endpoint. The final rank logs recorded recovery, but the coordinator never wrote a passing result. | Rerun a combined trace with adequate wall time. Job 24079237 completed in 13m48s. F1 restored step 4, F2 and F3 restored step 8, and F4 restarted from initial weights after all holders were removed. The 12-rank audit passed. |

Standard job 23803655 and two-peer job 24079237 are separate experiments. The latter used Qwen 0.6B with TP2/PP2/DP3, FP32 state and BF16 autocast. Both validate small workloads and simulated node-local loss. Use the exact main32 memory budgets and separate experiments for full-size qualification.

## CheckFreq

| Symptom | Cause and failure boundary | Change and verification |
|---|---|---|
| Exact-layout AUTO run exited before the first save | AUTO tries to find an interval through real training and captures. GPU snapshot allocation could exhaust live headroom before an eligible checkpoint existed. | Check live GPU headroom and safely fall back to CPU capture on supported OOM paths. Admit the CPU path against node and cgroup remaining memory. |
| CPU counters changed after capture | CPU optimizer tensors aliased live state although the worker serialized asynchronously. | Own the captured CPU tensors, including AdamW counters. |
| Restore created large temporary device/host allocations | Loading and applying full rank state could overlap with live allocations and other ranks. | Stage restore on CPU, use per-node reservations and serialize the intended I/O. Honor ancestor cgroup limits and reclaim reservations owned by dead workers. |
| Initial readiness errors bypassed retry, or repeated/regressing progress looked valid | The exact AUTO readiness phase could fail before the normal supervision loop. Earlier verifier logic accepted weaker iteration evidence. | Retry within readiness and preserve committed generations. Require increasing updates at or beyond restored step. Local regressions covered real worker SIGKILL, stale reservations, and headroom contention. |
| Spawned CUDA tensors appeared corrupt in local testing | The local WSL host also corrupted CUDA tensors shared with spawned children outside CheckFreq. | Use native Linux to qualify the spawned-worker path. A local thread-only CUDA test verified step 161, bitwise state and next AdamW update. |
| Checkpoints could consume the storage budget | Several completed and in-flight exact FP32 generations exceed quota. Local SSD and Lustre also have different survival semantics. | Bound retention to verified complete generations and budget in-flight writes. Select local SSD only for the intended baseline contract. Use the shared Lustre variant for the requested shared-storage qualification. |

Delta 23805395 passed small BF16 Qwen AUTO and shared-Lustre recovery. The historical exact-layout preparation and local checks leave full FP32 AUTO qualification open. A manual initial-checkpoint run tests save and recovery but does not exercise automatic interval selection.

## DataStates, PCcheck, ByteCheckpoint and file baselines

| Incident / symptom | Cause and failure boundary | Change and verification |
|---|---|---|
| DataStates restore yielded NaNs or wrong loss | Saved rank-1 optimizer state contained negative Adam second moments. Native allocator wrapping could overlap a live region. Other allocator synchronization and region-ID defects were also found. | Correct wrapped tail movement, lock membership checks, and use a shared atomic ID. Reject invalid state before applying it. A compiled wrap regression and timed GCP validation passed. |
| DataStates on Delta reported `io_uring` EPERM | The target runtime did not permit the native ring backend. | Select the existing pwrite backend in the generated package. |
| DataStates pwrite restore reported EBADF | The first tensor read closed a descriptor owned by the cache. Later tensors reused the closed descriptor. | Fix descriptor ownership and reject unexpected EOF. Compiled regression reproduced EBADF; repaired Delta run 23804079 passed 48 rank/cohort checks. |
| DataStates quota aborts and coordinator crash on 23804079 | Dead cohorts accumulated cores and incomplete files. The restart loop also mutated the job dictionary while iterating. | Remove only owned incomplete files and cores, preserve completed checkpoints and logs, use HDD, and fix iteration. Resume the remaining schedule from committed files. This was a repaired run. |
| DataStates F4 rejected, restore timed out, or manifest advertised incomplete files | The override lacked F4 capability, restore had a fixed 150-second deadline, and publication did not check actual file size. | Mark job-scoped F4 support, configure the deadline, require nonempty files and record size. Reject truncated files, symlinks and foreign-rank paths. Local tests cover these changes. |
| PCcheck connection race and CPU affinity failure | Workers could connect before the coordinator listened or select a core outside the Slurm step CPU set. | Build a bounded connection-retry overlay and select from allowed cores. Passing Delta 23804079 used the target build. |
| PCcheck parent appeared to segfault, found in GCP | Native child failed allocating a 1.47 GiB FP32 conversion where only 690 MiB remained. | Copy directly into the existing flatten buffer and use one staging slot where supported. Qwen CUDA IPC mapping error was a separate case and was unresolved at that stage. |
| PCcheck native checkpoint tail was zero | A 32-bit native length truncated a checkpoint with more than 2**32 elements. | Widen the descriptor to `size_t` in the generated overlay. Compiled regression and full timed GCP Llama TP2/PP2 passed. Delta small validation also used the overlay. |
| PCcheck could allocate too much or trust corrupted data | Cold shared-storage adoption needs both old and new tensors. Committed native headers do not validate optimizer values. | Admit live GPU headroom before rewiring and reject nonfinite parameters/moments, negative second moments, and invalid step counters. CPU regression passed. Exact FP32 shared-storage peak remains unverified. |
| ByteCheckpoint 23454189 failed restoring extra state | Host Torch's `weights_only` default rejected the serialized protocol-4 metadata. | Use the validated ByteCheckpoint runtime and trusted native restore compatibility path. A corrected zero-runtime submission does not verify the fix. |
| ByteCheckpoint 23616545 failed after preflight | Timed Llama model/DDP I/O futures reported `Errno 122`. The final result write also hit quota. | Verify pool quota and bound complete generation retention with space for in-flight replacement. Retain coherent common versions across incidents. The older preflight passed; the timed Delta run failed. |
| ByteCheckpoint 23526413, 23671845, 23674654 were cancelled | Accounting shows zero runtime. Some were replaced held submissions. | Record them as unexecuted. The reported separate passing run requires its own job and evidence before inclusion. |
| Fixed interval and Young-Daly restore or timing issues | A run must distinguish startup time from useful training, and resumed progress from a restart at initial weights. Earlier harnesses had short timeouts or incomplete event records. | Share the GPU training path, make restore timeout configurable, require finite increasing resumed progress, and preserve scheduling evidence. See the accuracy audit for local checks and remaining GPU evidence gaps. |

## Earlier full-model incidents

| Incident | Cause | Change and verification |
|---|---|---|
| CheckFreq 23347550 Llama background CUDA copy failed | Native multiprocessing inherited an incompatible process context. A failed worker measurement could also win the tuning comparison. | Use an explicit spawn context for workers and IPC and reject failed measurements. A Delta A40 probe passed with global fork and an explicit SpawnProcess. The retry restored Llama step 113 on all four ranks. |
| CheckFreq 23347550 Qwen fell back twice | Qwen never completed the 100-iteration AUTO tuning phase between failures and had no usable checkpoint. | Preserve the distinction between restarting and restoring. The retry showed 26 additional iterations on each Qwen rank after the final restart. Qwen checkpoint recovery remained unverified for that layout. |
| Fixed interval 23349885 failed before training | The setup helper named select.py shadowed Python's standard-library select module. | Rename it to profile_selector.py and execute it against real scratch metadata before submission. |
| Fixed interval 23351135 failed after bring-up | The staged checkout lacked experiments/traces/three_node_f123.yaml. | Include the exact trace in the source and compile both workloads and validate the policy before allocating. Reuse the recorded A40 measurements for the run-only retry and preserve their provenance. |
| Fixed interval 23352186 exited zero with no successful restore | Qwen had no complete generation. Llama had step 120 on Lustre, but its RAM disk still held the renamed wipe tree and lacked room for restore. | Unlink lost RAM payloads before relaunch while preserving F2 disk state and other jobs' files. Ten local tests passed. This correction was still awaiting a Delta rerun in the source report. |
| Young-Daly bring-up interrupted | The multi-writer Lustre benchmark took roughly eight minutes and profile collection did not finish. | Preserve the benchmark and keep the failure-rate input explicit. A one-node measurement does not represent the multi-node checkpoint path. |
| Jobs 23224011 and 23224014 failed during recursive staging | The shared model directory included files the account could not read. | Exclude downloader metadata, validate the required weights and token data, and test the actual submission against the intended profile. |

## Evidence index

- [November 10 first-error register and raw evidence](../actuary/exports/delta-baseline-failure-audit-20261110/REPORT.md)
- [Original scheduler and launcher extracts](../actuary/exports/delta-phase1-readiness-20261108/audit.txt)
- [Gemini GCP versus Delta communication comparison](../actuary/exports/delta-gemini-23692507-log-review/GCP_DELTA_COMPARISON.md)
- [Standard Gemini Delta pass](../actuary/exports/gemini-holder-isolation-20261110/delta-23803655/REPORT.md)
- [Two-peer Gemini retries, combined pass, rank logs and audits](../actuary/.wt/main32-readiness/reviews/gemini-peer-only-20261117/two-peer/STATUS.md)
- [ByteCheckpoint job-by-job audit](../actuary/exports/bytecheckpoint-delta-audit-20261111/REPORT.md)
- [DataStates repaired Delta run](../actuary/exports/datastates-delta-23804079/REPORT.md)
- [PCcheck Delta pass](../actuary/exports/pccheck-delta-23804079/REPORT.md)
- [Cross-site fixes and native build overlays](../actuary/tools/validation/gcp_baseline_env/DELTA_RESUBMISSION_FIXES.md)
- [CheckFreq qualification, limits and release evidence](../actuary/.wt/main32-readiness/reviews/checkfreq_exact_20261113/READINESS.md)
- [Local accuracy audits for DataStates, PCcheck, Gemini, Fixed and Young-Daly](../actuary/.wt/main32-readiness/reviews/baseline-accuracy-20261113/)
- [October 30 full-model CheckFreq incident and retry](../actuary/exports/delta-dev-23347550-20261030/PHASE1_STATUS.md)
- [Fixed 300-second incidents and Young-Daly bring-up](../actuary/exports/delta-fixed300-20261030/STATUS.md)
- [Delta staging failure and fix](../actuary/.wt/main32-readiness/reviews/DELTA_STAGING_FIX.md)
