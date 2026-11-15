# FP32 async kernel registers

Open [the interactive register timeline](register_timeline.html) to see kernel duration, **measured compute-warp occupancy**, **SM issue and DRAM interface activity**, a calculated register-limited occupancy ceiling, and concurrent GEMM count on aligned time axes. These measured curves rise and fall with activity; they come from the Ada GPU metric set sampled at 10 kHz in `../../build/tiny_fp32_async_measured_occupancy.nsys-rep`. Occupancy samples are in `measured_occupancy_samples.csv`. Hover a kernel bar for its name, register count, shared memory, local memory, and duration. Register values come from `CUPTI_ACTIVITY_KIND_KERNEL.registersPerThread` in the same Nsight Systems SQLite export. `kernel_launch_registers.csv` and `kernel_register_summary.csv` are from the earlier node-level capture of the same workload; their timestamps are not the timestamps used in the interactive chart.

The chart now also plots every GEMM duration on the same time axis, with red markers when another GEMM was already active at launch. For the `128x64_tn` GEMM, 33 overlapping-at-launch calls averaged 515 µs versus 395 µs for 75 solo-at-launch calls. For `64x64_nt`, 33 overlapping-at-launch calls averaged 448 µs versus 398 µs for 39 solo-at-launch calls. The `64x64_nn` comparison has only three overlapping-at-launch calls, so it is too sparse to interpret. These are associations; workload position, clocks, cache state, and other effects could contribute.

| Kernel | Launches | Registers per thread | Threads per block | Registers per block, unrounded | Shared memory per block | Local memory per thread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ampere_sgemm_128x64_tn` | 108 | 122 | 128 | 15,616 | 12,800 B | 0 B |
| `ampere_sgemm_64x64_nt` | 72 | 126 | 64 | 8,064 | 8,192 B | 0 B |
| `ampere_sgemm_64x64_nn` | 72 | 126 | 64 | 8,064 | 8,448 B | 0 B |
| `gelu_forward_kernel2` | 108 | 16 | 512 | 8,192 | 0 B | 0 B |
| `gelu_backward_inplace_kernel` | 72 | 22 | 128 | 2,816 | 0 B | 0 B |

The RTX 4070 Laptop GPU properties embedded in this trace report 65,536 registers and 48 warp slots per SM. Using the launch register and block sizes, all three GEMMs have a **33.3% solo occupancy ceiling from registers**: the 122-register kernel permits at most four 128-thread blocks, and each 126-register kernel permits at most eight 64-thread blocks. The GELU kernels' calculated ceilings are 100%. These ceilings assume unrounded register allocation; real allocation granularity can lower them. They describe each kernel in isolation and cannot be added during concurrent execution. The measured compute-warp occupancy is a GPU-wide sampled average, not occupancy attributed to any one kernel.

Of the 252 GEMM launches in the earlier trace, 105 overlapped at least one other GEMM in GPU time: 36 forward/recovery GEMMs, 36 `nn` GEMMs, and 33 `nt` GEMMs. This confirms concurrent high-register kernels, but does not isolate registers as the reason for any slowdown. The time-varying counters show warp occupancy, SM issue and DRAM activity during these periods. DRAM interface-active percentages are not direct evidence of memory-caused stalls. Nsight Compute could not attach to the CUDA driver here, so per-kernel achieved occupancy and stall reasons were not collected.
