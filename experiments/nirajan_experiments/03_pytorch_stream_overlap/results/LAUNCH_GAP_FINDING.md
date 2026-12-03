# Why larger models overlap more in experiment 3

The eager PyTorch benchmark submits the *entire* forward call before it starts submitting the independent backward call. Two CUDA streams allow concurrency, but they cannot create it after the forward GPU work has ended.

The labeled Nsight traces show the timing mismatch. These are medians across the 49 forward/backward pairings at each size in the first concurrent repeat:

| Size | Forward GPU window | CPU forward enqueue range | Backward CPU submission minus forward GPU end | Pairs with no GPU window overlap | Of those, backward submission began after forward GPU end |
|---|---:|---:|---:|---:|---:|
| Small | 377 µs | 410 µs | +28 µs | 34/49 | 29/34 |
| Medium | 593 µs | 502 µs | +35 µs | 42/49 | 40/42 |
| Large | 1,221 µs | 472 µs | −106 µs | 21/49 | 15/21 |

The sign of the fourth column is decisive: positive means the CPU had not even started submitting backward when forward finished on the GPU. Large forward work persists long enough that backward often arrives while it is still running. This explains why *observed* overlap can rise with size despite higher per-kernel resource demand. It does not prove resource contention is absent in the remaining pairs.

For MLP forward paired with MLP backward specifically, the first profiled eager repeat had a 226 µs forward GPU window at Small, and backward CPU submission began 40 µs after that window ended. At Large, forward lasted 397 µs and backward CPU submission began 216 µs before forward ended.

## Relation to experiment 1

Experiment 1 reduced CPU launch gaps by submitting each backward layer as a small CUDA graph. Recovery was also scheduled on another stream while backward work remained. That same issue reappears here because the eager PyTorch benchmark queues one whole model's forward operations before beginning the other model's backward operations.

As a focused check, separate CUDA graphs for the Small MLP pair reduced median pair time from roughly 1.4–1.7 ms eager to roughly 0.23–0.25 ms when replayed forward first. Forward-first replay still had zero median GPU event-window overlap. Replaying the longer backward graph first reduced the median pair time to 0.171 ms and produced 0.053 ms median **event-window** overlap in 43/51 repeats. A short Nsight capture with graph-node tracing (`mlp_graph_order_small_nodes.nsys-rep`; Nsight trace, not in git) found actual forward/backward CUDA-kernel overlap of 0, 1.024, and 1.184 µs in its three backward-first repeats. The event window therefore overstates simultaneous kernel execution for this tiny pair.

The graph-order test uses independent forward and backward workloads. It is not a valid dependency schedule for a backward pass that requires the *same* forward pass to finish first.

Reproduce the launch-gap classification with `python experiments/nirajan_experiments/03_pytorch_stream_overlap/diagnose_launch_gaps.py`, and the graph-order check with `python experiments/nirajan_experiments/03_pytorch_stream_overlap/diagnose_graph_replay.py`.
