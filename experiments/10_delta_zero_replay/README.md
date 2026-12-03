# Experiment 5 · Four-group replay weight prefetch

This optional follow-up runs after [Experiment 4](../09_delta_checkmate_zero/README.md)
and requires user approval. It has a separate launcher and results.
The launcher reuses a read-only copy of Experiment 4's workload and
does not submit or cancel allocations.

## What changes

Both cases use the approved Experiment 4 ZeRO-2 Checkmate tensor
policy and the same workload settings. The engine is ZeRO-3 to make
weights shardable. The control fetches weights on demand. The treatment
prefetches up to four decoder-layer BF16 weight groups, including the
current group and in-flight gathers. Each rank keeps its original
weight shards. The custom gather fetches model weights only. Gradients
and optimizer state stay sharded.

One group is the set of parameters of one decoder layer. Layers with
operator outputs marked for replay enter the queue in Qwen's backward
order, so queued groups can be nonadjacent. The cache joins a group's gather before replay,
holds it through the DeepSpeed leaf post-backward hook, and releases
it before requesting another group. The cache drains before the
optimizer update. Embeddings, loss-head weights, and ordinary
on-demand loads outside the replay cache have separate lifetimes.
The four-group cap is a slot count, so peak bytes also depend on
layer sizes, gather buffers, and other training allocations.

Both cases disable DeepSpeed's built-in parameter lookahead,
reuse retention, and small-parameter persistence so they measure
the explicit prefetch policy against on-demand ZeRO-3. Replay uses the approved selective operator policy. Each case uses the
same fresh weights and token stream, two warmup steps, three
measured steps, and a separate diagnostic GPU trace. Compare
tokens/sec, peak allocated and reserved memory, and NCCL activity.

The coordinator bridge is version-specific to DeepSpeed 0.17.6.
CPU tests cover nonadjacent order, in-flight slot accounting, and
the mocked gather and release hooks. Correctness and overlap with
real NCCL require a live GPU smoke test before interpreting results.

## Run short trials

Stage both experiment directories as siblings on Delta and use the
bundled Experiment 4 image with the same model and token paths. Use a
running four-node allocation approved for this experiment and an
unused results directory.

```bash
bash experiments/10_delta_zero_replay/run-delta.sh \
  "$JOB_ID" "$BUNDLED_SIF" "$MODEL_DIR" "$TOKENS_NPY" "$MICROBATCH" "$APPROVED_CHECKMATE_PLAN" "$RESULTS_DIR"
```

Pass the selected Experiment 4 sequence length and learning rate through
`SEQUENCE_LENGTH` and `LEARNING_RATE` if they differ from the defaults.
For smoke validation, use a plan profiled for the tiny model.
The launcher records each case's resolved policy in its results directory.

## Full comparison

After the short trials, review the memory and throughput results and
ask the user to confirm the measured configuration. With that explicit
approval, add `--approved-full` before `"$JOB_ID"` and supply a new
results directory. Both cases then use five logged warmup steps and
30 measured steps. The default launcher still runs two warmups and
three measured steps.
