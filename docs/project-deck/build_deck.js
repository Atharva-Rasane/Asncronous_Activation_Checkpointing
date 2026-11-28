// Builds async-checkpointing-zero.pptx from figures/ (make_figures.py). pptxgenjs 3.12, 16:9 wide (13.33 x 7.5 in).
//   NODE_PATH=<dir with node_modules containing pptxgenjs> node build_deck.js
// Fonts: Fira Sans (OFL, ~/.claude/slide-themes/fonts). Figures are drawn at their placed size, so their text is true points.
const path = require("path");
const pptxgen = require("pptxgenjs");

const FIG = (n) => path.join(__dirname, "figures", n);
const OUT = path.join(__dirname, "async-checkpointing-zero.pptx");

const HEAD = "Fira Sans SemiBold", BODY = "Fira Sans", LIGHT = "Fira Sans Light";
const C = {
  ink: "16181D", sub: "555B69", mut: "8A909C", faint: "F4F5F8", line: "E4E6EB",
  slate: "3F4659", vio: "6A4CE2", vioL: "B7A8F3", org: "E8590C", dark: "111318", dark2: "1B1E27",
};
const THEME = {
  name: "Async checkpointing", headFontFace: HEAD, bodyFontFace: BODY,
  colors: { dk1: C.ink, lt1: "FFFFFF", dk2: C.slate, lt2: C.faint, accent1: C.vio, accent2: C.org, accent3: C.slate,
            accent4: "00A88A", accent5: C.mut, accent6: C.vioL, hlink: C.vio, folHlink: C.sub },
};
const FOOT = "Async activation checkpointing × ZeRO  ·  Nov 2026";
const PARTS = ["Background", "One GPU", "ZeRO", "Together"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "Hiding recomputation behind backward";
pres.author = "Atharva Rasane, Nirajan Paudel";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.13, h: 0.8, fontFace: HEAD,
                                fontSize: 26, color: C.ink, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 7.0, w: 8, h: 0.25, fontFace: BODY, fontSize: 10, color: C.mut, margin: 0 } } },
  ],
  slideNumber: { x: 12.23, y: 7.0, w: 0.5, h: 0.25, fontFace: BODY, fontSize: 10, color: C.mut, align: "right", margin: 0 },
});
pres.defineSlideMaster({ title: "DARK", background: { color: C.dark }, objects: [] });

// ---------------------------------------------------------------------------------------------- helpers
function text(slide, str, o) {
  slide.addText(str, Object.assign({ fontFace: BODY, fontSize: 15, color: C.ink, margin: 0, valign: "top",
                                     isTextBox: true, paraSpaceAfter: 0 }, o));
}

function content(title, part, kicker) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: PARTS[part] });
  s.addText(title, { placeholder: "title" });
  text(s, kicker.toUpperCase(), { x: 0.6, y: 0.3, w: 6, h: 0.25, fontSize: 10.5, color: C.vio, fontFace: HEAD, charSpacing: 1.5 });
  const runs = [];
  PARTS.forEach((p, i) => {
    runs.push({ text: p, options: { color: i === part ? C.ink : "B4BAC6", fontFace: i === part ? HEAD : BODY } });
    if (i < PARTS.length - 1) runs.push({ text: "   ·   ", options: { color: "D0D4DB" } });
  });
  text(s, runs, { x: 6.73, y: 0.3, w: 6.0, h: 0.25, fontSize: 10.5, align: "right" });
  return s;
}

function img(slide, name, x, y, w, h, alt) {
  slide.addImage({ path: FIG(name), x, y, w, h, altText: alt });
}

// big number + label underneath
function stat(slide, x, y, w, big, color, label, bigSize = 30) {
  text(slide, big, { x, y, w, h: 0.55, fontSize: bigSize, fontFace: HEAD, color, valign: "bottom" });
  text(slide, label, { x, y: y + 0.62, w, h: 0.8, fontSize: 13, color: C.sub });
}

function card(slide, x, y, w, h, fill = C.faint) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill, width: 0 },
                                                  rectRadius: 0.1 });
}

function caption(slide, str, y, h = 0.6) {
  text(slide, str, { x: 0.6, y, w: 12.13, h, fontSize: 12.5, color: C.sub });
}

// ---------------------------------------------------------------------------------------------- 1 title
{
  pres.addSection({ title: "Title" });
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Title" });
  text(s, "Hiding recomputation\nbehind backward", { x: 0.8, y: 1.65, w: 11.5, h: 1.85, fontSize: 48, fontFace: HEAD,
       color: "FFFFFF", lineSpacingMultiple: 0.95 });
  text(s, "Asynchronous activation checkpointing on one GPU, and combined with ZeRO-3 data parallelism on four",
       { x: 0.8, y: 3.65, w: 9.6, h: 0.9, fontSize: 19, fontFace: LIGHT, color: "C9CDD6" });
  text(s, "Atharva Rasane   ·   Nirajan Paudel", { x: 0.8, y: 4.7, w: 8, h: 0.3, fontSize: 14, color: "9AA0AB" });
  // motif: the async schedule in miniature
  text(s, "compute stream", { x: 0.8, y: 5.72, w: 1.7, h: 0.3, fontSize: 10.5, color: "6F7684" });
  text(s, "recovery stream", { x: 0.8, y: 6.32, w: 1.7, h: 0.3, fontSize: 10.5, color: "6F7684" });
  const comp = [[2.6, 1.55], [4.2, 1.2], [5.45, 1.45], [6.95, 1.2], [8.2, 1.2], [9.45, 1.2], [10.7, 1.2]];
  comp.forEach(([x, w]) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.66, w: w - 0.06, h: 0.36,
    fill: { color: "343A4A" }, line: { color: "343A4A", width: 0 }, rectRadius: 0.06 }));
  [[2.6, 0.62], [3.26, 0.62], [5.45, 0.62], [8.2, 0.62]].forEach(([x, w]) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
    { x, y: 6.26, w: w - 0.06, h: 0.36, fill: { color: "7B61F0" }, line: { color: "7B61F0", width: 0 }, rectRadius: 0.06 }));
  s.addNotes("Activation checkpointing saves memory by dropping activations and recomputing them in backward. " +
    "This project asks whether that recomputation can run concurrently, on a second CUDA stream, and what happens " +
    "when it is combined with ZeRO data parallelism. The strip at the bottom is the schedule in miniature: " +
    "backward on one stream, recompute on another.");
}

// ---------------------------------------------------------------------------------------------- 2 overview
{
  pres.addSection({ title: PARTS[0] });
  const s = content("Overlap pays only when the GPU has spare capacity", 0, "The project on one slide");
  text(s, [
    { text: "Question  ", options: { fontFace: HEAD, color: C.ink } },
    { text: "Activation checkpointing recomputes dropped activations during backward. If that recomputation runs " +
            "concurrently on a second CUDA stream, how much of its cost disappears, alone and inside ZeRO data-parallel training?",
      options: { color: C.sub } },
  ], { x: 0.6, y: 1.55, w: 12.13, h: 0.75, fontSize: 15 });
  const cards = [
    { k: "ONE GPU", big: "up to 42 %", col: C.vio, lab: "of the recompute cost hidden by async",
      body: "Saves up to 3.9% of step time on A100 and A40. The bigger each kernel, the less it hides: big GEMMs leave no idle SMs." },
    { k: "ZERO, 4 GPUS", big: "16 → 4 B", col: C.slate, lab: "per parameter, from stage 0 to stage 3",
      body: "Measured memory matches the ZeRO formula exactly. The 2.4B-parameter model fits a 40 GB A100 only from stage 1 on." },
    { k: "TOGETHER", big: "+2.2 %", col: C.org, lab: "slower: async recompute with ZeRO-3 prefetch",
      body: "Each helps alone. Together, recompute kernels slow the synchronous reduce-scatters 2× (454 → 921 µs), on backward's critical path." },
  ];
  cards.forEach((c, i) => {
    const x = 0.6 + i * 4.12, y = 2.6, w = 3.89, h = 4.1;
    card(s, x, y, w, h);
    text(s, c.k, { x: x + 0.35, y: y + 0.35, w: w - 0.7, h: 0.25, fontSize: 10.5, fontFace: HEAD, color: C.mut, charSpacing: 1.5 });
    text(s, c.big, { x: x + 0.35, y: y + 0.75, w: w - 0.7, h: 0.8, fontSize: 40, fontFace: HEAD, color: c.col, valign: "bottom" });
    text(s, c.lab, { x: x + 0.35, y: y + 1.65, w: w - 0.7, h: 0.6, fontSize: 14, fontFace: HEAD, color: C.ink });
    text(s, c.body, { x: x + 0.35, y: y + 2.4, w: w - 0.7, h: 1.5, fontSize: 14, color: C.sub, lineSpacingMultiple: 1.1 });
  });
  s.addNotes("Three findings. One GPU: async recompute is a small but reliable win that shrinks with kernel size. " +
    "ZeRO: memory follows the bytes-per-parameter formula exactly. Together: with ZeRO-3 weight prefetch, async " +
    "recompute turns into a loss, and the Nsight trace shows why: recompute slows the reduce-scatters that backward waits for.");
}

// ---------------------------------------------------------------------------------------------- 3 checkpointing
{
  const s = content("Checkpointing trades memory for a second forward pass in backward", 0, "Background · activation checkpointing");
  img(s, "f01_ckpt_concept.png", 0.6, 1.7, 7.9, 4.75, "Forward keeps inputs of all blocks and internals of odd blocks; backward recomputes even blocks before their gradient");
  text(s, "Every other block drops its internal activations in forward and keeps only its input. Backward recomputes them " +
          "just before they are needed, so the recompute sits on the critical path.",
       { x: 9.0, y: 1.8, w: 3.73, h: 1.6, fontSize: 14.5, color: C.sub, lineSpacingMultiple: 1.1 });
  stat(s, 9.0, 3.45, 3.73, "−2.8 GiB", C.slate, "activations per GPU (6976 → 4160 MiB), 805M model, ZeRO-3");
  stat(s, 9.0, 4.85, 3.73, "+19 ms", C.vio, "of recompute per step (+9.4%) for that memory");
  text(s, "Block = GPT-2 MLP:\nu = x·W₁ (C → 4C),  h = gelu(u),  y = x + h·W₂", { x: 9.0, y: 6.05, w: 3.73, h: 0.5,
       fontSize: 12, color: C.mut });
  s.addNotes("Checkpointing every other block: the dropped blocks keep only their input; their two big intermediate " +
    "tensors (T x 4C each) are recomputed in backward. On the 805M model this saves 2.8 GiB per GPU and costs ~19 ms per step.");
}

// ---------------------------------------------------------------------------------------------- 4 the idea
{
  const s = content("Async recompute moves the replay onto a second CUDA stream", 0, "The idea");
  img(s, "f02_sync_async.png", 0.6, 1.55, 12.1, 3.75, "Sync: recompute inline on the compute stream. Async: recompute ahead on a recovery stream");
  const cols = [
    ["Streams and events", "The recovery stream records ready[slot]; backward waits on it. Backward records slot-free; recovery waits before overwriting."],
    ["Bounded memory", "Two slots: at most two replayed blocks are alive at once. Four slots buy a little more lookahead for +256 MiB."],
    ["Same math", "Identical kernels in the same order, so gradients are bitwise identical to sync and to no checkpointing."],
  ];
  cols.forEach(([h, b], i) => {
    const x = 0.6 + i * 4.12;
    text(s, h, { x, y: 5.5, w: 3.85, h: 0.3, fontSize: 14.5, fontFace: HEAD, color: C.ink });
    text(s, b, { x, y: 5.85, w: 3.85, h: 1.0, fontSize: 13, color: C.sub, lineSpacingMultiple: 1.05 });
  });
  s.addNotes("Async keeps the same work but moves it: a recovery stream recomputes the next checkpointed blocks while " +
    "backward runs. CUDA events (cudaEventRecord / cudaStreamWaitEvent, wait_event in PyTorch) order the two streams " +
    "without blocking the host. The catch, drawn as hatching: kernels that run at the same time share the SMs, so " +
    "each runs slower and only part of the recompute is actually hidden.");
}

// ---------------------------------------------------------------------------------------------- 5 method
{
  const s = content("Every mode runs identical kernels, so differences are pure scheduling", 0, "Method");
  const L = [
    ["Model", "24 GPT-2 MLP blocks (one run: 48); width C 768–2048; 2k–16k tokens; bf16"],
    ["Hardware", "A100 40 GB (108 SMs) and A40 48 GB (84 SMs)"],
    ["Timing", "base / sync / async interleaved, 3 warm-up + 20 rounds, paired differences, bootstrap 95% CI"],
    ["Correctness", "sync and async gradients bitwise equal to no checkpointing"],
  ];
  const R = [
    ["Models", "100M (12 × 1024) · 805M (24 × 2048) · 2.4B (32 × 3072)"],
    ["Training", "ZeRO stages 0–3 over NCCL; bf16 compute, fp32 master weights and Adam"],
    ["ZeRO-3 knobs", "weight prefetch 0 / 1 / 2 blocks ahead × recompute none / sync / async"],
    ["Timing", "3–4 independent jobs per size, shuffled order, Student-t 95% CI of per-job paired differences"],
    ["Correctness", "weights match single-process training within 3.5e-7 on every rank"],
    ["Profiling", "Nsight Systems, one NVTX range per block"],
  ];
  [[L, "ONE GPU", "Single-GPU benchmark", 0.6], [R, "4 × A100, ONE NODE", "ZeRO trainer", 6.79]].forEach(([rows, k, h, x]) => {
    card(s, x, 1.6, 5.94, 4.65);
    text(s, k, { x: x + 0.35, y: 1.85, w: 5.2, h: 0.25, fontSize: 10.5, fontFace: HEAD, color: C.vio, charSpacing: 1.5 });
    text(s, h, { x: x + 0.35, y: 2.12, w: 5.2, h: 0.4, fontSize: 18, fontFace: HEAD, color: C.ink });
    rows.forEach(([a, b], i) => {
      const y = 2.72 + i * (rows.length > 4 ? 0.58 : 0.82);
      text(s, a, { x: x + 0.35, y, w: 1.3, h: 0.5, fontSize: 12.5, fontFace: HEAD, color: C.sub });
      text(s, b, { x: x + 1.65, y, w: 4.1, h: 0.55, fontSize: 12.5, color: C.ink });
    });
  });
  text(s, [
    { text: "base", options: { fontFace: HEAD } }, { text: " no checkpointing   ·   " },
    { text: "sync", options: { fontFace: HEAD } }, { text: " recompute inline   ·   " },
    { text: "async", options: { fontFace: HEAD, color: C.vio } }, { text: " recompute on a recovery stream   ·   " },
    { text: "exposed communication", options: { fontFace: HEAD, color: C.org } },
    { text: " time the compute stream waits on collectives" },
  ], { x: 0.6, y: 6.45, w: 12.13, h: 0.3, fontSize: 11.5, color: C.sub });
  s.addNotes("All runs on NCSA Delta. The single-GPU benchmark interleaves the three modes round by round so drift " +
    "hits all of them equally, and reports paired differences. The ZeRO trainer is built from scratch on NCCL, checked " +
    "against single-process training, and repeated across independent jobs on different nodes.");
}

// ---------------------------------------------------------------------------------------------- 6 sweep
{
  pres.addSection({ title: PARTS[1] });
  const s = content("Async saves up to 3.9% of a step, and less as kernels grow", 1, "Result 1 · one GPU");
  img(s, "f03_sweep.png", 0.6, 1.55, 12.1, 4.45, "Saving and hidden share fall with GEMM size on A100 and A40");
  caption(s, "Each point is one (width C, tokens T) configuration with 24 blocks; x = FLOPs of one MLP GEMM (8·T·C²). " +
    "Hidden = (sync − async) / (sync − base). The A40, with fewer SMs, gains slightly less (one size is 0.3% slower); the 48-block run sits on the " +
    "24-block trend, so what matters is the size of each kernel, not how many there are.", 6.1, 0.75);
  s.addNotes("Headline single-GPU result. At small kernels async hides up to 42% of the recompute and saves ~4% of the " +
    "step. At the largest (C=2048, T=16k) it hides only 2–3%. Confidence intervals exclude zero almost everywhere; " +
    "one A40 configuration is measurably slower.");
}

// ---------------------------------------------------------------------------------------------- 7 why
{
  const s = content("Big GEMMs leave no idle SMs for the recovery stream to use", 1, "Why it shrinks");
  img(s, "f04_why.png", 0.6, 1.55, 12.1, 4.3, "Schematic of SM occupancy for small and large kernels, and measured effect of slots and priority");
  caption(s, "Two streams only help when one leaves SMs idle (wave tails, launch gaps, memory-bound element-wise kernels). " +
    "More lookahead buys a little; giving recompute priority delays backward, which is on the critical path, and hurts.", 5.95, 0.5);
  text(s, [
    { text: "Same trend in an independent native-CUDA implementation (llm.c kernels):  ", options: { color: C.sub } },
    { text: "5.4% at GPT-2 124M, T=128  →  1.5% at 774M, T=1024", options: { fontFace: HEAD, color: C.ink } },
  ], { x: 0.6, y: 6.5, w: 12.13, h: 0.3, fontSize: 12.5 });
  s.addNotes("The GPU's block scheduler can run kernels from two streams side by side only if SMs are free. Small kernels " +
    "leave holes; big GEMMs launch many waves that fill all 108 SMs, so recompute kernels just take turns. Stream priority " +
    "(torch.cuda.Stream(priority=-1)) on the recovery stream makes it worse because backward is the critical path.");
}

// ---------------------------------------------------------------------------------------------- 8 zero stages
{
  pres.addSection({ title: PARTS[2] });
  const s = content("ZeRO shards training state across GPUs, one more piece per stage", 2, "Background · ZeRO");
  img(s, "f05_zero_stages.png", 0.6, 1.55, 12.1, 4.2, "Bytes per parameter on each of 4 GPUs for ZeRO stages 0 to 3");
  caption(s, "Per parameter: bf16 weights (2 B) + bf16 gradients (2 B) + fp32 Adam state: master weights, m, v (12 B). " +
    "With 4 GPUs a sharded piece costs ¼ per GPU. Orange: collectives every step. Stage 3 must all-gather each block's " +
    "weights before using it, in forward and again in backward.", 5.95, 0.75);
  s.addNotes("ZeRO removes the redundancy of data parallelism. Stage 1 shards the optimizer state, stage 2 also the " +
    "gradients, stage 3 also the weights. The price of stage 3 is communication: weights are gathered just in time, twice per step.");
}

// ---------------------------------------------------------------------------------------------- 9 memory
{
  const s = content("Memory follows the ZeRO formula; 2.4B fits only from stage 1 on", 2, "Result 2 · memory");
  img(s, "f06_zero_memory.png", 0.5, 1.6, 8.1, 4.75, "Peak memory per GPU by stage for 805M and 2.4B parameter models");
  stat(s, 9.0, 1.75, 3.73, "state + 6.8 GiB", C.slate, "Peak = bytes/param × params, plus the activations, plus under 0.5 GiB. Same at every stage and both sizes.", 26);
  stat(s, 9.0, 3.35, 3.73, "36 GiB", C.org, "of state alone for stage 0 at 2.4B: out of memory on a 40 GB A100.", 26);
  text(s, "Communication per step matched theory too: all-reduce 1× the model (stage 0); reduce-scatter 1× + all-gather 1× " +
          "(stages 1–2); all-gather 2× + reduce-scatter 1× (stage 3).",
       { x: 9.0, y: 4.8, w: 3.73, h: 1.5, fontSize: 13, color: C.sub, lineSpacingMultiple: 1.05 });
  s.addNotes("The dark part of each bar is computed, not measured: bytes per parameter times parameter count. Adding the " +
    "measured activations reproduces the measured peak to within half a GiB, so the implementation does exactly what ZeRO promises.");
}

// ---------------------------------------------------------------------------------------------- 10 time
{
  const s = content("Sharding Adam pays off; prefetch hides ZeRO-3's extra gathers", 2, "Result 3 · step time, 805M");
  img(s, "f07_zero_time.png", 0.5, 1.6, 8.1, 4.75, "Step time breakdown per ZeRO stage and with prefetch");
  stat(s, 9.0, 1.75, 3.73, "61 → 25 ms", C.slate, "optimizer step: from stage 1 each GPU runs Adam on ¼ of the parameters", 26);
  stat(s, 9.0, 3.25, 3.73, "26 → 9 ms", C.org, "exposed communication of ZeRO-3 once the next block's weights are gathered early", 26);
  text(s, "Prefetching one block ahead makes ZeRO-3 3.6% ± 0.3% faster (6.9% at 2.4B). Two blocks ahead adds nothing more.",
       { x: 9.0, y: 4.75, w: 3.73, h: 1.2, fontSize: 13, color: C.sub, lineSpacingMultiple: 1.05 });
  s.addNotes("Stages 1 and 2 are faster than plain data parallelism because Adam, a memory-bound fp32 update, runs on a " +
    "quarter of the weights. Stage 3 pays for its all-gathers; prefetch issues them early on a separate stream and hides most of them.");
}

// ---------------------------------------------------------------------------------------------- 11 three streams
{
  pres.addSection({ title: PARTS[3] });
  const s = content("In ZeRO-3 backward, three streams share one GPU", 3, "Putting them together");
  img(s, "f08_zero3_streams.png", 0.6, 1.55, 12.1, 3.7, "Schematic of compute, gather and recovery streams in ZeRO-3 backward");
  const cols = [
    ["compute stream", C.slate, "Each block's gradient, then its reduce-scatter. The reduce-scatter is synchronous: the next gradient waits for it in full."],
    ["NCCL gather stream", C.org, "All-gathers of upcoming blocks' weights. With prefetch they start early and hide behind compute."],
    ["recovery stream", C.vio, "Async recompute needs its block's weights. With prefetch they are already there, so it starts at once."],
  ];
  cols.forEach(([h, col, b], i) => {
    const x = 0.6 + i * 4.12;
    text(s, h, { x, y: 5.45, w: 3.85, h: 0.3, fontSize: 14.5, fontFace: HEAD, color: col });
    text(s, b, { x, y: 5.8, w: 3.85, h: 1.0, fontSize: 13, color: C.sub, lineSpacingMultiple: 1.05 });
  });
  s.addNotes("Combining both ideas puts three kinds of work on the GPU during backward: gradients plus reduce-scatters " +
    "on the compute stream, prefetched all-gathers on a NCCL stream, and recompute on the recovery stream. Prefetch makes " +
    "recompute start earlier, which lines it up with the reduce-scatters.");
}

// ---------------------------------------------------------------------------------------------- 12 crossover
{
  const s = content("Each helps alone; together, async recompute becomes a loss", 3, "Result 4 · the crossover");
  img(s, "f09_crossover.png", 0.6, 1.55, 12.1, 4.3, "Async minus sync step time by prefetch depth for three model sizes");
  caption(s, "Paired per job: async vs sync step time, mean ± 95% CI over 3–4 independent jobs. Below zero = async faster. " +
    "The crossover holds at 805M and 2.4B, and the loss grows with prefetch depth. At 100M, steps are ~22 ms and partly " +
    "launch-bound: async never loses, and prefetch 2 is within noise.", 5.95, 0.75);
  s.addNotes("This is the central result. Without prefetch, async recompute still helps on ZeRO-3 (about 2%). With one " +
    "block of prefetch it already costs time at 805M and 2.4B, and with two blocks it is 2.2% slower. Intervals are tight " +
    "because each job runs every variant, so job-to-job drift cancels in the paired difference.");
}

// ---------------------------------------------------------------------------------------------- 13 exposed comm
{
  const s = content("Async recompute gives back the overlap that prefetch had won", 3, "Where the time goes");
  img(s, "f10_exposed.png", 0.5, 1.6, 8.1, 4.6, "Exposed communication for sync and async recompute by prefetch depth");
  stat(s, 9.0, 1.75, 3.73, "9.4 → 26.4 ms", C.vio, "exposed communication at 805M with prefetch 2, sync → async", 26);
  text(s, "That is back at the no-prefetch level (25.7 ms). Without prefetch, async still lowers it (25.7 → 21.1 ms), " +
          "and 2.4B shows the same pattern.",
       { x: 9.0, y: 3.3, w: 3.73, h: 1.3, fontSize: 13.5, color: C.sub, lineSpacingMultiple: 1.05 });
  text(s, "Exposed communication counts every wait of the compute stream on a collective, the synchronous reduce-scatters included.",
       { x: 9.0, y: 4.75, w: 3.73, h: 1.2, fontSize: 13, color: C.mut, lineSpacingMultiple: 1.05 });
  s.addNotes("The step-time loss shows up as communication the compute stream has to wait for. With prefetch 2 and " +
    "async recompute, the exposed communication returns to what it was with no prefetch at all.");
}

// ---------------------------------------------------------------------------------------------- 14 trace
{
  const s = content("Nsight: reduce-scatters stretch while recompute runs beside them", 3, "Mechanism · the trace");
  img(s, "f11_trace.png", 0.6, 1.5, 12.1, 4.75, "Nsight Systems kernel timeline of GPU 0 for sync and async recompute");
  caption(s, "GPU 0, 805M model, ZeRO-3 + prefetch 2, the first 25 ms of backward in one timed step. With async, the " +
    "compute stream pauses while recompute kernels hold the SMs (they take turns more than they overlap), and the " +
    "reduce-scatters around them run longer.", 6.3, 0.6);
  s.addNotes("Real kernels from Nsight Systems, mapped to blocks with NVTX ranges. Top: sync, recompute (violet) is " +
    "inline. Bottom: async, recompute is on its own stream, but the gradient kernels stall while it runs, and the " +
    "reduce-scatters take 600–900 µs instead of ~400–500.");
}

// ---------------------------------------------------------------------------------------------- 15 mechanism
{
  const s = content("Recompute doubles the synchronous reduce-scatters, on the critical path", 3, "Mechanism · the numbers");
  img(s, "f12_rs.png", 0.6, 1.75, 7.4, 4.5, "Reduce-scatter kernel time per step for four variants");
  stat(s, 8.5, 1.75, 4.23, "+11.2 ms", C.org, "of reduce-scatter per step (10.9 → 22.1 ms): most of the +18 ms rise in exposed communication", 30);
  text(s, [
    { text: "Why. ", options: { fontFace: HEAD, color: C.ink } },
    { text: "NCCL collectives are ordinary CUDA kernels. A recompute GEMM fills the SMs and memory bandwidth, so the " +
            "reduce-scatter gets fewer SMs and moves data slower.", options: { color: C.sub } },
  ], { x: 8.5, y: 3.35, w: 4.23, h: 1.3, fontSize: 13.5, lineSpacingMultiple: 1.05 });
  text(s, [
    { text: "Why only with prefetch. ", options: { fontFace: HEAD, color: C.ink } },
    { text: "Without it, recompute first waits for its own on-demand gather, so it almost never meets a reduce-scatter (0 ms overlap).",
      options: { color: C.sub } },
  ], { x: 8.5, y: 4.75, w: 4.23, h: 1.3, fontSize: 13.5, lineSpacingMultiple: 1.05 });
  s.addNotes("Per timed step on GPU 0: in the async run with prefetch, half of the reduce-scatter time overlaps " +
    "recompute kernels, and the average reduce-scatter takes 921 µs instead of 454. Backward waits for every one of " +
    "them, so this lands directly on the step time. The slower all-gathers matter less because prefetch hides them.");
}

// ---------------------------------------------------------------------------------------------- 16 takeaways
{
  pres.addSection({ title: "Takeaways" });
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Takeaways" });
  text(s, "TAKEAWAYS", { x: 0.8, y: 0.55, w: 6, h: 0.3, fontSize: 12, color: C.vioL, fontFace: HEAD, charSpacing: 2 });
  text(s, "Concurrency is not free capacity", { x: 0.8, y: 0.9, w: 11.7, h: 0.8, fontSize: 36, fontFace: HEAD, color: "FFFFFF" });
  const tk = [
    ["Async recompute is a modest, reliable win on one GPU", "Up to 3.9% of step time and 42% of the recompute hidden, falling to 2–3% at the largest kernels."],
    ["ZeRO's memory model is exact", "State = bytes/param × params, 16 → 4 B from stage 0 to 3; activations are the rest."],
    ["ZeRO-3 prefetch already uses the spare capacity", "Communication fills the gaps; recompute slows the synchronous reduce-scatters 2×, and the win becomes a 2.2% loss."],
  ];
  tk.forEach(([h, b], i) => {
    const y = 2.1 + i * 1.45;
    text(s, String(i + 1), { x: 0.8, y, w: 0.6, h: 0.6, fontSize: 30, fontFace: HEAD, color: "7B61F0" });
    text(s, h, { x: 1.45, y: y + 0.02, w: 6.4, h: 0.4, fontSize: 17, fontFace: HEAD, color: "FFFFFF" });
    text(s, b, { x: 1.45, y: y + 0.47, w: 6.4, h: 0.7, fontSize: 14, color: "B4BAC6", lineSpacingMultiple: 1.05 });
  });
  card(s, 8.4, 2.05, 4.33, 4.15, C.dark2);
  text(s, "NEXT", { x: 8.75, y: 2.35, w: 3.6, h: 0.3, fontSize: 11, color: C.vioL, fontFace: HEAD, charSpacing: 2 });
  const nx = [
    ["Test the cause", "Give NCCL's streams high priority (TORCH_NCCL_HIGH_PRIORITY=1): reduce-scatters should return to ~450 µs."],
    ["Take it off the critical path", "Make the reduce-scatter asynchronous, as FSDP does, and wait for it only before the optimizer."],
    ["Schedule around it", "Place recompute where no collective is running."],
  ];
  nx.forEach(([h, b], i) => {
    const y = 2.8 + i * 1.1;
    text(s, h, { x: 8.75, y, w: 3.7, h: 0.3, fontSize: 14, fontFace: HEAD, color: "FFFFFF" });
    text(s, b, { x: 8.75, y: y + 0.32, w: 3.7, h: 0.75, fontSize: 12, color: "B4BAC6" });
  });
  text(s, "Scope: MLP-only blocks (no attention), one node with 4 GPUs; the Nsight trace is one job whose timings match the repeat jobs.",
       { x: 0.8, y: 6.55, w: 11.9, h: 0.3, fontSize: 11.5, color: "7D8597" });
  text(s, FOOT, { x: 0.8, y: 7.0, w: 8, h: 0.25, fontSize: 10, color: "5B6170" });
  s.addNotes("The common thread: overlapping work on a GPU only pays when something leaves the GPU idle. On one GPU " +
    "that is small kernels. In ZeRO-3 with prefetch, communication already fills those gaps, so adding concurrent " +
    "recompute slows the collectives that backward waits on. Next steps test that cause directly and remove the reduce-scatter from the critical path.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  const skill = process.env.PPTX_SKILL;
  if (skill) {
    const { applyTheme } = require(path.join(skill, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
