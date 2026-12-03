"""The real schedules, translated to simulator Programs.

* `even_blocks_program`: experiments/01_native_cuda_checkpointing/src/benchmark.cu Runner::step
  (even blocks checkpointed, full replay, 2 slots, recover(l-2) after backward(l)).
* `plan_program`: experiments/nirajan_experiments/02_checkmate_schedule/src/benchmark.cu ScheduledRunner::enqueue,
  executing a Checkmate *.plan file (task list F/H/D/B with slots and replay flags).

Both return (Program, forward_ready_event). Backward time = makespan - time(forward_ready),
which matches how the CUDA benchmarks time backward.
"""
from __future__ import annotations

from pathlib import Path

from gpusim import Program
from workload import (Config, Hardware, block_backward, block_forward, encoder_backward,
                      encoder_forward, head_backward, head_forward)


def even_blocks_program(hw: Hardware, c: Config, mode: str, recovery_priority: int = 0,
                        compute_priority: int = 0) -> Program:
    assert mode in ("base", "sync", "async")
    L = c.layers
    p = Program()
    main = p.stream("compute", compute_priority)
    rec = p.stream("recovery", recovery_priority) if mode == "async" else main
    slot = lambda l: (l // 2) % 2

    for s in (0, 1):
        p.record(main, f"consumed{s}")
    p.launch_all(main, encoder_forward(hw, c))
    for l in range(L):
        p.launch_all(main, block_forward(hw, c, f"F{l}"))
    p.launch_all(main, head_forward(hw, c))
    p.record(main, "forward_ready")

    def recover(l):
        s = slot(l)
        if mode == "async":
            p.wait(rec, f"consumed{s}")
        p.launch_all(rec, block_forward(hw, c, f"R{l}"))  # full replay, as in experiment 01
        p.record(rec, f"ready{s}")

    if mode == "async":
        p.wait(rec, "forward_ready")
        recover((L - 1) // 2 * 2)
    p.launch_all(main, head_backward(hw, c))
    for l in reversed(range(L)):
        even = mode != "base" and l % 2 == 0
        if even:
            if mode == "sync":
                recover(l)
            p.wait(main, f"ready{slot(l)}")
        p.launch_all(main, block_backward(hw, c, f"B{l}"))
        if even and mode == "async":
            p.record(main, f"consumed{slot(l)}")
            if l >= 2:
                recover(l - 2)
    p.launch_all(main, encoder_backward(hw, c))
    return p


def read_plan(path: Path) -> tuple[int, list[tuple[str, int, int, int]]]:
    tokens = path.read_text().split()
    count, rest = int(tokens[0]), tokens[1:]
    tasks = [(rest[i], int(rest[i + 1]), int(rest[i + 2]), int(rest[i + 3])) for i in range(0, len(rest), 4)]
    return count, tasks


def base_plan(layers: int) -> tuple[int, list[tuple[str, int, int, int]]]:
    tasks = [("F", l, l, 0) for l in range(layers)] + [("H", -1, -1, 0), ("D", -1, -1, 0)]
    tasks += [("B", l, l, 0) for l in reversed(range(layers))]
    return layers, tasks


def plan_program(hw: Hardware, c: Config, plan, mode: str, early_stop: bool = True,
                 recovery_priority: int = 0, compute_priority: int = 0) -> Program:
    count, tasks = plan
    p = Program()
    main = p.stream("compute", compute_priority)
    rec = p.stream("recovery", recovery_priority) if mode == "async" else main
    for s in range(count):
        p.record(main, f"consumed{s}")
    p.launch_all(main, encoder_forward(hw, c))
    for kind, layer, s, replay in tasks:
        if kind == "F":
            on_rec = bool(replay) and mode == "async"
            stream = rec if on_rec else main
            if on_rec:
                p.wait(stream, "forward_fork")
                p.wait(stream, f"consumed{s}")
            tag = f"R{layer}" if replay else f"F{layer}"
            p.launch_all(stream, block_forward(hw, c, tag, early_stop=early_stop and bool(replay)))
            p.record(stream, f"ready{s}")
        elif kind == "H":
            p.launch_all(main, head_forward(hw, c))
            p.record(main, "forward_ready")
            p.record(main, "forward_fork")
        elif kind == "D":
            p.launch_all(main, head_backward(hw, c))
        elif kind == "B":
            p.wait(main, f"ready{s}")
            p.launch_all(main, block_backward(hw, c, f"B{layer}"))
            p.record(main, f"consumed{s}")
        else:
            raise ValueError(kind)
    p.launch_all(main, encoder_backward(hw, c))
    if mode == "async":
        p.record(rec, "recovery_join")
        p.wait(main, "recovery_join")
    return p
