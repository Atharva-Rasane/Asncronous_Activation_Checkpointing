"""ZeRO benchmark end to end on CPU processes (gloo). The GPU path differs only in backend and device."""
import json

import pytest
import torch

import bench_zero
from zero_gpu import ZeroTrainer


def run(tmp_path, nproc, *extra):
    code = bench_zero.main(["--nproc", str(nproc), "--preset", "smoke", "--rounds", "2", "--watchdog-min", "0",
                            "--out", str(tmp_path), *extra])
    (run_dir,) = tmp_path.iterdir()
    return code, run_dir


@pytest.mark.parametrize("world", [2, 3])  # 3 does not divide the block size: padded shards
def test_all_stages_pass_and_follow_zero_formulas(tmp_path, world):
    code, run_dir = run(tmp_path, world, "--layers", "3", "--width", "20")
    assert code == 0
    summaries = json.loads((run_dir / "summary.json").read_text())
    assert [s["stage"] for s in summaries] == [0, 1, 2, 3]
    assert all(s["status"] == "ok" and s["check"]["ok"] for s in summaries)
    assert all(s["check"]["worst_rel_err"] < 1e-5 for s in summaries)
    pad = -(-8 * 20 * 20 // world) * world / (8 * 20 * 20)  # padded / real parameter count
    total = lambda s: sum(s["bytes_per_param"].values())
    # fp32: W 4 + G 4 + Adam 8 = 16 bytes/param, divided by N for whatever the stage shards.
    expected = {0: 16, 1: 8 + 8 / world, 2: 4 + 12 / world, 3: 16 / world}
    for s in summaries:
        assert total(s) == pytest.approx(expected[s["stage"]] * pad), s["stage"]
    comm = {s["stage"]: s["comm_x_model"] for s in summaries}
    assert comm[0] == pytest.approx({"all_reduce": pad})
    assert comm[1] == comm[2] == pytest.approx({"reduce_scatter": pad, "all_gather": pad})
    assert comm[3] == pytest.approx({"all_gather": 2 * pad, "reduce_scatter": pad})
    # every stage trains the same model on the same data -> the same loss
    assert len({round(s["loss"], 9) for s in summaries}) == 1
    assert (run_dir / "rank1.log").exists() and "-> PASS" in (run_dir / "bench.log").read_text()
    samples = (run_dir / "samples.jsonl").read_text().splitlines()
    assert len(samples) == 4 * world * 2  # stages x ranks x rounds


def test_stage_subset_and_single_process(tmp_path):
    code, run_dir = run(tmp_path, 1, "--stages", "3")
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert code == 0 and s["stage"] == 3 and s["status"] == "ok"
    assert s["comm_x_model"] == {}  # one process: nothing to communicate


def test_bf16_uses_fp32_master_weights_and_adam():
    t = ZeroTrainer(0, 2, 16, 8, device=torch.device("cpu"), dtype=torch.bfloat16, distributed=False)
    pers = t.persistent_bytes()
    P = 2 * 8 * 16 * 16
    assert pers["params"] == 2 * P and pers["grads"] == 2 * P and pers["optimizer"] == 12 * P  # m, v, master
    x = torch.randn(8, 16).to(torch.bfloat16)
    losses = [t.step(x, 8).loss for _ in range(5)]
    assert losses[-1] < losses[0]  # it trains


@pytest.mark.parametrize("bad", [["--stages", "4"], ["--stages", "a"], ["--rounds", "0"]])
def test_bad_arguments_exit_2(bad):
    with pytest.raises(SystemExit) as e:
        bench_zero.parse_args(bad)
    assert e.value.code == 2


def test_stage3_prefetch_is_exact_and_costs_k_extra_buffers(tmp_path):
    code, run_dir = run(tmp_path, 3, "--stages", "3", "--prefetch", "0,1,2", "--layers", "3", "--width", "20")
    assert code == 0
    summaries = json.loads((run_dir / "summary.json").read_text())
    assert [s["variant"] for s in summaries] == ["zero3", "zero3+prefetch1", "zero3+prefetch2"]
    assert all(s["status"] == "ok" and s["check"]["worst_rel_err"] < 1e-5 for s in summaries)
    # Prefetch changes WHEN gathers happen, never what is computed or how much is sent.
    assert len({round(s["loss"], 9) for s in summaries}) == 1
    assert all(s["comm_x_model"] == summaries[0]["comm_x_model"] for s in summaries)
    assert [s["gathered_buffers_max"] for s in summaries] == [1, 2, 3]


def test_prefetch_only_runs_for_stage3():
    args = bench_zero.parse_args(["--stages", "0,3", "--prefetch", "0,2"])
    assert args.variants == [(0, 0, "base"), (3, 0, "base"), (3, 2, "base")]
    with pytest.raises(AssertionError):
        ZeroTrainer(2, 2, 16, 8, device=torch.device("cpu"), dtype=torch.float32, distributed=False, prefetch=1)


@pytest.mark.parametrize("extra", [[], ["--checkpoint", "all", "--slots", "1"]], ids=["even-2slots", "all-1slot"])
def test_recompute_modes_are_exact_in_every_stage(tmp_path, extra):
    # 6 layers: even checkpoints are 0, 2, 4 -> 3 checkpoints share 2 slots, so slots are recycled.
    code, run_dir = run(tmp_path, 2, "--stages", "0,2,3", "--prefetch", "0,1", "--recompute", "base,sync,async",
                        "--layers", "6", "--width", "16", "--tokens", "8", *extra)
    assert code == 0
    summaries = json.loads((run_dir / "summary.json").read_text())
    assert len(summaries) == (1 + 1 + 2) * 3  # (zero0, zero2, zero3 x 2 prefetch) x 3 recompute modes
    assert all(s["status"] == "ok" and s["check"]["worst_rel_err"] < 1e-5 for s in summaries)
    assert len({round(s["loss"], 9) for s in summaries}) == 1  # identical training in every variant
    by = {s["variant"]: s for s in summaries}
    for v in ("zero0", "zero2", "zero3", "zero3+prefetch1"):
        # recompute changes activation memory, never the communication
        assert by[v + "+sync"]["comm_x_model"] == by[v + "+async"]["comm_x_model"] == by[v]["comm_x_model"]
        act = [by[v + m]["activations_mib"] for m in ("", "+sync", "+async")]
        assert act[1] < act[0] and act[1] <= act[2] <= act[0]


def test_activation_memory_matches_the_checkpoint_plan():
    T, C, L = 8, 16, 6
    kw = dict(device=torch.device("cpu"), dtype=torch.float32, distributed=False)
    act = lambda **k: ZeroTrainer(0, L, C, T, **kw, **k).persistent_bytes()["activations"]
    uh = 2 * T * 4 * C * 4      # one block's (u, h) in fp32
    fixed = (L + 2) * T * C * 4  # x_0..x_L and the gradient buffer
    assert act() == fixed + L * uh                                   # base: every block keeps (u, h)
    assert act(recompute="sync") == fixed + 3 * uh + 1 * uh          # 3 kept, 1 slot
    assert act(recompute="async") == fixed + 3 * uh + 2 * uh         # 3 kept, 2 slots
    assert act(recompute="async", checkpoint="all", slots=1) == fixed + uh


def test_default_lr_scales_with_width():
    assert bench_zero.parse_args(["--width", "256"]).lr == pytest.approx(0.25 / 256)  # ~1e-3
    assert bench_zero.parse_args(["--width", "2048"]).lr == pytest.approx(0.25 / 2048)
    assert bench_zero.parse_args(["--width", "2048", "--lr", "3e-4"]).lr == 3e-4


def test_divergence_is_reported_not_timed(tmp_path):
    # An absurd learning rate blows the loss up: the variant must be marked, not silently timed on inf/NaN.
    code, run_dir = run(tmp_path, 2, "--stages", "0", "--lr", "1e6", "--rounds", "4", "--no-check")
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert code == 1 and s["status"] == "diverged"
    assert "lower --lr" in s["error"]


def test_trained_loss_goes_down(tmp_path):
    code, run_dir = run(tmp_path, 2, "--stages", "0,3", "--rounds", "5")
    for s in json.loads((run_dir / "summary.json").read_text()):
        assert s["loss"] < s["loss_first"], s["variant"]


def test_shuffle_and_aggregate_repeats(tmp_path):
    import aggregate
    dirs = []
    for seed in (1, 2):
        out = tmp_path / f"r{seed}"
        assert bench_zero.main(["--nproc", "2", "--preset", "smoke", "--rounds", "2", "--watchdog-min", "0",
                                "--stages", "3", "--recompute", "base,sync,async", "--shuffle", str(seed),
                                "--out", str(out)]) == 0
        (d,) = out.iterdir()
        dirs.append(d)
    orders = [[s["variant"] for s in json.loads((d / "summary.json").read_text())] for d in dirs]
    assert sorted(orders[0]) == sorted(orders[1]) == ["zero3", "zero3+async", "zero3+sync"]
    text = aggregate.report(aggregate.load(dirs), "zero3+sync", ["step_ms"])
    assert "| zero3+async | 2 |" in text and "Paired difference" in text
