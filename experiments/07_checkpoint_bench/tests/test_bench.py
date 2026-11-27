"""The benchmark pipeline end to end on the CPU backend (the GPU path differs only in cuda_streams.py)."""
import json
import logging

import pytest
import torch

import bench
import summarize
from model import gelu_grad

SMOKE = ["--device", "cpu", "--layers", "4", "--width", "32", "--tokens", "16", "--warmup", "1", "--rounds", "3",
         "--watchdog-min", "0"]


@pytest.fixture(autouse=True)
def _restore_logging():
    yield
    logging.getLogger().handlers.clear()


def run(tmp_path, *extra):
    code = bench.main([*SMOKE, "--out", str(tmp_path), *extra])
    (run_dir,) = tmp_path.iterdir()
    return code, run_dir


def test_smoke_run_writes_every_output(tmp_path):
    code, run_dir = run(tmp_path, "--tag", "t")
    assert code == 0
    assert run_dir.name.endswith("_local_t")
    for name in ("bench.log", "env.json", "samples.jsonl", "summary.json", "summary.md"):
        assert (run_dir / name).stat().st_size > 0, name
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert s["status"] == "ok" and set(s["modes"]) == {"base", "sync", "async"}
    assert all(c["ok"] for c in s["check"].values())
    assert s["check"]["sync"]["bitwise_equal"] and s["check"]["async"]["bitwise_equal"]
    assert {c["vs_autograd_tokens"] for c in s["check"].values()} == {16}  # T=16 < CHECK_TOKENS: full size
    samples = [json.loads(l) for l in (run_dir / "samples.jsonl").read_text().splitlines()]
    assert len(samples) == 3 * 3  # rounds x modes
    assert {s["position"] for s in samples if s["mode"] == "async"} == {0, 1, 2}  # order rotates
    # Memory: sync keeps the fewest activations, async pays for its extra slot(s).
    act = {m: s["modes"][m]["activation_mib"] for m in s["modes"]}
    assert act["sync"] < act["async"] <= act["base"]
    log = (run_dir / "bench.log").read_text()
    assert "check async vs base" in log and "PASS" in log and "summary (1 ok, 0 failed)" in log


def test_sweep_and_failed_config_does_not_stop_the_others(tmp_path):
    # --checkpoint 3 is valid for 4 layers but not for 2: the 2-layer config must fail, the 4-layer one run.
    code, run_dir = run(tmp_path, "--layers", "2,4", "--checkpoint", "3")
    assert code == 1
    statuses = {s["config"]: s["status"] for s in json.loads((run_dir / "summary.json").read_text())}
    assert statuses == {"L2_C32_T16": "failed", "L4_C32_T16": "ok"}
    assert "config L2_C32_T16 FAILED" in (run_dir / "bench.log").read_text()


def test_mode_subset(tmp_path):
    code, run_dir = run(tmp_path, "--modes", "sync,async")
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert code == 0 and set(s["modes"]) == {"sync", "async"}
    assert "vs_base_rel_err" not in s["check"]["sync"]  # sync is the reference when base is absent
    assert s["check"]["sync"]["vs_autograd_rel_err"] < 1e-5
    assert "async_saving_vs_sync" in s and "hidden_fraction" not in s


@pytest.mark.parametrize("bad", [["--modes", "fast"], ["--layers", "x"], ["--slots", "0"]])
def test_bad_arguments_exit_2(bad):
    with pytest.raises(SystemExit) as e:
        bench.parse_args(bad)
    assert e.value.code == 2


def test_summarize_combines_runs(tmp_path, capsys):
    run(tmp_path)
    assert summarize.main([str(d) for d in tmp_path.iterdir()] + ["--csv", str(tmp_path / "all.csv")]) == 0
    out = capsys.readouterr().out
    assert "L4_C32_T16" in out and "| cpu |" in out
    assert (tmp_path / "all.csv").read_text().count("\n") == 2  # header + one row


def test_fused_gelu_backward_matches_the_written_out_formula():
    u = torch.linspace(-6, 6, 1001, dtype=torch.float64)
    g = torch.randn(1001, dtype=torch.float64)
    assert torch.allclose(torch.ops.aten.gelu_backward(g, u), g * gelu_grad(u), atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_smoke(tmp_path):
    code = bench.main(["--device", "cuda", "--layers", "4", "--width", "256", "--tokens", "512", "--warmup", "1",
                       "--rounds", "3", "--out", str(tmp_path)])
    assert code == 0


def test_autograd_check_runs_on_a_small_copy(tmp_path, monkeypatch):
    # Big configs: the fp32 autograd reference runs on CHECK_TOKENS tokens, the race check at full size.
    monkeypatch.setattr(bench, "CHECK_TOKENS", 8)
    code, run_dir = run(tmp_path)
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert code == 0
    assert {c["vs_autograd_tokens"] for c in s["check"].values()} == {8}
    assert s["check"]["async"]["bitwise_equal"]  # full-size comparison with base still ran


def test_autograd_check_uses_the_first_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "CHECK_LAYERS", 2)
    code, run_dir = run(tmp_path)
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert code == 0 and {c["vs_autograd_layers"] for c in s["check"].values()} == {2}


def test_without_base_sync_and_async_are_compared_bitwise(tmp_path):
    code, run_dir = run(tmp_path, "--modes", "sync,async")
    (s,) = json.loads((run_dir / "summary.json").read_text())
    assert code == 0 and s["check"]["async"]["bitwise_equal"]
