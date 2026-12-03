"""Combine the results of many bench.py runs (e.g. several Delta jobs) into one table.

    uv run python experiments/nirajan_experiments/07_checkpoint_bench/summarize.py                     # every run under runs/
    uv run python experiments/nirajan_experiments/07_checkpoint_bench/summarize.py runs/2026*_123456*  # chosen runs
    uv run python experiments/nirajan_experiments/07_checkpoint_bench/summarize.py --csv all.csv

Each row is one (run, config). The GPU name and SLURM job id come from the run's env.json, so results
from A100 and A40 nodes, or different code versions (git commit), stay distinguishable.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_rows(run_dirs: list[Path]) -> list[dict]:
    rows = []
    for d in sorted(run_dirs):
        summary_path, env_path = d / "summary.json", d / "env.json"
        if not summary_path.exists():
            print(f"skipping {d}: no summary.json (still running, or crashed before the first config ended?)",
                  file=sys.stderr)
            continue
        env = json.loads(env_path.read_text()) if env_path.exists() else {}
        gpu = env.get("gpu", {}).get("name", "cpu")
        for s in json.loads(summary_path.read_text()):
            modes = s.get("modes", {})
            save = s.get("async_saving_vs_sync") or {}
            rows.append({
                "run": d.name, "job": env.get("slurm", {}).get("SLURM_JOB_ID", "local"), "gpu": gpu,
                "commit": env.get("git_commit", "")[:8], "config": s["config"], "layers": s.get("layers"),
                "width": s.get("width"), "tokens": s.get("tokens"), "dtype": s.get("dtype"),
                "slots": s.get("slots"), "priority": s.get("priority"), "status": s["status"],
                **{f"{m}_ms": modes.get(m, {}).get("median_ms") for m in ("base", "sync", "async")},
                **{f"{m}_act_mib": modes.get(m, {}).get("activation_mib") for m in ("base", "sync", "async")},
                "async_saving": save.get("median"),
                "saving_ci_lo": (save.get("ci95") or [None, None])[0],
                "saving_ci_hi": (save.get("ci95") or [None, None])[1],
                "hidden_fraction": s.get("hidden_fraction"),
            })
    return rows


def fmt(v, spec="{:.2f}"):
    return "-" if v is None else spec.format(v)


def markdown(rows: list[dict]) -> str:
    out = ["| gpu | job | config | dtype | slots | priority | base ms | sync ms | async ms | async saves (95% CI) | hidden | status |",
           "|---|---|---|---|---:|---|---:|---:|---:|---|---:|---|"]
    for r in rows:
        save = "-" if r["async_saving"] is None else (
            f"{100 * r['async_saving']:+.2f}% ({100 * r['saving_ci_lo']:+.2f} .. {100 * r['saving_ci_hi']:+.2f})")
        hidden = "-" if r["hidden_fraction"] is None else f"{100 * r['hidden_fraction']:.0f}%"
        out.append(f"| {r['gpu']} | {r['job']} | {r['config']} | {r['dtype']} | {fmt(r['slots'], '{}')} | {r['priority'] or '-'} | "
                   f"{fmt(r['base_ms'])} | {fmt(r['sync_ms'])} | {fmt(r['async_ms'])} | {save} | {hidden} | {r['status']} |")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", type=Path, help="run directories (default: all under runs/)")
    p.add_argument("--csv", type=Path, help="also write every column to this CSV file")
    args = p.parse_args(argv)
    run_dirs = args.runs or [d for d in (HERE / "runs").glob("*") if d.is_dir()]
    rows = load_rows(run_dirs)
    if not rows:
        print("no results found", file=sys.stderr)
        return 1
    print(markdown(rows))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
