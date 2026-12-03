# Project deck

`async-checkpointing-zero.pptx` (present from Keynote; speaker notes on every slide) and `async-checkpointing-zero.pdf`
(fonts embedded, for sending). 16 slides covering background, the single-GPU results, ZeRO, the combined result and the
mechanism, then takeaways.

The .pptx uses Fira Sans (`~/.claude/slide-themes/fonts`); without it installed, PowerPoint/Keynote substitute a font.

## Rebuild

```bash
# figures (isolated env, nothing installed system-wide)
uv run --no-project --with matplotlib --with numpy python make_figures.py
# deck: pptxgenjs 3.12 installed in any scratch dir
NODE_PATH=<scratch>/node_modules node build_deck.js
# PDF
FONTCONFIG_FILE=~/.claude/slide-themes/fonts.conf soffice --headless --convert-to pdf async-checkpointing-zero.pptx
```

## Sources

- Numbers come from `experiments/nirajan_experiments/07_checkpoint_bench/results/FINDINGS.md`, `experiments/nirajan_experiments/08_zero_async/results/FINDINGS.md`,
  and the aggregate and `summary.md` tables next to them. They are copied into `make_figures.py`.
- The trace figure reads `trace_windows.json`. That file was cut from Nsight job 24635171 with
  `python3 extract_trace.py nsys_24635171.sqlite > trace_windows.json`. The sqlite export (33 MB) stays on Delta, in
  `aac-zero-async/experiments/nirajan_experiments/08_zero_async/runs/`.
