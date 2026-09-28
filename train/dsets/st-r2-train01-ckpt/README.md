# st-r2-train01-ckpt

Checkpoints of the short SaMam baseline run `st-r2-train-01` (batch 8, seed 0, lr 1e-4, crop 256, patch 8; upstream Chernobyllight/SaMam @ b0911ac).
- `model_only.pt` — final weights, global_step 6675 (v1).
- `step_002000_model_only.pt` — weights at global_step 2000 (Lightning `ckpt/step_002000.ckpt` with optimizer state stripped), added in v2 for the
  step-aligned comparison against the 2000-step ablation runs (`st-r2-eval-03`).
- `run.json`, `losses.json` — run config and per-step losses of the baseline.
