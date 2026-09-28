# st-r2-abl-c01-ckpt

Placeholder (v1). Will hold `model_only.pt` (+ `run.json`, `losses.json`) of the short SaMam ablation run
`st-r2-abl-c-01` (SAIN → plain instance norm, 2000 steps) if that kernel's output cannot be mounted directly.
The evaluation kernel `st-r2-abl-c-ev-01` mounts both this dataset and the kernel output and picks whichever
contains a checkpoint.
