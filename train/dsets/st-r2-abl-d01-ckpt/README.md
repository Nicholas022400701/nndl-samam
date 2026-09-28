# st-r2-abl-d01-ckpt

Placeholder (v1). Will hold `model_only.pt` (+ `run.json`, `losses.json`, `abl_d_decision.json`) of the short SaMam ablation run
`st-r2-abl-d-01` (patch size 4 instead of 8) if that kernel's output cannot be mounted directly.
The evaluation kernel `st-r2-abl-d-ev-01` mounts both this dataset and the kernel output and picks whichever
contains a checkpoint.
