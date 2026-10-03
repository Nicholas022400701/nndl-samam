# CPU study review bundle

Read `REPORT.md` for the result and `PAPER_ADDITION.md` for a separately supplied English draft. Neither was inserted into the original report or slides.

## Included evidence
- `metrics.csv`: 308 method/case rows; composite key is subset/sequence/frame/style/method.
- `local-paired-changes.csv`: every held-out local result; no favourable-case filtering.
- `new-style-means.csv`: average over the two contents per new style.
- `case-costs.csv`, `repair-scope.csv`: measured model-forward cost and edited-area definition.
- `temporal-by-sequence.csv`: five sequences by seven methods. `temporal-transitions.csv` contains repeated methods on the same 35 transitions, not independent samples.
- `temporal-quality-frames.csv`: quality proxies on frames 0/3/7 only.
- `evidence.json`: the reconciled computation, independent checks, comparison plan and scopes.
- `privacy-audit.json`: bounded audit scope, tests and known public metadata.
- `figures/`: all 24 new-style cases, a transfer/failure illustration, flip diagnostics and short-video spot checks. The supplied HTML chart is built using the canonical inline-chart builder.
- `raw-json/`: immutable measured JSON copied for inspection; no raw credential logs.
- `code/`: exact CPU inference, metric, repair and analysis scripts; no key.

## Reproduction

The private branch already contains `.ci/cpu_entry.py`, `cpu_metrics.py`, `cpu_local.py` and `cpu_temporal.py`. `PROTOCOL.md` records the hypothesis changes and lock timing. `result-assets.csv` lists private Release filenames and hashes; the common input bundle and all full arrays/images remain in the private Releases named in the report.

For full independent array checks, retrieve the listed result assets from the private repository with your existing authenticated GitHub access. Preserve the recorded run/slot directory layout under `/data/raw`. Run `code/cpu_study.py`; it regenerates the numeric tables and evidence under `/data/analysis/cpu-study`. The script deliberately fails if arrays needed for bitwise preservation checks are missing. Inspect the small raw JSON and CSV files in this bundle for a lighter audit; that does not rerun the model.

The public `cpu.yml` runner accepts exact private source SHAs, phase and numeric slot lists, and a recipient public key. Use the recorded revisions and slots rather than the latest branch HEAD. It requires the pre-existing repository secret for private reads/writes. Never add a PAT or private decryption key to code, logs, Notion reports or either repository. Public artifacts expire after seven days; the private Release copies are the durable source and do not require the RSA key to read.

The local analysis uses Python, numpy, pandas and Pillow; model jobs pin torch 2.10.0+cpu / torchvision 0.25.0. The public source pins the other CPU dependencies. Model-forward cost excludes local mask computation and style encoding. No training, GPU notebook, original report rebuild or allinone replacement occurred in this experiment.
