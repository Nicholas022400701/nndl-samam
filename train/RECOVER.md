# 训练环境恢复与结果重算

1. 从仓库检出所需分支或锁定的提交，保留 `train/`、`common/` 和 `results/r2/` 的目录结构。评测输入清单在 `results/r1/eval_list.json`，训练协议在 `train/PROTOCOL.md`，协议参数在 `train/state/protocol.json`。
2. 先查看 `orch/state.json` 中对应作业状态及 `results/r2/raw/<slug>/` 是否已有输出；重启本地环境不会停止已有远端作业，不需要再提交同一 slug。调度和接管规则见 [orch/README.md](../orch/README.md)，训练登记见 `orch/plan/B.json`。
3. 优先使用现有输出重算。训练比较用 `train/abl_compare.py`（例如 `--abl st-r2-abl-d-01 --name abl_d`，批大小从 `run.json` 读取），已有评测的汇总见 `train/abl_cd_table.py`。协议缺失时，在仓库根目录运行 `python3 train/protocol.py --speed results/r2/raw/st-r2-speed-01/results/speed.json --trainH 7.2`，输入为 `results/r2/raw/st-r2-speed-01/results/speed.json`。
4. 如确需取回旧作业的缺失文件，使用授权账户和 `train/kfetch.py` 的分页下载函数，或 Kaggle CLI；只在本机补齐缺失文件，凭证不要写进仓库。训练作业未到 `COMPLETE` 时，其输出不保证能通过 `kernel_sources` 挂给下游（例如 `st-r2-train-01` → `st-r2-eval-01`）。先核对实际需要的检查点；续训的 `--auto-resume 1` 需要能读到 `ckpt/last.ckpt`，评测使用 `ckpt/model_only.pt`。
5. `results/*/raw/<slug>/` 和 `orch/kernels/<id>-r1/` 由调度器写入，不手工提交到这些目录。派生表、说明及图放在 `results/r2/`。

训练行为和历史实验记录见 [NOTES.md](NOTES.md) 与 [R2 汇总](../results/r2/REPORT.md)。
