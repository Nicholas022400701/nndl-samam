# results/r2/REPORT.md — R2 短程训练复现（agent B）

> 状态：训练 kernel `st-r2-train-01` 完成；评测 kernel `st-r2-eval-02` 由调度器推送，结果见 §3（待填）。消融 (e) `st-r2-abl-e-01` 运行中，见 §5。
> 唯一事实源仍是 war room §6/§8；本文件是 B 的产出汇总，数字均可在 `results/r2/raw/` 与 `train/state/` 复核。

## 0. 结论（一句话）
用 Kaggle T4 单卡、6675 步 × batch 8（看过 53.4k 张图 = 官方 200k 步 × 8 的 3.3%）复现 SaMam 训练：**训练管线可跑通，四项损失持续下降（content 前 200 步先升后降）且未收敛**（content 16.8→12.5、style 103→19.6、id1 22.4→0.62、id2 34.8→14.3），样例内容保留完整、风格迁移弱到中等；与官方 x8 权重在同一 800 对评测集上的指标差距见 §3/§4。

## 1. 协议 vs 实际执行（差异只在训练量与数据规模）
| 项 | 官方（代码默认 / 论文） | 本方短程 st-r2-train-01 |
| --- | --- | --- |
| 迭代 | 200k（论文 1M，每 0.25M 减半） | **6675**（计划 7500，时间盒 25920 s 到点即停；实测 3.873 s/step，测速估的是 3.222） |
| batch / 裁剪 | 8 / Resize 512 → RandomCrop 256 | 8 / 同（数据预先 resize 到 512² 的 tar，st-r2-data-01） |
| 看过的图像 | 1.6 M（200k×8） | **53.4 k（3.3%）** |
| 数据 | COCO train2017 + WikiArt 全量 | 各 10k 子集（种子 0） |
| lr / 损失权重 | 1e-4/(1+2e-5·it)；content 7 / style 7 / λ1 70 / λ2 1 | 同 |
| 模型 | embed 256 / patch 8 / d_state 16 / 19.772 M 参数 | 同（upstream b0911ac） |
| mamba 核 | mamba_ssm（作者 3090） | mamba_ssm 2.3.2.post1 预编译 wheel（`--mamba 2`，装 42 s） |
| 硬件 | 未写（论文 RTX 3090） | Kaggle Tesla T4 16 GB，torch 2.10.0+cu128，峰值显存 14.6 GB |
| 时长 | — | 训练 25850 s（7.18 h），kernel 8.3 h 到 timeout 被 CANCEL（评测段被杀，见 §6） |

## 2. 训练曲线
![loss curves](train01_losses.svg)

100 步均值 [content×7, style×7, id1×70, id2×1, total]：
| 步 | content | style | id1 | id2 | total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0–99 | 16.8 | 103.1 | 22.43 | 34.8 | 177.2 |
| 100–199 | 23.1 | 64.2 | 3.92 | 33.4 | 124.6 |
| 500 | 19.3 | 37.2 | 2.30 | 28.5 | 87.4 |
| 1000 | 17.9 | 35.1 | 1.83 | 26.2 | 81.1 |
| 1500 | 16.9 | 28.1 | 1.59 | 24.1 | 70.7 |
| 2000 | 15.9 | 26.3 | 1.25 | 21.9 | 65.4 |
| 3000 | 14.7 | 22.8 | 0.96 | 18.4 | 56.8 |
| 4000 | 14.0 | 22.0 | 0.85 | 17.2 | 54.1 |
| 5000 | 13.3 | 21.7 | 0.86 | 16.1 | 51.9 |
| 6000 | 12.6 | 20.9 | 0.67 | 14.8 | 49.0 |
| 末 100（6575–6674） | 12.5 | 19.6 | 0.61 | 14.3 | 47.0 |

- content 项前 200 步先升后降（模型先学会"复制风格"再回收内容），其余三项单调下降；末段仍有斜率，**未收敛**。
- 样例（`raw/st-r2-train-01/samples/step_006675.jpg`）：内容结构完整，颜色/笔触向风格图靠拢但纹理弱。

## 3. 评测（R1 同一评测集：20 内容 × 40 风格 = 800 对，512 与 256 两档，A 的 `common/metrics.py`，同 T4，mamba 核）
__EVAL_TABLE__

## 4. 解读
__INTERP__

## 5. 消融 (e) 去 identity loss（`st-r2-abl-e-01`，论文 Table 2 未做）
__ABL__

## 6. 成本与事故
| 项 | GPU 墙钟 |
| --- | ---: |
| st-r2-speed-01 测速 | 0.5 h |
| st-r2-train-01 | 8.3 h（训练 7.18 h + 评测段 1.1 h 被 timeout 杀掉） |
| st-r2-eval-01 | ≈0.1 h（ERROR：非 COMPLETE kernel 输出不挂载） |
| st-r2-eval-02 | __EVAL_H__ |
| st-r2-abl-e-01 | __ABL_H__（双推：调度器 02:04:43Z + 本方手推 02:07:44Z，两个会话并行，配额按 2× 计） |
| st-r2-abl-e-ev-01 | __ABLEV_H__ |
- 事故：① `trainer.fit()` 结束后 Lightning 把模型搬回 CPU，kernel 内评测在 CPU 上跑（14 s/张）→ 被 timeout 杀，损失 1.1 h；修法：训练/评测分 kernel，fit 后显式 `.cuda()`。② 非 COMPLETE 版本的 kernel 输出不会挂载到下游 → eval-01 ERROR；修法：ckpt 另做私有 dataset（st-r2-train01-ckpt）。③ abl-e-01 双推（本地 push 只查本地状态文件，没查 Kaggle）；修法：`kag.py push` 先查 `kernels_status`，已存在即拒绝。详见 `train/NOTES.md` §9、`train/PROTOCOL.md` 协议修订。

## 7. 产出
- 代码：`train/train_short.py`、`train/eval_ckpt.py`、`train/samam_ext.py`、`train/ablate/`、`train/mktrain.sh`/`mkeval.sh`/`mkkernel.py`、`train/post_eval.py`、`train/watch.py`
- 数据/中间物：`train/raw`（无）；`train/state/*.json`；Kaggle 私有 dataset `st-r2-train01-ckpt`（model_only.pt 79 MB, step 6675）、`st-r2-abl-e01-ckpt`
- 结果：`results/r2/train01_summary.json`、`train01_losses.svg`、`raw/st-r2-train-01/`（losses/run/samples/log）、`raw/st-r2-eval-02/`（json/jpg/log）、`st-r2-eval-02_summary.json`、`st-r2-eval-02_table.md`
- Kaggle：st-r2-train-01（v1 CANCEL_ACKNOWLEDGED, 训练完整）、st-r2-eval-02、st-r2-abl-e-01、st-r2-abl-e-ev-01（均私有，账号 oppenheimersith）
