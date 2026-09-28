# R1 官方权重指标（st-r1-eval-01，Kaggle T4，mamba-ssm 路径，2026-09-27T08:12:28Z→2026-09-27T08:48:30Z）

评测集 results/r1/eval_list.json：COCO val2017 前 20 张 × WikiArt 40 张 = 800 对；内容与风格都 Resize 到 res×res（stylize_r1.py）。FID/ArtFID：ArtFID Inception3（art_inception.pth）2048-d，800 张风格化 vs 40 张风格图，N<5000 时 StyleID 的 art_fid_inf 退化为普通 FID。ArtFID = (1+LPIPS)(1+FID)。

| 配置 | 对数 | LPIPS(alex)↓ | FID↓ | ArtFID↓ | CFSD↓ | 内容损失(上游 relu4_1+5_1) | 风格损失(上游 5 层) | SSIM↑ | 延迟 s/张(T4) | 峰值显存 MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| x4_r256_mamba | 800 | 0.4984 | 22.45 | 35.14 | 0.0890 | 1.507 ± 0.435 | 1.257 ± 0.429 | 0.504 | 0.121 | 249 |
| x4_r512_mamba | 800 | 0.5327 | 21.28 | 34.15 | 0.1826 | 1.341 ± 0.384 | 1.174 ± 0.507 | 0.499 | 0.412 | 732 |
| x8_r256_mamba | 800 | 0.4353 | 21.64 | 32.50 | 0.0684 | 1.322 ± 0.434 | 1.863 ± 0.610 | 0.559 | 0.050 | 127 |
| x8_r512_mamba | 800 | 0.4695 | 24.11 | 36.89 | 0.1341 | 1.156 ± 0.409 | 1.150 ± 0.430 | 0.580 | 0.133 | 256 |
| 论文 Table 1 SaMam（512², RTX 3090，图源不同不可直比） | 800 | 0.3884 | 17.946 | 26.305 | 0.2703 | — | — | — | 0.034 | — |

## 参数量 / MACs（512² 内容 + 512² 风格，complexity.py，纯 torch 图上计）

| 模型 | 参数量 M（model.* 全部） | thop GMACs | torch flop_counter GMACs | 论文 |
| --- | --- | --- | --- | --- |
| patch 8 | 19.772 | 30.65 | 36.05 | 18.50 M / 77.1 GMACs |
| patch 4 | 20.141 | 103.86 | 125.49 | 18.50 M / 77.1 GMACs |

## 样例图在哪（09-28 修订）

- 风格化样例图（每配置 20 张 content×style 对 + 拼图）只以真二进制存在于调度器取回的 `results/r1/raw/st-r1-eval-01/samples/`（grid_x4_r256 / grid_x4_r512 / grid_x8_r256 与对应逐对目录，字节数与 Kaggle 输出一致）；**x8@512 的 grid/逐对图仅在 Kaggle 输出 samples/，仓内无**（`grid_x8_r512_mamba.jpg` 2.48 MB + `x8_r512_mamba/` 20 张 1.5 MB 撞上每 kernel ≤20 MB 取回上限；协调者 12:10Z 定本周不补取，D 写报告真需要 teaser 时由协调者做一次定向补取；Kaggle 输出永存，不会丢）。
- 早先 results/r1 下的 samples/、samples_teaser_r512.jpg、official_samples_grid_x8_mamba.jpg、official_samples_sel/*.jpg 是经 MCP 推上来的 base64 文本假图，已于 09-28 全部删除（67e73dc、dc97e63、74afcdc、bde842c…58de9ea）。GitHub MCP 只能推文本，位图一律不再经它入库。
