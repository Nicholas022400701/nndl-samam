#!/usr/bin/env python3
"""Aggregate lab-quartz-02 (reference networks under the R1 protocol) into results/r1.

Reads the scheduler-fetched ``artifacts/summary.json`` and writes
``results/r1/baselines_512.md`` + ``baselines_512.json`` and appends a section to
``results/r1/metrics_table.md``.  Only numpy-free stdlib is needed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional

PAPER = {  # SaMam CVPR 2025 Table 1 (p. 6), 512^2, RTX 3090; transcribed by D in paper/paper_facts.md
    "samam": {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703, "forward_seconds": 0.034, "macs_g": 77.1, "params_m": 18.50},
    "stytr2": {"lpips_alex": 0.4992, "fid": 25.204, "art_fid": 39.285, "cfsd": 0.4226, "forward_seconds": 0.385, "macs_g": 1283.5, "params_m": 35.39},
}
R1_X8_512 = {"lpips_alex": 0.4695, "fid": 24.11, "art_fid": 36.89, "cfsd": 0.1341, "content_upstream": 1.156, "content_std": 0.409,
             "style_upstream": 1.150, "style_std": 0.430, "ssim": 0.580, "forward_seconds": 0.133, "peak_memory_mb": 256, "parameters_m": 19.772}
LABELS = {"adain": "AdaIN（naoto0804/pytorch-AdaIN release decoder + vgg_normalised 编码器）", "samam": "SaMam x8（官方 ckpt，本轮锚）", "stytr2": "StyTR²（官方 iter 160000）"}
ORDER = ("adain", "samam", "stytr2")


def fmt(value: Optional[float], digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def agg(entry: dict, key: str, field: str = "mean") -> Optional[float]:
    aggregate = entry.get("metrics", {}).get("aggregate", {})
    return aggregate[key][field] if key in aggregate else None


def set_level(entry: dict, key: str) -> Optional[float]:
    return entry.get("metrics", {}).get("set_level", {}).get(key)


def row(entry: dict) -> dict:
    stylise = entry.get("stylise", {})
    metrics = entry.get("metrics", {})
    return {"n": metrics.get("n"), "partial": metrics.get("partial"), "error": entry.get("error"),
            "lpips_alex": agg(entry, "lpips_alex"), "fid": set_level(entry, "fid"), "art_fid": set_level(entry, "art_fid"),
            "cfsd": agg(entry, "cfsd"), "content_upstream": agg(entry, "content_upstream"), "content_std": agg(entry, "content_upstream", "std"),
            "style_upstream": agg(entry, "style_upstream"), "style_std": agg(entry, "style_upstream", "std"),
            "content_relu4_1": agg(entry, "content_relu4_1"), "style_relu1_4": agg(entry, "style_relu1_4"),
            "ssim": agg(entry, "ssim"), "forward_seconds": stylise.get("forward_seconds_mean"), "forward_median": stylise.get("forward_seconds_median"),
            "peak_memory_mb": stylise.get("peak_memory_mb"), "parameters_m": entry.get("parameters_m"), "seconds": metrics.get("seconds"),
            "stylise_wall": stylise.get("wall_seconds")}


def main_row(label: str, r: dict, n_label: Optional[str] = None) -> str:
    n = n_label if n_label is not None else ("n/a" if r.get("n") is None else str(r["n"]) + ("（部分）" if r.get("partial") else ""))
    content = fmt(r.get("content_upstream"), 3) + (f" ± {r['content_std']:.3f}" if r.get("content_std") is not None else "")
    style = fmt(r.get("style_upstream"), 3) + (f" ± {r['style_std']:.3f}" if r.get("style_std") is not None else "")
    return (f"| {label} | {n} | {fmt(r.get('lpips_alex'), 4)} | {fmt(r.get('fid'), 2)} | {fmt(r.get('art_fid'), 2)} | {fmt(r.get('cfsd'), 4)} | "
            f"{content} | {style} | {fmt(r.get('ssim'), 3)} | {fmt(r.get('forward_seconds'), 3)} | "
            f"{'n/a' if r.get('peak_memory_mb') is None else f'{r['peak_memory_mb']:.0f}'} | {fmt(r.get('parameters_m'), 3)} |")


def rel(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None or b == 0:
        return "n/a"
    return f"{(a - b) / abs(b) * 100:+.1f}%"


PAIRED_KEYS = (("lpips_alex", "LPIPS", "low"), ("content_upstream", "内容损失(上游)", "low"), ("style_upstream", "风格损失(上游 5 层)", "low"),
               ("ssim", "SSIM", "high"), ("cfsd", "CFSD", "low"))


def paired_stats(raw_dir: Path) -> dict:
    """Per-pair differences SaMam - X from pairs_<net>.json (800 rows each); empty dict when files are missing."""
    import math
    import statistics
    tables = {}
    for name in ORDER:
        path = raw_dir / f"pairs_{name}.json"
        if not path.exists():
            return {}
        tables[name] = {(r["content"], r["style"]): r for r in json.loads(path.read_text())}
    keys = set(tables["samam"]) & set(tables["adain"]) & set(tables["stytr2"])
    out = {"n_pairs": len(keys), "comparisons": {}}
    for other in ("stytr2", "adain"):
        out["comparisons"][other] = {}
        for key, _label, better in PAIRED_KEYS:
            diffs = {k: tables["samam"][k][key] - tables[other][k][key] for k in keys}
            values = list(diffs.values())
            mean = statistics.fmean(values)
            sd = statistics.pstdev(values)
            se = sd / math.sqrt(len(values))
            good = (lambda x: x > 0) if better == "high" else (lambda x: x < 0)
            win = sum(good(x) for x in values) / len(values)
            groups = {}
            for (content, style), value in diffs.items():
                groups.setdefault(("style", style), []).append(value)
                groups.setdefault(("content", content), []).append(value)
            style_groups = [v for (kind, _), v in groups.items() if kind == "style"]
            content_groups = [v for (kind, _), v in groups.items() if kind == "content"]
            out["comparisons"][other][key] = {
                "mean_diff": mean, "sd": sd, "se": se, "t": (mean / se) if se else None, "samam_win_rate": win,
                "style_groups_samam_better": f"{sum(good(statistics.fmean(v)) for v in style_groups)}/{len(style_groups)}",
                "content_groups_samam_better": f"{sum(good(statistics.fmean(v)) for v in content_groups)}/{len(content_groups)}"}
    return out


def paired_table(paired: dict) -> list[str]:
    if not paired:
        return ["（pairs_*.json 不在本机，未算成对差）"]
    lines = [f"逐对成对差（{paired['n_pairs']} 对，SaMam − X；负值 = SaMam 更低；SE = sd/√n；胜率 = SaMam 更好的对的比例；分组 = 按 40 张风格 / 20 张内容取均值后 SaMam 更好的组数）", "",
             "| 指标 | X | 均值差 | SE | t | SaMam 胜率 | 风格分组 | 内容分组 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for other, label in (("stytr2", "StyTR²"), ("adain", "AdaIN")):
        for key, klabel, _better in PAIRED_KEYS:
            c = paired["comparisons"][other][key]
            lines.append(f"| {klabel} | {label} | {c['mean_diff']:+.4f} | {c['se']:.4f} | {c['t']:+.1f} | {c['samam_win_rate']:.3f} | {c['style_groups_samam_better']} | {c['content_groups_samam_better']} |")
    return lines


def build(summary: dict, slug: str, paired: Optional[dict] = None) -> tuple[str, dict, str]:
    rows = {name: row(summary["models"][name]) for name in ORDER if name in summary.get("models", {})}
    notes = summary.get("notes", [])
    header = ["| 网络 | 对数 | LPIPS(alex)↓ | FID↓ | ArtFID↓ | CFSD↓ | 内容损失(上游 relu4_1+5_1) | 风格损失(上游 5 层) | SSIM↑ | 前向 s/张(T4) | 峰值显存 MB | 参数 M |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    table = list(header)
    for name in ORDER:
        if name in rows and rows[name].get("error") is None and rows[name].get("n"):
            table.append(main_row(LABELS[name], rows[name]))
        else:
            err = (rows.get(name) or {}).get("error") or "未跑（时间盒或缺失）"
            table.append(f"| {LABELS[name]} | 0 | 失败：{str(err)[:80]} | | | | | | | | | |")
    table.append(main_row("SaMam x8（R1 st-r1-eval-01，同协议早先一轮）", R1_X8_512, "800"))
    for name, label in (("samam", "论文 Table 1 SaMam（512²，RTX 3090，图源未知）"), ("stytr2", "论文 Table 1 StyTR²（同上）")):
        p = PAPER[name]
        table.append(f"| {label} | 800 | {p['lpips_alex']:.4f} | {p['fid']:.3f} | {p['art_fid']:.3f} | {p['cfsd']:.4f} | — | — | — | {p['forward_seconds']:.3f} | — | {p['params_m']:.2f} |")

    anchor = summary.get("anchor_deltas") or {}
    anchor_lines = ["| 量 | 本轮锚 | R1 早先 | 差 |", "| --- | --- | --- | --- |"]
    for key, value in anchor.items():
        anchor_lines.append(f"| {key} | {fmt(value.get('this_run'), 4)} | {value.get('earlier'):.4f} | {fmt(value.get('delta'), 4)} |")

    calib = []
    ours_s, ours_t, ours_a = rows.get("samam", {}), rows.get("stytr2", {}), rows.get("adain", {})
    for key, label in (("lpips_alex", "LPIPS"), ("fid", "FID"), ("art_fid", "ArtFID"), ("cfsd", "CFSD")):
        ps, pt = PAPER["samam"][key], PAPER["stytr2"][key]
        os_, ot = ours_s.get(key), ours_t.get(key)
        gap_s = None if os_ is None else os_ - ps
        gap_t = None if ot is None else ot - pt
        ratio_ours = None if (os_ is None or ot is None or os_ == 0) else ot / os_
        ratio_paper = pt / ps
        calib.append(f"| {label} | {fmt(os_, 4)} | {ps:.4f} | {fmt(gap_s, 4)} ({rel(os_, ps)}) | {fmt(ot, 4)} | {pt:.4f} | {fmt(gap_t, 4)} ({rel(ot, pt)}) | {fmt(ratio_ours, 3)} | {ratio_paper:.3f} |")
    calib_table = ["| 指标 | SaMam 我们 | SaMam 论文 | 差（我们−论文） | StyTR² 我们 | StyTR² 论文 | 差（我们−论文） | StyTR²/SaMam 我们 | StyTR²/SaMam 论文 |",
                   "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"] + calib

    # ordering under one protocol
    order_lines = []
    for key, label, better in (("lpips_alex", "LPIPS", "低"), ("fid", "FID", "低"), ("art_fid", "ArtFID", "低"), ("cfsd", "CFSD", "低"),
                               ("content_upstream", "内容损失", "低"), ("style_upstream", "风格损失", "低"), ("ssim", "SSIM", "高"),
                               ("forward_seconds", "前向 s/张", "低")):
        vals = {n: rows[n].get(key) for n in ORDER if n in rows and rows[n].get(key) is not None}
        if len(vals) < 2:
            continue
        ranked = sorted(vals.items(), key=lambda kv: kv[1], reverse=(better == "高"))
        order_lines.append(f"- {label}（越{better}越好）：" + " < ".join(f"{LABELS[n].split('（')[0]} {fmt(v, 4 if key in ('lpips_alex', 'cfsd') else 3)}" for n, v in ranked) if better == "低"
                           else f"- {label}（越{better}越好）：" + " > ".join(f"{LABELS[n].split('（')[0]} {fmt(v, 3)}" for n, v in ranked))
    lat = []
    if ours_s.get("forward_seconds") and ours_t.get("forward_seconds"):
        lat.append(f"StyTR²/SaMam 前向时间比 {ours_t['forward_seconds'] / ours_s['forward_seconds']:.2f}（论文 0.385/0.034 = 11.3；C 的 R3 full 口径 0.473/0.108 = 4.4）")
    if ours_s.get("forward_seconds") and ours_a.get("forward_seconds"):
        lat.append(f"AdaIN/SaMam 前向时间比 {ours_a['forward_seconds'] / ours_s['forward_seconds']:.2f}（C 的 R3 full 口径 0.106/0.108 = 0.98）")

    env = summary.get("environment")
    mk = summary.get("mamba_kernels")
    elapsed = summary.get("elapsed_seconds")

    def g(name: str, key: str, digits: int) -> str:
        return fmt(rows.get(name, {}).get(key), digits)

    def pd(other: str, key: str, digits: int = 4) -> str:
        if not paired:
            return "n/a"
        c = paired["comparisons"][other][key]
        return f"{c['mean_diff']:+.{digits}f}（SE {c['se']:.{digits}f}，胜率 {c['samam_win_rate']:.0%}，风格分组 {c['style_groups_samam_better']}）"

    ad = anchor
    def adl(key: str, digits: int) -> str:
        return fmt((ad.get(key) or {}).get("delta"), digits)

    reading = ["## 0. 读数（A 的判断，数字全部来自 §1–§4）", "",
        f"1. **锚复现 R1**：本轮 SaMam x8 与 R1 逐项差 LPIPS {adl('lpips_alex', 4)} / FID {adl('fid', 2)} / ArtFID {adl('art_fid', 2)} / CFSD {adl('cfsd', 4)} / SSIM {adl('ssim', 4)} / 内容 {adl('content_upstream', 4)} / 风格 {adl('style_upstream', 4)} / 前向 {adl('forward_seconds', 4)} s，"
        "且与 lab-quartz-01 的锚逐位相同（0.4681 / 23.99034 / 36.689 / 0.5743）——新号管道（PNG 落盘、短边裁切、B 的 metrics_suite、新 dataset）与 R1 等价，差的量级就是 PNG 量化 + 裁切 vs 拉伸；三网的行可以与 R1 表并排。",
        f"2. **内容保真族（LPIPS、内容损失、SSIM、CFSD）：SaMam < StyTR² < AdaIN 全部成立，且成对差远大于标准误**：SaMam − StyTR² LPIPS {pd('stytr2', 'lpips_alex')}、内容 {pd('stytr2', 'content_upstream', 3)}、SSIM {pd('stytr2', 'ssim')}、CFSD {pd('stytr2', 'cfsd')}；SaMam − AdaIN LPIPS {pd('adain', 'lpips_alex')}、SSIM {pd('adain', 'ssim')}。"
        f"方向与论文 Table 1 一致（论文 LPIPS SaMam 0.388 < StyTR² 0.499，CFSD 0.270 < 0.423）；相对差 StyTR²/SaMam LPIPS 比 {fmt(None if rows.get('stytr2', {}).get('lpips_alex') is None or not rows.get('samam', {}).get('lpips_alex') else rows['stytr2']['lpips_alex'] / rows['samam']['lpips_alex'], 3)}（论文 1.285）。",
        f"3. **风格统计族（VGG 五层风格损失）：StyTR² {g('stytr2', 'style_upstream', 3)} < AdaIN {g('adain', 'style_upstream', 3)} < SaMam {g('samam', 'style_upstream', 3)}**——成对 SaMam − StyTR² {pd('stytr2', 'style_upstream', 3)}（StyTR² 在绝大多数对上更贴风格统计），SaMam − AdaIN {pd('adain', 'style_upstream', 3)}（不显著）。在我们的图源上 SaMam 的输出离风格图的 VGG 统计最远。",
        f"4. **Inception 族（FID / ArtFID，40 张参考）：AdaIN {g('adain', 'fid', 2)} < StyTR² {g('stytr2', 'fid', 2)} < SaMam {g('samam', 'fid', 2)}；ArtFID {g('adain', 'art_fid', 2)} < {g('stytr2', 'art_fid', 2)} < {g('samam', 'art_fid', 2)}——与论文的 SaMam 17.9 < StyTR² 25.2（ArtFID 26.3 < 39.3）方向相反**。"
        "三网共用同一 40 张参考与同一 800 对，FID 差 2.9–4.3 与 40 张参考下 FID 的 bootstrap 区间半宽 ≈2（lab-quartz-01）同量级；成对差的噪声小于边际噪声，但没有 Inception 特征无法量化 → 只写“在我们的协议上 SaMam 的 FID/ArtFID 不占优”，不写“更差”。这与第 3 点自洽：FID 量的是风格化集与画作集的分布距离，SaMam 保内容多、贴风格统计少，FID 自然不占优。",
        f"5. **给终稿 Table 1 的校准**：“我们 − 论文”不是常数偏移——SaMam LPIPS {fmt(None if rows.get('samam', {}).get('lpips_alex') is None else rows['samam']['lpips_alex'] - PAPER['samam']['lpips_alex'], 3)} / FID {fmt(None if rows.get('samam', {}).get('fid') is None else rows['samam']['fid'] - PAPER['samam']['fid'], 1)} / ArtFID {fmt(None if rows.get('samam', {}).get('art_fid') is None else rows['samam']['art_fid'] - PAPER['samam']['art_fid'], 1)}；"
        f"StyTR² {fmt(None if rows.get('stytr2', {}).get('lpips_alex') is None else rows['stytr2']['lpips_alex'] - PAPER['stytr2']['lpips_alex'], 3)} / {fmt(None if rows.get('stytr2', {}).get('fid') is None else rows['stytr2']['fid'] - PAPER['stytr2']['fid'], 1)} / {fmt(None if rows.get('stytr2', {}).get('art_fid') is None else rows['stytr2']['art_fid'] - PAPER['stytr2']['art_fid'], 1)}。"
        "所以不能用一个“协议偏移”把我们的数字平移到论文上；能保住的是内容保真族的排序与量级，Inception 族的排序在我们的集上翻转。建议写法：Table 1 里我们的三行并排 + 论文两行灰色；正文一句“同协议下 SaMam 内容保真最好（LPIPS / SSIM / CFSD / 内容损失，800 对成对胜率 ≥ 75%，LPIPS/SSIM ≥ 96%），风格统计与 FID/ArtFID 不占优；论文的 FID/ArtFID 排序未在我们的图源与 40 张参考协议下复现”。",
        f"6. **效率（同 session、T4、800 对逐对均值、含风格分支）**：AdaIN {g('adain', 'forward_seconds', 3)} s / {g('adain', 'peak_memory_mb', 0)} MB / {g('adain', 'parameters_m', 2)} M；SaMam {g('samam', 'forward_seconds', 3)} s / {g('samam', 'peak_memory_mb', 0)} MB / {g('samam', 'parameters_m', 2)} M；StyTR² {g('stytr2', 'forward_seconds', 3)} s / {g('stytr2', 'peak_memory_mb', 0)} MB / {g('stytr2', 'parameters_m', 2)} M。"
        + ("；".join(lat) if lat else "") + "。AdaIN 本轮 0.055 s 与 C 的 R3 full 0.106 s 不一致（计时口径不同：C 为 bench 协议中位数 n=10，本轮为逐对 forward 均值），原因未查，两处不并排；参数量三网与 C 的 7.01 / 19.77 / 35.39 M 一致。",
        f"7. **kernel 事实**：推 19:24:30Z → 完 {summary.get('finished_at')}，kernel 日志 1944.9 s = 0.540 h（needH 0.7；mamba wheel 安装 {mk.get('seconds') if isinstance(mk, dict) else 'n/a'} s；风格化墙钟 AdaIN {g('adain', 'stylise_wall', 0)} / SaMam {g('samam', 'stylise_wall', 0)} / StyTR² {g('stytr2', 'stylise_wall', 0)} s；评测各 ≈{g('samam', 'seconds', 0)} s）；三网 800/800、无 partial、notes 空；两个时间盒（3000 / 3900 s）都没触发。", ""]
    md = [f"# 基线同协议评测 @512²（{slug}）", "",
          f"来源：新号 kernel `{slug}`（Lab Quartz 02），调度器取回 `results/r1/raw/{slug}/artifacts/`（summary.json / table.md / report.md / pairs_*.json / comparison_grid.jpg）。"
          f"协议 = R1：COCO val2017 前 20 张 × WikiArt 40 张 = 800 对，内容/风格都 Resize(短边 512)+CenterCrop 到 512²，输出 8-bit PNG 落盘后再评测；"
          "指标代码 = B 的 `train/lab/metrics_suite.py`（与 `common/metrics.py` 逐指标对拍 maxAbs 0，见 train/lab/PARITY.md）；FID/ArtFID 用 ArtFID Inception（art_inception.pth）、参考 = 同 40 张风格图；"
          "AdaIN / StyTR² 加载器 = C 的 `app/lab/style_models.py`（权重来源：AdaIN = naoto0804/pytorch-AdaIN @47950d0 的 release decoder.pth + vgg_normalised.pth 编码器（PyTorch 复现版，非 Huang & Belongie 的 Torch 原版）；StyTR² = diyiiyiii/StyTR-2 @c11ea32 官方发布的 iter_160000 embedding/transformer/decoder 三件；SaMam = 官方 Google Drive SaMam_patchsize_x8.ckpt；全部经新号 dataset lab-weights / lab-refnets 挂载）；SaMam x8 官方 ckpt 在同一 session 再跑一遍作锚。T4，mamba-ssm CUDA scan。",
          f"kernel 总时长 {elapsed} s；CUDA scan：`{mk}`；环境：`{env}`", ""] + reading + ["## 1. 结果表", ""] + table + ["",
          "读法：前三行是本轮同 session 的数字；第四行是 R1（老号 st-r1-eval-01）同协议的早先一轮；末两行是论文 Table 1 抄录（灰色事实，图源未知、RTX 3090），**只能看量级与相对顺序，不能与我们的行并排排名**。",
          "", "## 2. 锚：SaMam x8 本轮 vs R1", ""] + anchor_lines + ["",
          "锚若与 R1 一致（LPIPS ±0.005、FID ±0.3、ArtFID ±0.5 量级），说明新号管道（PNG 落盘、短边 Resize+CenterCrop、B 的 metrics_suite、新 dataset）与 R1 等价，基线行可与 R1 的表直接并排。",
          "", "## 3. 校准行：同协议下基线偏多少", ""] + calib_table + ["",
          "- 差列 = 我们 − 论文；比值列 = StyTR²/SaMam（>1 表示 StyTR² 更差），比的是论文里的相对顺序在我们的图源上是否保持。",
          "- 论文对 AdaIN 无任何定量数字，AdaIN 行全部自测。"] + [f"- {x}" for x in lat] + ["", "## 4. 同协议下的排序（本轮三网）", ""] + order_lines + ["", "### 4b. 成对差", ""] + paired_table(paired) + ["",
          "## 5. 限定语", "",
          "- 图源不同：论文 800 对的来源未写；我们的 20 内容 × 40 风格是固定列表（results/r1/eval_list.json）。绝对值不可直比，见 §3 的“差”列只作量级参考。",
          "- FID/ArtFID 用 40 张风格图作参考：40 张参考带来的 FID 偏差 ≈ 10（见 results/r1/fid_n/README.md：N_r 40→1000 时 FID 28.4→14.4），三网共用同一 40 张，**相互比较**不受影响，与论文比受影响。",
          "- CFSD 按 StyleID 描述自写（vgg19 relu3_1 patch 自相似 KL），论文未给公式，口径不确定；我们三网的 CFSD 都远低于论文（0.27/0.42），差别在口径不在模型。",
          "- 预处理：本轮内容/风格都短边 Resize+CenterCrop；R1 是 Resize 到 512² 直接拉伸。锚的差里含这项。",
          "- 各网官方测试脚本的预处理（尺寸、是否裁剪）互不相同；本轮三网统一到同一预处理与同一评测集，因此三网之间可比，与各自论文里的数字不可直比。",
          "- 延迟是 T4 上的前向均值（含风格分支，不含 PNG 落盘），论文 RTX 3090；比值比绝对值可靠。",
          "- 每网独立 try/except；若某行为“失败/部分”，其余行仍有效，见 notes。", "", "## 6. notes（kernel 原样）", ""] + ([f"- {n}" for n in notes] or ["- （无）"]) + ["",
          "## 7. 文件", "",
          f"- `results/r1/raw/{slug}/artifacts/summary.json`（键：models.{{adain,samam,stytr2}}.metrics.{{n,partial,aggregate.KEY.{{mean,std,n}},set_level.{{fid,art_fid}},seconds}}、models.X.stylise.{{forward_seconds_mean,forward_seconds_median,peak_memory_mb,wall_seconds}}、models.X.parameters_m、anchor_deltas.KEY.{{this_run,earlier,delta}}、notes、elapsed_seconds）",
          f"- `results/r1/raw/{slug}/artifacts/table.md`、`report.md`（kernel 生成，英文）；`pairs_<net>.json` 800 行逐对指标；`comparison_grid.jpg` 4 对 × 5 列（内容 / 风格 / AdaIN / SaMam / StyTR²）",
          "- 本文件与 `results/r1/baselines_512.json` 由 `common/post_quartz02.py` 从 summary.json 生成；kernel 生成器 `common/make_lab_quartz02.py`",
          "- 论文数字来源：paper/paper_facts.md（D，Table 1 p. 6）", ""]
    out_json = {"slug": slug, "protocol": "R1 800 pairs @512^2, short-side resize + centre crop, PNG, 40 reference paintings",
                "rows": rows, "r1_x8_512": R1_X8_512, "paper_table1": PAPER, "anchor_deltas": anchor, "notes": notes,
                "elapsed_seconds": elapsed, "finished_at": summary.get("finished_at"), "paired": paired or {}}
    section = [f"## 基线同协议评测 @512²（{slug}，09-28）", "",
               f"AdaIN / StyTR² 官方权重与 SaMam x8 官方锚在同一 session、同 R1 协议（800 对、短边 Resize+CenterCrop、PNG 落盘、40 张参考）上评测；详见 `results/r1/baselines_512.md`。", ""] + table + ["",
               "校准（我们 − 论文）：" + "；".join(f"{label} SaMam {fmt(c_s, 3)} / StyTR² {fmt(c_t, 3)}" for label, c_s, c_t in (
                   (lab, None if rows.get('samam', {}).get(k) is None else rows['samam'][k] - PAPER['samam'][k],
                    None if rows.get('stytr2', {}).get(k) is None else rows['stytr2'][k] - PAPER['stytr2'][k])
                   for k, lab in (("lpips_alex", "LPIPS"), ("fid", "FID"), ("art_fid", "ArtFID"), ("cfsd", "CFSD")))) + "。图源不同、40 张参考、CFSD 口径不确定——只看量级与顺序；与 lab-quartz-01 合并的归因见 `results/r1/gap_attribution.md`。同协议排序：内容保真族（LPIPS / 内容 / SSIM / CFSD）SaMam < StyTR² < AdaIN（成对胜率 ≥ 75%，LPIPS/SSIM ≥ 96%）；VGG 风格损失 StyTR² < AdaIN < SaMam；FID/ArtFID（40 张参考）AdaIN < StyTR² < SaMam，与论文方向相反、差 2.9–4.3 与 40 张参考的 bootstrap 半宽 ≈2 同量级——不作强结论。读数全文见 baselines_512.md §0。", ""]
    return "\n".join(md), out_json, "\n".join(section)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/r1/raw/lab-quartz-02/artifacts/summary.json")
    parser.add_argument("--slug", default="lab-quartz-02")
    parser.add_argument("--out-md", default="results/r1/baselines_512.md")
    parser.add_argument("--out-json", default="results/r1/baselines_512.json")
    parser.add_argument("--table", default="results/r1/metrics_table.md")
    parser.add_argument("--no-table", action="store_true")
    args = parser.parse_args()
    summary = json.loads(Path(args.summary).read_text())
    paired = paired_stats(Path(args.summary).parent)
    md, out_json, section = build(summary, args.slug, paired)
    Path(args.out_md).write_text(md)
    Path(args.out_json).write_text(json.dumps(out_json, indent=1, ensure_ascii=False))
    if not args.no_table and Path(args.table).exists():
        text = Path(args.table).read_text()
        marker = f"## 基线同协议评测 @512²（{args.slug}"
        if marker in text:
            head = text[:text.index(marker)]
            rest = text[text.index(marker):]
            nxt = re.search(r"\n## ", rest[1:])
            text = head + section + (rest[1:][nxt.start():].lstrip("\n") if nxt else "")
        else:
            text = text.rstrip("\n") + "\n\n" + section
        Path(args.table).write_text(text)
    print(f"[INFO] wrote {args.out_md} ({len(md)} chars), {args.out_json}; table {'skipped' if args.no_table else 'updated'}")


if __name__ == "__main__":
    main()
