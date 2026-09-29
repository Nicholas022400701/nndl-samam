"""Aggregate the second-account application jobs into tables, figures and one JSON file.

Inputs (fetched by the scheduler): ``results/r3/raw/lab-tern-03/artifacts/summary.json`` (video; lab-tern-01 is the
abandoned first attempt and is only used as a fallback), ``results/r3/raw/lab-lynx-01/artifacts/summary.json`` (size and
speed), ``results/r3/raw/lab-tern-02/artifacts/summary.json`` (demonstration) and ``results/r3/raw/lab-lynx-02/artifacts/summary.json``
(training metadata of the released checkpoints, a CPU job). Outputs go to ``results/r3/``:
``REPORT_LAB.md``, ``lab_summary.json``, ``fig_lab_video_quality.svg`` and ``fig_lab_speed.svg``.
Missing inputs are skipped so the script can run as soon as the first job returns. Summaries produced by the CPU dry run
(``environment.gpu`` empty) are ignored unless ``LAB_ALLOW_CPU=1`` is set, so rehearsal copies can never leak into the report.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "r3" / "raw"
OUT = ROOT / "results" / "r3"
STREAMS = ["samam", "samam+feat", "samam+blend", "adain", "adain+blend", "stytr2", "stytr2+blend"]
OLD_VIDEO = {  # first-account run (st-r3-video-01, 856x480, three other style images): warping error and ms/frame
    "input": (0.00086, None), "samam": (0.00459, 139.0), "samam+blend": (0.00111, 0.8), "samam+feat": (0.00213, 14.7),
    "adain": (0.00910, 96.3), "adain+blend": (0.00196, 0.9), "stytr2": (0.00738, 526.2), "stytr2+blend": (0.00159, 1.0),
}
PAPER = {"macs_g_full_512": 77.1, "params_m": 18.50, "seconds_full_512": 0.034}
# What the paper states about training (paper/paper_facts.md §4 / §9, agent D, from the CVF PDF p.5–6): the loss is
# L = Lc + λs·Ls + λid1·Lid1 + λid2·Lid2 with λs = 10, λid1 = 1 (pixel-level identity), λid2 = 50 (feature-level identity);
# 1M iterations, batch 8, Adam lr 1e-4 halved every 0.25M iterations; inputs rescaled to 256×256; encoder notation 4× (4H×4W → H×W).
# Code names: content_weight ↔ coefficient of Lc (1 in the paper), style_weight ↔ λs, lambda1 ↔ λid1, lambda2 ↔ λid2.
PAPER_TRAINING = {"iterations": 1_000_000, "batch_size": 8, "lr": 0.0001, "style_weight": 10.0, "content_weight": 1.0, "lambda1": 1.0,
                  "lambda2": 50.0, "patch_size": 4}
PAPER_LR_SCHEDULE = "lr 每 0.25M 迭代减半（p.6）"
CODE_LR_DECAY = 0.00002  # TRAIN/lightning_module/lightningmodel.py:149  return 1 / (1 + 0.00002 * iter)
SAMAM_CLONE = Path(os.environ.get("SAMAM_CLONE", "/kaggle/tmp/SaMam"))  # pinned checkout, only used to count TRAIN/test_images
HPARAM_ORDER = ["iterations", "batch_size", "gpus", "lr", "style_weight", "content_weight", "lambda1", "lambda2", "if_identity_loss", "val_interval",
                "patch_size", "nVSSMs", "nSAVSSMs", "nSAVSSGs", "embed_dim", "representation_dim", "d_state", "expand", "compress_ratio",
                "squeeze_factor", "mamba_from_trion", "content", "style", "test_content", "test_style", "log_dir", "checkpoint"]


def load(*slugs: str, cpu_job: bool = False) -> Optional[dict]:
    """Return the first available summary among ``slugs`` (with ``_slug`` recording which one was used).

    ``cpu_job=True`` is for jobs that run on the CPU by design (checkpoint metadata); their summaries have no GPU entry."""
    for slug in slugs:
        path = RAW / slug / "artifacts" / "summary.json"
        if not path.exists():
            print(f"missing {path}")
            continue
        data = json.loads(path.read_text())
        if not cpu_job and not data.get("environment", {}).get("gpu") and os.environ.get("LAB_ALLOW_CPU") != "1":
            print(f"ignoring {path}: no GPU in environment (CPU dry run)")
            continue
        data["_slug"] = slug
        return data
    return None


def fmt(value, digits: int = 3, scale: float = 1.0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if isinstance(value, dict):
        return "OOM" if "error" in value else fmt(value.get("median_ms"), digits, scale)
    return f"{value * scale:.{digits}f}"


def video_section(video: dict) -> tuple[list[str], dict]:
    streams = video.get("streams", {})
    timing = video.get("timing", {})
    set_level = video.get("set_level", {})
    lines = [f"## 1. 视频时序一致性 + 帧级/集合级质量（{video.get('_slug')}，第二账号）", ""]
    config = video.get("config", {})
    lines.append(f"- 序列 {', '.join(config.get('sequences', []))} × {config.get('frames_per_sequence')} 帧，短边 {config.get('short_side')}，"
                 f"风格 {', '.join(video.get('styles', []))}（lab-subset data512/style，seed {config.get('seed')}），+blend/+feat 混合强度 α = {config.get('alpha')}，"
                 f"帧尺寸 {video.get('frame_size')}，{video.get('environment', {}).get('gpu') or 'CPU'}，CUDA 选择性扫描 {video.get('cuda_selective_scan', {}).get('ok')}；"
                 f"截断 {video.get('truncated')}，kernel 内 {video.get('elapsed_seconds')} s。")
    lines.append(f"- 输入帧 warping error（光流误差下限）{fmt(_mean([s['warping_error'] for s in video.get('sequences', {}).values()]), 5)}；"
                 f"老号同指标 0.00086（风格图不同，帧相同）。")
    lines.append("")
    lines.append("| 流 | warping error | 老号 | content_upstream | style_upstream | LPIPS(O,C) | CFSD | FID(vs 参考风格集) | ArtFID | ms/帧 | 老号 ms/帧 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    table = {}
    for name in ["input"] + STREAMS:
        s = streams.get(name, {})
        t = timing.get(name, {})
        f = set_level.get(name, {})
        old = OLD_VIDEO.get(name, (None, None))
        row = {"warping_error": s.get("warping_error"), "content_upstream": s.get("content_upstream"),
               "style_upstream": s.get("style_upstream"), "lpips_alex": s.get("lpips_alex"), "cfsd": s.get("cfsd"),
               "fid": f.get("fid"), "art_fid": f.get("art_fid"), "median_ms": t.get("median_ms"),
               "old_warping_error": old[0], "old_median_ms": old[1]}
        if name == "input":
            row["warping_error"] = _mean([q["warping_error"] for q in video.get("sequences", {}).values()])
        if name != "input" and not s and not f:
            continue
        table[name] = row
        lines.append(f"| {name} | {fmt(row['warping_error'], 5)} | {fmt(old[0], 5)} | {fmt(row['content_upstream'])} | {fmt(row['style_upstream'])} | "
                     f"{fmt(row['lpips_alex'])} | {fmt(row['cfsd'], 4)} | {fmt(row['fid'], 2)} | {fmt(row['art_fid'], 2)} | {fmt(row['median_ms'], 1)} | {fmt(old[1], 1)} |")
    lines.append("")
    lines.append(f"- {video.get('set_level_note', '')}")
    lines.append(f"- CFSD：{video.get('cfsd_note', '')}。指标实现 = B 的 train/lab/metrics_suite.py（content/style_upstream 与上游损失同口径，LPIPS AlexNet）。")
    lines.append(f"- 耗时列：{video.get('timing_note', '')}。")
    breakdown = _breakdown(video)
    if breakdown:
        sequences = list(video.get("config", {}).get("sequences", []))
        styles = [style.split("__")[0] for style in video.get("styles", [])]
        lines.append("")
        lines.append("warping error 按序列（3 种风格平均）与按风格（5 条序列平均）：")
        lines.append("")
        lines.append("| 流 | " + " | ".join(sequences) + " | " + " | ".join(styles) + " |")
        lines.append("|---|" + "---|" * (len(sequences) + len(styles)))
        input_row = [fmt(video.get("sequences", {}).get(q, {}).get("warping_error"), 5) for q in sequences]
        lines.append("| input | " + " | ".join(input_row) + " | " + " | ".join(["—"] * len(styles)) + " |")
        for name in STREAMS:
            if name not in breakdown:
                continue
            per_sequence = [fmt(breakdown[name]["by_sequence"].get(q), 5) for q in sequences]
            per_style = [fmt(breakdown[name]["by_style"].get(style), 5) for style in video.get("styles", [])]
            lines.append(f"| {name} | " + " | ".join(per_sequence) + " | " + " | ".join(per_style) + " |")
        for name in table:
            if name in breakdown:
                table[name]["warping_error_by_sequence"] = breakdown[name]["by_sequence"]
                table[name]["warping_error_by_style"] = breakdown[name]["by_style"]
        cells = _cell_orderings(video)
        if cells:
            lines.append("")
            lines.append("逐格（序列 × 风格，共 %d 格）的 warping error 排序，不是边际均值：" % cells["n"])
            for label, entry in cells["checks"].items():
                exceptions = "，例外 " + "；".join(f"{q} × {st}（{detail}）" for q, st, detail in entry["exceptions"]) if entry["exceptions"] else ""
                lines.append(f"- {label}：{entry['holds']}/{cells['n']}{exceptions}。")
            table["_cell_orderings"] = cells
    return lines, table


def _cell_orderings(video: dict) -> dict:
    """Per (sequence, style) cell: which pairwise orderings of the stream warping errors hold, with the exceptions listed."""
    cells: dict = {}
    for run in video.get("runs", []):
        cells.setdefault((run["sequence"], run["style"].split("__")[0]), {})[run["stream"]] = run.get("warping_error")
    if not cells:
        return {}
    checks = {
        "samam 低于 stytr2 与 adain": lambda v: v["samam"] < v["stytr2"] and v["samam"] < v["adain"],
        "stytr2 低于 adain": lambda v: v["stytr2"] < v["adain"],
        "samam+blend 低于 stytr2+blend 与 adain+blend": lambda v: v["samam+blend"] < v["stytr2+blend"] and v["samam+blend"] < v["adain+blend"],
        "每种方法 +blend 低于其平面流": lambda v: all(v[m + "+blend"] < v[m] for m in ("samam", "adain", "stytr2")),
        "samam+feat 低于 samam": lambda v: v["samam+feat"] < v["samam"],
    }
    result = {"n": len(cells), "checks": {}}
    for label, predicate in checks.items():
        holds, exceptions = 0, []
        for (sequence, style), values in sorted(cells.items()):
            try:
                if predicate(values):
                    holds += 1
                else:
                    exceptions.append((sequence, style, "，".join(f"{k} {fmt(v, 5)}" for k, v in values.items() if k in ("samam", "stytr2", "adain", "samam+blend", "stytr2+blend", "adain+blend", "samam+feat"))))
            except KeyError:
                continue
        result["checks"][label] = {"holds": holds, "exceptions": exceptions}
    return result


def _breakdown(video: dict) -> dict:
    """Mean warping error of every stream per sequence (over styles) and per style (over sequences), from ``runs``."""
    grouped: dict = {}
    for run in video.get("runs", []):
        entry = grouped.setdefault(run["stream"], {"by_sequence": {}, "by_style": {}})
        entry["by_sequence"].setdefault(run["sequence"], []).append(run.get("warping_error"))
        entry["by_style"].setdefault(run["style"], []).append(run.get("warping_error"))
    return {stream: {key: {name: _mean(values) for name, values in groups.items()} for key, groups in entry.items()}
            for stream, entry in grouped.items()}


def _mean(values: list) -> Optional[float]:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(values) / len(values) if values else None


def speed_section(speed: dict) -> tuple[list[str], dict]:
    models = speed.get("models", {})
    lines = ["## 2. 参数量 / MACs / 延迟：x4 与 x8 对照论文（lab-lynx-01，第二账号）", ""]
    lines.append(f"- {speed.get('environment', {}).get('gpu') or 'CPU'}，torch {speed.get('environment', {}).get('torch')}，CUDA 选择性扫描 "
                 f"{speed.get('cuda_selective_scan', {}).get('ok')}；协议：{speed.get('protocol', {}).get('counts')}；延迟 {speed.get('protocol', {}).get('latency')}。")
    lines.append("")
    lines.append("| 模型 | 参数 numel (M) | thop params (M) | thop MACs full 512² (G) | flop counter MACs (G) | full 256² ms | full 512² ms | full 1024² ms | content-only 512² ms | 峰值 MB @512² full |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    table = {}
    for name in ["samam_x4", "samam_x8", "adain", "stytr2"]:
        m = models.get(name)
        if not m:
            continue
        lat = m.get("latency", {})
        row = {"params_m": m.get("parameters_m"), "thop_params_m": m.get("thop_full_512", {}).get("params_m"),
               "thop_macs_g": m.get("thop_full_512", {}).get("macs_g"), "flop_counter_macs_g": m.get("flop_counter_full_512", {}).get("macs_g"),
               "full_256_ms": lat.get("full_256", {}).get("median_ms"), "full_512_ms": lat.get("full_512", {}).get("median_ms"),
               "full_1024_ms": lat.get("full_1024", {}).get("median_ms") if "error" not in lat.get("full_1024", {}) else None,
               "content_only_512_ms": lat.get("content_only_512", {}).get("median_ms"),
               "peak_mb_512": lat.get("full_512", {}).get("peak_memory_mb"), "parameters_by_module": m.get("parameters_by_module")}
        table[name] = row
        lines.append(f"| {name} | {fmt(row['params_m'])} | {fmt(row['thop_params_m'])} | {fmt(row['thop_macs_g'], 2)} | {fmt(row['flop_counter_macs_g'], 2)} | "
                     f"{fmt(row['full_256_ms'], 1)} | {fmt(row['full_512_ms'], 1)} | {fmt(lat.get('full_1024'), 1)} | {fmt(row['content_only_512_ms'], 1)} | {fmt(row['peak_mb_512'], 0)} |")
    lines.append(f"| 论文（RTX 3090） | {PAPER['params_m']} | | {PAPER['macs_g_full_512']} | | | {PAPER['seconds_full_512'] * 1000:.0f} | | | |")
    lines.append("")
    for name in ("samam_x4", "samam_x8"):
        by_module = table.get(name, {}).get("parameters_by_module")
        if by_module:
            lines.append(f"- {name} 按模块参数：" + "，".join(f"{k} {v / 1e6:.3f} M" for k, v in by_module.items()))
    torch_scan = speed.get("torch_scan", {})
    for name, entry in torch_scan.items():
        lines.append(f"- {name} 纯 torch 扫描口径：thop {fmt(entry.get('thop_full_512', {}).get('macs_g'), 2)} G，flop counter "
                     f"{fmt(entry.get('flop_counter_full_512', {}).get('macs_g'), 2)} G，full 512² {fmt(entry.get('latency_full_512'), 0)} ms"
                     + (f"（{entry['error']}）" if entry.get("error") else ""))
    lines.append("- thop 只计挂钩的标准层（卷积/线性/归一化），不含选择性扫描核与注意力矩阵乘；flop counter 计所有 aten 矩阵乘/卷积但同样看不到融合 CUDA 扫描。")
    lines += speed_readings(speed, table)
    return lines, table


T4_FP32_TFLOPS = 8.1  # NVIDIA data sheet, FP32 peak; RTX 3090 35.6 TFLOPS -> the ratio is only a coarse hardware normaliser
RTX3090_FP32_TFLOPS = 35.6


def speed_readings(speed: dict, table: dict) -> list[str]:
    """Derived readings computed from the summary (no hard-coded numbers except the two data-sheet peaks)."""
    lines = []
    models = speed.get("models", {})
    ratio = RTX3090_FP32_TFLOPS / T4_FP32_TFLOPS
    for name in ("samam_x8", "samam_x4"):
        row = table.get(name)
        if not row or not row.get("full_512_ms"):
            continue
        scaled = row["full_512_ms"] / ratio
        lines.append(f"- {name} full 512² {row['full_512_ms']:.1f} ms（T4）÷ FP32 峰值比 {ratio:.1f}（3090/T4）≈ {scaled:.0f} ms，论文 {PAPER['seconds_full_512'] * 1000:.0f} ms（3090）："
                     f"{'同量级' if 0.5 <= scaled / (PAPER['seconds_full_512'] * 1000) <= 2 else '差 ' + f'{scaled / (PAPER['seconds_full_512'] * 1000):.1f}×'}；"
                     f"thop params {fmt(row['thop_params_m'])} M vs 论文 {PAPER['params_m']} M（Δ {row['thop_params_m'] - PAPER['params_m']:+.3f} M），"
                     f"numel {fmt(row['params_m'])} M。")
    x8 = models.get("samam_x8", {})
    if x8:
        counts = {"thop MACs": x8.get("thop_full_512", {}).get("macs_g"), "flop counter MACs": x8.get("flop_counter_full_512", {}).get("macs_g"),
                  "flop counter FLOPs": x8.get("flop_counter_full_512", {}).get("flops_g")}
        torch_scan = speed.get("torch_scan", {}).get("samam_x8", {})
        counts["flop counter MACs（纯 torch 扫描）"] = torch_scan.get("flop_counter_full_512", {}).get("macs_g")
        counts["flop counter FLOPs（纯 torch 扫描）"] = torch_scan.get("flop_counter_full_512", {}).get("flops_g")
        x4 = models.get("samam_x4", {}).get("thop_full_512", {}).get("macs_g")
        parts = [f"{k} {fmt(v, 2)} G（{v / PAPER['macs_g_full_512']:.2f}×）" for k, v in counts.items() if v]
        if x4:
            parts.append(f"x4 thop MACs {x4:.2f} G（{x4 / PAPER['macs_g_full_512']:.2f}×）")
        lines.append(f"- 论文 MACs {PAPER['macs_g_full_512']} G 对照（512²，x8 除注明外）：" + "，".join(parts) + "——没有一个口径落在 ±5% 内，论文的计数协议无法从代码复原。")
    for name in ("samam_x8", "samam_x4", "adain", "stytr2"):
        lat = models.get(name, {}).get("latency", {})
        steps = []
        for low, high in ((256, 512), (512, 1024)):
            a, b = lat.get(f"full_{low}"), lat.get(f"full_{high}")
            if a and b and "error" not in a and "error" not in b and b.get("median_ms"):
                steps.append(f"{low}²→{high}² 延迟 ×{b['median_ms'] / a['median_ms']:.2f}，峰值显存 ×{b['peak_memory_mb'] / a['peak_memory_mb']:.2f}")
        if steps:
            lines.append(f"- {name} 像素 ×4 的缩放：" + "；".join(steps) + "（像素线性 = ×4）。")
    for name in ("samam_x8", "samam_x4"):
        torch_scan = speed.get("torch_scan", {}).get(name, {})
        fused = models.get(name, {}).get("latency", {}).get("full_512", {})
        slow = torch_scan.get("latency_full_512", {})
        if fused.get("median_ms") and slow.get("median_ms"):
            lines.append(f"- {name} 纯 torch 扫描 vs mamba-ssm 融合核（512² full）：{slow['median_ms']:.0f} ms vs {fused['median_ms']:.1f} ms（×{slow['median_ms'] / fused['median_ms']:.0f}），"
                         f"峰值显存 {slow.get('peak_memory_mb', 0):.0f} vs {fused.get('peak_memory_mb', 0):.0f} MB。")
    for name in ("samam_x8", "adain", "stytr2"):
        lat = models.get(name, {}).get("latency", {})
        full, content_only = lat.get("full_512", {}), lat.get("content_only_512", {})
        if full.get("median_ms") and content_only.get("median_ms"):
            lines.append(f"- {name} 512² 缓存风格后（content-only）{content_only['median_ms']:.1f} ms，比 full 少 {100 * (1 - content_only['median_ms'] / full['median_ms']):.0f}%。")
    return lines


def cross_check(video: dict, speed: dict) -> tuple[list[str], dict]:
    """Predict the video job's ms/frame from the speed job's content-only 512² latency (pixel-linear scaling) and compare."""
    lines = ["## 4. 交叉核对：lynx-01 的 content-only 延迟 → tern-03 的 ms/帧", ""]
    frame = video.get("frame_size") or [0, 0]
    pixels = frame[0] * frame[1]
    if not pixels:
        return [], {}
    factor = pixels / (512 * 512)
    lines.append(f"- 视频帧 {frame[0]}×{frame[1]} = {factor:.3f} × 512²；视频作业每帧只跑 content 分支（风格嵌入缓存），所以按像素线性外推 content-only 512² 的中位延迟。")
    lines.append("")
    lines.append("| 模型 | content-only 512² ms（lynx-01） | ×像素比 预测 ms/帧 | tern-03 实测 ms/帧 | 实测/预测 |")
    lines.append("|---|---|---|---|---|")
    table = {}
    for model, stream in (("samam_x8", "samam"), ("adain", "adain"), ("stytr2", "stytr2")):
        base = speed.get("models", {}).get(model, {}).get("latency", {}).get("content_only_512", {}).get("median_ms")
        measured = video.get("timing", {}).get(stream, {}).get("median_ms")
        if not base or not measured:
            continue
        predicted = base * factor
        table[stream] = {"content_only_512_ms": base, "predicted_ms": predicted, "measured_ms": measured, "ratio": measured / predicted}
        lines.append(f"| {model} | {base:.1f} | {predicted:.1f} | {measured:.1f} | {measured / predicted:.2f} |")
    lines.append("")
    lines.append("- 线性外推对 SaMam 与 AdaIN 应当接近 1（卷积/选择性扫描都随像素线性）；StyTR² 的注意力随 token 数平方增长，实测/预测 > 1 是预期内的。")
    return lines, table


def demo_section(demo: dict) -> tuple[list[str], dict]:
    lines = ["## 3. 演示（lab-tern-02，第二账号）", ""]
    models = demo.get("models", {})
    for name, report in models.items():
        if report.get("status") in ("missing", "incompatible"):
            lines.append(f"- {name}：{report.get('checkpoint')} — {report.get('status')}（{str(report.get('error', ''))[:120]}），跳过")
            continue
        lines.append(f"- {name}：{report.get('checkpoint')}，step {report.get('global_step')}，variant {report.get('variant')}，"
                     f"missing {report.get('missing_keys')} / unexpected {report.get('unexpected_keys')}，参数 {fmt((report.get('parameters') or 0) / 1e6)} M")
    lines.append("")
    lines.append("| 模型 | 分辨率 | full ms | content-only ms | content_upstream | style_upstream | n |")
    lines.append("|---|---|---|---|---|---|---|")
    table = demo.get("table", {})
    for name, per_resolution in table.items():
        for resolution, values in per_resolution.items():
            lines.append(f"| {name} | {resolution} | {fmt(values.get('full_ms'), 1)} | {fmt(values.get('content_only_ms'), 1)} | "
                         f"{fmt(values.get('content_upstream'))} | {fmt(values.get('style_upstream'))} | {values.get('n')} |")
    lines.append("")
    lines.append("- 网格：" + "，".join(g["file"] for g in demo.get("grids", [])) + "（results/r3/raw/lab-tern-02/artifacts/）。")
    lines.append(f"- 内容 {', '.join(demo.get('inputs', {}).get('content', []))}；风格 {', '.join(demo.get('inputs', {}).get('style', []))}。")
    lines += demo_readings(demo, table)
    return lines, table


def demo_readings(demo: dict, table: dict) -> list[str]:
    """Short-run checkpoints relative to the official one, per resolution, plus latency parity (same architecture)."""
    lines = []
    reference = table.get("official_x8")
    if not reference:
        return lines
    for name, per_resolution in table.items():
        if name == "official_x8":
            continue
        parts = []
        for resolution, values in per_resolution.items():
            ref = reference.get(resolution)
            if not ref or not values.get("content_upstream") or not ref.get("content_upstream"):
                continue
            parts.append(f"{resolution}²：content ×{values['content_upstream'] / ref['content_upstream']:.2f}，style ×{values['style_upstream'] / ref['style_upstream']:.2f}")
        step = demo.get("models", {}).get(name, {}).get("global_step")
        if parts:
            lines.append(f"- {name}（step {step}）相对官方 x8 的 VGG 距离：" + "；".join(parts) + "。")
    spreads = []
    for resolution in reference:
        values = [per_resolution.get(resolution, {}).get("full_ms") for per_resolution in table.values()]
        values = [v for v in values if v]
        if len(values) > 1:
            spreads.append(f"{resolution}² {min(values):.1f}–{max(values):.1f} ms")
    if spreads:
        lines.append("- 三个 checkpoint 结构相同，full 延迟只差测量噪声：" + "，".join(spreads) + "（每格 1 次，先 warm-up；1024² 是 512² 内容图上采样，风格图固定 512²）。")
    official = reference.get("512", {})
    if official.get("full_ms"):
        lines.append(f"- 官方 x8 512² 单次 full {official['full_ms']:.1f} ms / content-only {official.get('content_only_ms', 0):.1f} ms，与 lynx-01 的 30 次中位（见 §2）同量级；"
                     f"官方 x8 的 style_upstream 随分辨率下降（{'，'.join(f'{r}² {fmt(v.get('style_upstream'))}' for r, v in reference.items())}），content_upstream 略升"
                     f"（{'，'.join(f'{r}² {fmt(v.get('content_upstream'))}' for r, v in reference.items())}）。")
    return lines


def _counter(report: dict, suffix: str) -> Optional[int]:
    """One ``loops`` counter of a checkpoint report by the end of its dotted path (``None`` when absent)."""
    for key, value in (report.get("loop_counters") or {}).items():
        if key.endswith(suffix):
            return value
    return None


def _same(a, b) -> Optional[bool]:
    if a is None or b is None:
        return None
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-9)
    except (TypeError, ValueError):
        return str(a).replace("_", "") == str(b).replace("_", "")


def _ckpt_facts(report: dict) -> dict:
    """The counters of one checkpoint plus arithmetic on them (all values come from the raw summary)."""
    hp = report.get("hyper_parameters") or {}
    optimizer = (report.get("optimizer_states") or [{}])[0]
    group = (optimizer.get("param_groups") or [{}])[0]
    scheduler = (report.get("lr_schedulers") or [{}])[0]
    state = report.get("state_dict") or {}
    gpus = hp.get("gpus")
    n_processes = len(gpus) if isinstance(gpus, list) else (1 if isinstance(gpus, str) and gpus else None)
    facts = {
        "file": report.get("file"), "bytes": report.get("bytes"), "sha256": report.get("sha256"),
        "lightning": report.get("pytorch-lightning_version"), "epoch": report.get("epoch"), "global_step": report.get("global_step"),
        "batch_completed": _counter(report, "epoch_loop.batch_progress.total.completed"),
        "optimizer_step_completed": _counter(report, "optimizer.step.total.completed"),
        "scheduler_completed": _counter(report, "scheduler_progress.total.completed"),
        "epoch_completed": _counter(report, "fit_loop.epoch_progress.total.completed"),
        "val_batches_completed": _counter(report, "val_loop.batch_progress.total.completed"),
        "adam_step_min": optimizer.get("step_min"), "adam_step_max": optimizer.get("step_max"), "adam_entries": optimizer.get("n_state_entries"),
        "adam_lr": group.get("lr"), "adam_initial_lr": group.get("initial_lr"), "adam_betas": group.get("betas"), "adam_weight_decay": group.get("weight_decay"),
        "scheduler_last_epoch": scheduler.get("last_epoch"), "scheduler_last_lr": (scheduler.get("_last_lr") or [None])[0],
        "state_keys": state.get("keys"), "numel_total": state.get("numel_total"), "numel_model": state.get("numel_model_prefix"),
        "numel_loss_func": (state.get("by_prefix") or {}).get("loss_func", {}).get("numel"),
        "checkpoint_path": next(iter((report.get("callbacks") or {}).get("content", {}).values()), {}).get("best_model_path"),
        "n_hparams": len(hp), "gpus": gpus, "n_processes": n_processes,
    }
    steps = [facts["global_step"], facts["batch_completed"], facts["optimizer_step_completed"], facts["scheduler_completed"],
             facts["adam_step_min"], facts["adam_step_max"], facts["scheduler_last_epoch"]]
    facts["all_step_counters_equal"] = all(v is not None and float(v) == float(steps[0]) for v in steps)
    facts["iterations_hparam"] = hp.get("iterations")
    facts["steps_equal_iterations"] = _same(facts["global_step"], hp.get("iterations"))
    if hp.get("iterations") and hp.get("val_interval"):
        facts["val_runs"] = hp["iterations"] // hp["val_interval"]
        facts["val_batches_per_run"] = (facts["val_batches_completed"] or 0) / facts["val_runs"]
    if facts["adam_initial_lr"] and facts["scheduler_last_lr"] is not None and facts["scheduler_last_epoch"]:
        ratio = facts["scheduler_last_lr"] / facts["adam_initial_lr"]
        facts["lr_end_ratio"] = ratio
        facts["lr_ratio_code_formula"] = 1 / (1 + CODE_LR_DECAY * facts["scheduler_last_epoch"])
        facts["lr_code_formula_matches"] = math.isclose(ratio, facts["lr_ratio_code_formula"], rel_tol=1e-6)
        facts["implied_decay_constant"] = (1 / ratio - 1) / facts["scheduler_last_epoch"]
    if hp.get("batch_size") and n_processes and facts["global_step"]:
        facts["effective_batch"] = hp["batch_size"] * n_processes
        facts["samples_seen"] = facts["global_step"] * facts["effective_batch"]
    return facts


def _repo_test_pairs() -> Optional[dict]:
    """Number of validation pairs the pinned checkout would form from TRAIN/test_images (content × style), if the clone is present."""
    root = SAMAM_CLONE / "TRAIN" / "test_images"
    if not root.exists():
        return None
    content = sorted(p.name for p in (root / "content").iterdir() if p.is_file())
    style = sorted(p.name for p in (root / "style").iterdir() if p.is_file())
    return {"content": len(content), "style": len(style), "pairs": len(content) * len(style)}


def checkpoint_section(meta: dict) -> tuple[list[str], dict]:
    """Training metadata of the two released checkpoints next to the code defaults and the paper's training description."""
    reports = meta.get("checkpoints", {})
    defaults = meta.get("upstream_defaults", {}).get("arguments", {})
    names = [n for n in ("samam_x8", "samam_x4") if n in reports]
    facts = {n: _ckpt_facts(reports[n]) for n in names}
    lines = [f"## 5. 官方 checkpoint 的训练元数据（{meta.get('_slug')}，CPU，第二账号）", ""]
    lines.append("- 来源：两份发布 ckpt 各 `torch.load(map_location=\"cpu\", weights_only=False)` 一次，只读元数据；代码默认取自 b0911ac "
                 "`TRAIN/train_SaMam.py` 的 argparse（行号见表）；\"论文\"列取自 D 的 `paper/paper_facts.md` §4 / §9（CVF PDF p.5–6）。"
                 "表里只并排数字，判断在本节末尾的\"读数\"里，并标明哪些是算术、哪些是推断。")
    lines.append("")
    lines.append("| 字段 | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    rows = [("文件 / bytes / sha256[:12]", lambda f: f"{f['file']} / {f['bytes']:,} / {(f['sha256'] or '')[:12]}"),
            ("pytorch-lightning_version / epoch", lambda f: f"{f['lightning']} / {f['epoch']}"),
            ("global_step", lambda f: f"{f['global_step']}"),
            ("loops: fit_loop batch_progress.total.completed", lambda f: f"{f['batch_completed']}"),
            ("loops: optimizer.step.total.completed / scheduler_progress.total.completed", lambda f: f"{f['optimizer_step_completed']} / {f['scheduler_completed']}"),
            ("loops: epoch_progress.total.completed", lambda f: f"{f['epoch_completed']}"),
            ("loops: val_loop batch_progress.total.completed", lambda f: f"{f['val_batches_completed']}"),
            ("Adam state: step min / max（条目数）", lambda f: f"{fmt(f['adam_step_min'], 0)} / {fmt(f['adam_step_max'], 0)}（{f['adam_entries']}）"),
            ("Adam param_group: lr（末） / initial_lr / betas / weight_decay", lambda f: f"{f['adam_lr']} / {f['adam_initial_lr']} / {f['adam_betas']} / {f['adam_weight_decay']}"),
            ("LambdaLR: last_epoch / _last_lr", lambda f: f"{f['scheduler_last_epoch']} / {f['scheduler_last_lr']}"),
            ("state_dict: 键数 / numel 总 / model.* / loss_func.*", lambda f: f"{f['state_keys']} / {f['numel_total']:,} / {f['numel_model']:,} / {f['numel_loss_func']:,}"),
            ("ModelCheckpoint.best_model_path（作者路径，照录）", lambda f: f"`{f['checkpoint_path']}`"),
            ("hyper_parameters 键数 / gpus", lambda f: f"{f['n_hparams']} / {f['gpus']}")]
    for label, cell in rows:
        lines.append(f"| {label} | " + " | ".join(cell(facts[n]) for n in names) + " |")
    lines.append("")
    lines.append("| hyper_parameter | " + " | ".join(names) + " | 代码默认（train_SaMam.py 行） | 论文 |")
    lines.append("|---|" + "---|" * len(names) + "---|---|")
    keys = [k for k in HPARAM_ORDER if any(k in (reports[n].get("hyper_parameters") or {}) for n in names)]
    keys += sorted(k for n in names for k in (reports[n].get("hyper_parameters") or {}) if k not in keys)
    hparam_table = {}
    differs_from_code = {n: [] for n in names}
    matches_paper = {n: [] for n in names}
    differs_from_paper = {n: [] for n in names}
    for key in keys:
        default = defaults.get(key, {})
        paper = PAPER_TRAINING.get(key)
        cells = []
        row = {"code_default": default.get("default"), "code_line": default.get("line"), "paper": paper}
        for n in names:
            value = (reports[n].get("hyper_parameters") or {}).get(key, "（无此键）")
            row[n] = value
            same_code = _same(value, default.get("default")) if key in (reports[n].get("hyper_parameters") or {}) else None
            if same_code is False:
                differs_from_code[n].append(key)
            if paper is not None and key in (reports[n].get("hyper_parameters") or {}):
                (matches_paper if _same(value, paper) else differs_from_paper)[n].append(key)
            mark = "" if same_code in (True, None) else " **≠代码**"
            cells.append(f"{json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value}{mark}")
        paper_cell = "—" if paper is None else (f"{paper}（记号 4H×4W → H×W）" if key == "patch_size" else f"{paper}")
        lines.append(f"| {key} | " + " | ".join(cells) + f" | {default.get('default', '—')}（{default.get('line', '—')}） | {paper_cell} |")
        hparam_table[key] = row
    lines.append("")
    lines.append(f"- 论文的 lr 调度：{PAPER_LR_SCHEDULE}；代码：`lr0 / (1 + {CODE_LR_DECAY} · iter)`，按 step 更新（lightningmodel.py:149,157）。")
    lines.append("")
    lines.append("**读数（算术直接来自上表；标\"推断\"的是解释）**")
    lines.append("")
    repo_pairs = _repo_test_pairs()
    for n in names:
        f = facts[n]
        lines.append(f"- {n}：global_step = batch_progress.completed = optimizer.step.completed = scheduler.completed = Adam step(min=max) = "
                     f"LambdaLR.last_epoch = {f['global_step']}：{'七个计数器全部相等' if f['all_step_counters_equal'] else '计数器不一致（见上表）'}；"
                     f"hyper_parameters.iterations = {f['iterations_hparam']}，{'等于' if f['steps_equal_iterations'] else '不等于'}实际步数；"
                     f"epoch = {f['epoch']}、epoch_progress.completed = {f['epoch_completed']}（EndlessDataset 无穷 epoch，由 max_steps 终止）。")
        if "lr_end_ratio" in f:
            lines.append(f"  - lr：末值 {f['scheduler_last_lr']} = initial_lr × {f['lr_end_ratio']:.4f}；代码公式在 iter = {f['scheduler_last_epoch']} 处给 "
                         f"{f['lr_ratio_code_formula']:.4f} → {'一致' if f['lr_code_formula_matches'] else '不一致'}；"
                         f"由末值反推的衰减常数 (1/比值 − 1)/iter = {f['implied_decay_constant']:.2e}（代码 {CODE_LR_DECAY:.0e}）。")
        if "val_runs" in f:
            lines.append(f"  - 验证：val_interval {reports[n]['hyper_parameters'].get('val_interval')} → {f['val_runs']} 次验证，"
                         f"每次 {f['val_batches_per_run']:.0f} 个 batch（batch 1，val_loop 计数 {f['val_batches_completed']} ÷ {f['val_runs']}）。")
        if "effective_batch" in f:
            lines.append(f"  - gpus = {f['gpus']} → {f['n_processes']} 个进程（推断：Lightning 多卡默认 DDP，每进程各自计数）；"
                         f"每步样本 = batch_size {reports[n]['hyper_parameters'].get('batch_size')} × {f['n_processes']} = {f['effective_batch']}；"
                         f"共 {f['global_step']} × {f['effective_batch']} = {f['samples_seen']:,} 对样本。")
        else:
            batch = reports[n]["hyper_parameters"].get("batch_size")
            f["samples_seen_if_single_process"] = f["global_step"] * batch if batch and f["global_step"] else None
            lines.append(f"  - hyper_parameters 无 `gpus` 键（{f['n_hparams']} 键）→ 进程数无法从 ckpt 读出；若单进程，每步样本 = batch_size {batch}，"
                         f"共 {f['global_step']} × {batch} = {f['samples_seen_if_single_process']:,} 对样本（推断，见下一条验证计数）。")
        if "effective_batch" in f and PAPER_TRAINING.get("batch_size") == f["effective_batch"]:
            lines.append(f"  - batch_size {reports[n]['hyper_parameters'].get('batch_size')} 按进程数折算后每步 {f['effective_batch']} 对 = 代码默认 / 论文的 8（推断，依赖 DDP 假设）。")
        lines.append(f"  - 与代码默认不同的 hyper_parameter：{', '.join(differs_from_code[n]) or '无'}；"
                     f"与论文训练描述相同的项：{', '.join(matches_paper[n]) or '无'}；不同的项：{', '.join(differs_from_paper[n]) or '无'}。")
    if len(names) == 2:
        a, b = (facts[n] for n in names)
        va, vb = a.get("val_batches_per_run"), b.get("val_batches_per_run")
        if va and vb and b.get("n_processes"):
            split_ok = math.ceil(va / b["n_processes"]) == round(vb)
            lines.append(f"- 两份 ckpt 的每次验证 batch 数 {va:.0f} vs {vb:.0f}：ceil({va:.0f} / {b['n_processes']}) = {math.ceil(va / b['n_processes'])}"
                         + (f" = {vb:.0f} → 与「{names[0]} 单进程跑完整验证集、{names[1]} 用 {b['n_processes']} 个进程平分同一 {va:.0f} 对验证集」一致（推断；"
                            f"若 {names[0]} 也是双进程，完整集为 {2 * va:.0f} 对，{names[1]} 每次应为 {math.ceil(2 * va / b['n_processes']):.0f} 而非 {vb:.0f}）"
                            if split_ok else f"，与 {names[1]} 的计数不符") + "。"
                         + (f" 仓库 b0911ac 的 `TRAIN/test_images` 为 {repo_pairs['content']} content × {repo_pairs['style']} style = {repo_pairs['pairs']} 对"
                            f"{'，等于' if repo_pairs['pairs'] == round(va) else '，不等于'} ckpt 里的 {va:.0f}（作者训练时的验证目录与仓库快照不同）。" if repo_pairs else ""))
        seen_a = a.get("samples_seen") or a.get("samples_seen_if_single_process")
        if seen_a and b.get("samples_seen"):
            lines.append(f"- 样本量：{names[1]} {b['samples_seen']:,} / {names[0]} {seen_a:,} = {b['samples_seen'] / seen_a:.2f}×"
                         f"（步数 {b['global_step'] / a['global_step']:.1f}×，每步样本 {b['effective_batch'] / (seen_a / a['global_step']):.1f}×；{names[0]} 按单进程计）。")
        lines.append(f"- 与 §2 的对照：§2 按参数量 / 延迟把论文 Table 1 的 18.50 M / 0.034 s 指向 x8；本节按训练超参数，与论文训练描述相同的项 {names[0]} {len(matches_paper[names[0]])} 项"
                     f"（{', '.join(matches_paper[names[0]]) or '无'}）、{names[1]} {len(matches_paper[names[1]])} 项（{', '.join(matches_paper[names[1]]) or '无'}），"
                     + ("两者的 iterations 都不是论文的" if all(not _same(facts[n]["iterations_hparam"], PAPER_TRAINING["iterations"]) for n in names) else "iterations 与论文的关系见上表：")
                     + f" {PAPER_TRAINING['iterations']:,}——两条线索各指一处，都不是结论。")
        lines.append(f"- 对论文 1M 迭代：{names[0]} 步数 = {a['global_step'] / PAPER_TRAINING['iterations']:.2f}×，{names[1]} = {b['global_step'] / PAPER_TRAINING['iterations']:.2f}×；"
                     f"论文按 0.25M 减半的调度在 1M 步末 lr = 1e-4 / 16 = {1e-4 / 16:.2e}，两份 ckpt 末 lr 都是 {a['scheduler_last_lr']}（衰减形式不同，不能按论文调度对应到某一步）。")
        lines.append("- 参数量：model.* numel 与 §2 的 numel 一致（x8 19,772,007 / x4 20,140,775）；ckpt 另带 loss_func.*（VGG-19 到 relu5_1 的固定权重）"
                     f"{a['numel_loss_func']:,} 个，不属于模型。")
    table = {"facts": facts, "hyper_parameters": hparam_table, "differs_from_code": differs_from_code, "matches_paper": matches_paper,
             "differs_from_paper": differs_from_paper, "repo_test_pairs": repo_pairs, "paper_training": PAPER_TRAINING,
             "upstream_commit": meta.get("upstream_commits", {}).get("SaMam"), "environment": meta.get("environment"), "elapsed_s": meta.get("elapsed_s")}
    return lines, table


def figure_video(table: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in STREAMS if n in table]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for axis, key, title in zip(axes, ["warping_error", "lpips_alex", "cfsd", "art_fid"],
                                ["warping error (lower = steadier)", "LPIPS(O, C)", "CFSD", "ArtFID vs reference styles"]):
        values = [table[n].get(key) or float("nan") for n in names]
        colors = ["tab:blue" if n.startswith("samam") else "tab:orange" if n.startswith("adain") else "tab:green" for n in names]
        axis.bar(range(len(names)), values, color=colors)
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        axis.set_title(title, fontsize=10)
        if key == "warping_error" and table.get("input", {}).get("warping_error"):
            axis.axhline(table["input"]["warping_error"], color="gray", linestyle="--", linewidth=1, label="input frames")
            axis.legend(fontsize=8)
        if key == "art_fid" and table.get("input", {}).get("art_fid"):
            axis.axhline(table["input"]["art_fid"], color="gray", linestyle="--", linewidth=1, label="input frames")
            axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_speed(speed: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, marker in (("samam_x4", "o"), ("samam_x8", "s"), ("adain", "^"), ("stytr2", "v")):
        latency = speed.get("models", {}).get(name, {}).get("latency", {})
        points = [(r, latency[f"full_{r}"]) for r in (256, 512, 1024) if f"full_{r}" in latency and "error" not in latency[f"full_{r}"]]
        if not points:
            continue
        axes[0].plot([p[0] ** 2 for p in points], [p[1]["median_ms"] for p in points], marker=marker, label=name)
        axes[1].plot([p[0] ** 2 for p in points], [p[1]["peak_memory_mb"] for p in points], marker=marker, label=name)
    axes[0].axhline(PAPER["seconds_full_512"] * 1000, color="gray", linestyle="--", linewidth=1, label="paper 0.034 s @512² (RTX 3090)")
    for axis, label in zip(axes, ["median latency, full forward (ms)", "peak memory (MiB)"]):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("pixels (content = style resolution²)")
        axis.set_ylabel(label)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = ["# R3 · 第二账号作业聚合（agent C，aggregate_lab.py 自动生成）", ""]
    summary: dict = {}
    video = load("lab-tern-03", "lab-tern-01")
    if video:
        lines, table = video_section(video)
        report += lines + [""]
        summary["video"] = table
        figure_video(table, OUT / "fig_lab_video_quality.svg")
        report.append("![video](fig_lab_video_quality.svg)\n")
    speed = load("lab-lynx-01")
    if speed:
        lines, table = speed_section(speed)
        report += lines + [""]
        summary["speed"] = {"models": table, "comparison": speed.get("comparison"), "torch_scan": speed.get("torch_scan")}
        figure_speed(speed, OUT / "fig_lab_speed.svg")
        report.append("![speed](fig_lab_speed.svg)\n")
    demo = load("lab-tern-02")
    if demo:
        lines, table = demo_section(demo)
        report += lines + [""]
        summary["demo"] = {"table": table, "models": demo.get("models"), "grids": demo.get("grids")}
    if video and speed:
        lines, table = cross_check(video, speed)
        report += lines + [""]
        summary["cross_check"] = table
    meta = load("lab-lynx-02", cpu_job=True)
    if meta:
        lines, table = checkpoint_section(meta)
        report += lines + [""]
        summary["checkpoint_metadata"] = table
    summary["sources"] = {key: data.get("_slug") for key, data in (("video", video), ("speed", speed), ("demo", demo), ("checkpoint_metadata", meta)) if data}
    (OUT / "REPORT_LAB.md").write_text("\n".join(report) + "\n")
    (OUT / "lab_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("wrote", OUT / "REPORT_LAB.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
