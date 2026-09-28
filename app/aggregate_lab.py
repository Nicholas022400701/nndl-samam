"""Aggregate the second-account application jobs into tables, figures and one JSON file.

Inputs (fetched by the scheduler): ``results/r3/raw/lab-tern-01/artifacts/summary.json`` (video),
``results/r3/raw/lab-lynx-01/artifacts/summary.json`` (size and speed) and
``results/r3/raw/lab-tern-02/artifacts/summary.json`` (demonstration). Outputs go to ``results/r3/``:
``REPORT_LAB.md``, ``lab_summary.json``, ``fig_lab_video_quality.svg`` and ``fig_lab_speed.svg``.
Missing inputs are skipped so the script can run as soon as the first job returns.
"""
from __future__ import annotations

import json
import math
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


def load(slug: str) -> Optional[dict]:
    path = RAW / slug / "artifacts" / "summary.json"
    if not path.exists():
        print(f"missing {path}")
        return None
    return json.loads(path.read_text())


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
    lines = ["## 1. 视频时序一致性 + 帧级/集合级质量（lab-tern-01，第二账号）", ""]
    config = video.get("config", {})
    lines.append(f"- 序列 {', '.join(config.get('sequences', []))} × {config.get('frames_per_sequence')} 帧，短边 {config.get('short_side')}，"
                 f"风格 {', '.join(video.get('styles', []))}（lab-subset data512/style，seed {config.get('seed')}），α = {config.get('alpha')}，"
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
    return lines, table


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
    video = load("lab-tern-01")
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
    (OUT / "REPORT_LAB.md").write_text("\n".join(report) + "\n")
    (OUT / "lab_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print("wrote", OUT / "REPORT_LAB.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
