#!/usr/bin/env python3
"""Turn the lab-quartz-05 summary.json into results/r1/protocol_set_512.md / .json.

Sections: upstream-default evidence read back in the kernel, the pre-registered readings (any protocol brings the
released patch-8 weights within tolerance of the published row?), the configuration table with the style-512 rows
of lab-quartz-04 and the published row, protocol effects, qualifiers, files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PAPER_ROW = {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703}
LABELS = {"samam_x8": "SaMam x8", "samam_x4": "SaMam x4"}
PROTOCOL_LABELS = {"upstream_default": "协议 A · 上游默认（内容 512² 原图、风格短边 256 无裁剪）",
                   "content_256": "协议 B · 变体（内容也 Resize 256，输出 256²）"}
CONFIG_ORDER = ("samam_x8__upstream_default", "samam_x8__content_256", "samam_x4__upstream_default", "samam_x4__content_256")


def sfmt(value, digits: int) -> str:
    return "–" if value is None else f"{value:+.{digits}f}"


def fmt(value, digits: int) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def effect_text(effects: dict | None) -> str:
    """Rounded per-network deltas, e.g. x8 ΔLPIPS −0.0144 / ΔFID −0.82 / ΔArtFID −1.53 / ΔCFSD +0.0025."""
    if not effects:
        return "（无）"
    parts = []
    for key, d in effects.items():
        parts.append(f"{LABELS.get(key, key)} ΔLPIPS {sfmt(d.get('lpips_alex'), 4)} / ΔFID {sfmt(d.get('fid'), 2)} / ΔArtFID {sfmt(d.get('art_fid'), 2)} / ΔCFSD {sfmt(d.get('cfsd'), 4)}")
    return "；".join(parts)


def headline(entry: dict) -> dict:
    metrics = entry.get("metrics", {})
    aggregate = metrics.get("aggregate", {})
    set_level = metrics.get("set_level") or {}
    inputs = metrics.get("set_level_inputs") or {}
    mean = lambda key: aggregate[key]["mean"] if key in aggregate else None  # noqa: E731
    lpips = mean("lpips_alex")
    fid_inputs = inputs.get("fid")
    return {"lpips_alex": lpips, "fid": set_level.get("fid"), "art_fid": set_level.get("art_fid"), "cfsd": mean("cfsd"),
            "fid_inputs": fid_inputs, "art_fid_inputs": None if fid_inputs is None or lpips is None else (1 + lpips) * (1 + fid_inputs),
            "ssim": mean("ssim"), "content_upstream": mean("content_upstream"), "style_upstream": mean("style_upstream"),
            "n": metrics.get("n"), "partial": metrics.get("partial")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/r1/raw/lab-quartz-05/artifacts/summary.json")
    parser.add_argument("--styleid", default="results/r1/styleid_set_512.json", help="lab-quartz-04 digest (style-512 rows of x8 / x4)")
    parser.add_argument("--out", default="results/r1/protocol_set_512")
    args = parser.parse_args()
    s = json.load(open(args.summary))
    q04 = json.load(open(args.styleid)) if Path(args.styleid).exists() else {}
    prior = {}
    for key in ("samam_x8", "samam_x4"):
        row = (q04.get("rows") or {}).get(key) or (q04.get("networks") or {}).get(key)
        if row:
            prior[key] = row
    if not prior:
        prior = s.get("criteria_result", {}).get("prior_style_512") and {k: v.get("reference", {}) for k, v in s["criteria_result"]["prior_style_512"].items()} or {}
    protocol = s.get("protocol", {})
    upstream = protocol.get("upstream", {})
    verdict = s.get("criteria_result", {})
    configs = s.get("configurations", {})
    rows = {name: headline(entry) for name, entry in configs.items() if "metrics" in entry}
    out = {"source": args.summary, "started_at": s.get("started_at"), "finished_at": s.get("finished_at"), "elapsed_seconds": s.get("elapsed_seconds"),
           "image_source": {k: s.get("image_source", {}).get(k) for k in ("repository", "head_commit", "counts", "all_512_square", "status")},
           "upstream": {k: upstream.get(k) for k in ("repository", "pinned_commit", "head_commit", "all_verified")},
           "evidence": [{k: item.get(k) for k in ("item", "file", "lines", "verified", "claim", "text")} for item in upstream.get("items", [])],
           "protocols": protocol.get("protocols"), "rows": rows, "prior_style_512": prior, "paper_row": PAPER_ROW,
           "criteria": s.get("criteria"), "criteria_result": verdict, "notes": s.get("notes", []),
           "cuda_guard": {name: (entry.get("cuda_guard") or {}).get("device_count_after_build") for name, entry in configs.items()},
           "errors": {name: entry.get("error") or entry.get("metrics_error") for name, entry in configs.items() if entry.get("error") or entry.get("metrics_error")}}

    L = [f"# SaMam x8 / x4 × 上游默认输入协议（lab-quartz-05，StyleID 公开 20 × 40 图源）", "",
         f"来源：`{args.summary}`（{s.get('started_at')} → {s.get('finished_at')}，代码 {s.get('elapsed_seconds')} s）。图源 {out['image_source']['repository']} @ "
         f"{(out['image_source']['head_commit'] or '')[:12]}，张数 {out['image_source']['counts']}，全 512²：{'是' if out['image_source']['all_512_square'] else '否'}，"
         f"status {out['image_source']['status']}。上游 checkout {(upstream.get('head_commit') or '')[:12]}（pin {(upstream.get('pinned_commit') or '')[:7]}），"
         f"默认协议证据 kernel 内读回核对：**{'全部通过' if upstream.get('all_verified') else '有项未通过（见 §0）'}**。只跑 x8 / x4；前向 = 上游双输入 forward；"
         f"B 的 metrics_suite 同口径。", ""]
    L += ["## 0. “上游默认”证据（kernel 从 pinned checkout 读回的原文，逐项核对）", "",
          "| 项 | 文件:行 | 核对 | 结论 |", "|---|---|---|---|"]
    for item in out["evidence"]:
        lines = item.get("lines") or ["?", "?"]
        L.append(f"| {item['item']} | `{item['file']}:{lines[0]}–{lines[1]}` | {'✓' if item.get('verified') else '✗'} | {item['claim']} |")
    L.append("")
    reading = verdict.get("reading") or {}
    L += ["## 1. 预注册判据读数", "",
          f"- 问题：{(s.get('criteria') or {}).get('question')}",
          f"- 容差：{(s.get('criteria') or {}).get('tolerance')}；每协议两种 FID 参考读数（原图文件 / 网络输入 256²），任一落入即算“靠近”。",
          f"- x8 各协议是否靠近：{verdict.get('x8_close_by_protocol')}",
          f"- x4 各协议是否靠近：{verdict.get('x4_close_by_protocol')}",
          f"- **读法：{reading.get('case')}** — {reading.get('text')}（测过的 x8 协议：{reading.get('tested_x8_protocols')}）", ""]
    for name, readings in (verdict.get("readings") or {}).items():
        for which, close in readings.items():
            d = close.get("deltas", {})
            L.append(f"- {name} [{which}] − 论文行：LPIPS {sfmt(d.get('lpips_alex'), 4)} / FID {sfmt(d.get('fid'), 3)} / ArtFID {sfmt(d.get('art_fid'), 3)} / CFSD {sfmt(d.get('cfsd'), 4)}；容差内 {close.get('within_tolerance')} → close={close.get('close')}")
    for key, close in (verdict.get("prior_style_512") or {}).items():
        d = close.get("deltas", {})
        L.append(f"- {key} [quartz-04 风格 512 协议，常量] − 论文行：LPIPS {sfmt(d.get('lpips_alex'), 4)} / FID {sfmt(d.get('fid'), 3)} / ArtFID {sfmt(d.get('art_fid'), 3)} → close={close.get('close')}")
    L.append("")
    L += ["## 1b. 事后归结（A 手写，落地后填；判据读数在上，不改动）", "", "- （待填）", ""]
    L += ["## 2. 配置表（StyleID 图源，800 对）", "",
          "| 配置 | LPIPS | FID(原图) | ArtFID(原图) | FID(输入256) | ArtFID(输入256) | CFSD | SSIM | 内容 | 风格 | 前向 s | 峰值 MB | 参数 M | 输出尺寸 | n |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in CONFIG_ORDER:
        if name not in rows:
            continue
        r, e = rows[name], configs[name]
        sty = e.get("stylise", {})
        key, proto = name.split("__")
        L.append(f"| {LABELS.get(key, key)} · {PROTOCOL_LABELS.get(proto, proto)} | {fmt(r['lpips_alex'], 4)} | {fmt(r['fid'], 2)} | {fmt(r['art_fid'], 2)} | {fmt(r['fid_inputs'], 2)} | {fmt(r['art_fid_inputs'], 2)} | "
                 f"{fmt(r['cfsd'], 4)} | {fmt(r['ssim'], 3)} | {fmt(r['content_upstream'], 3)} | {fmt(r['style_upstream'], 3)} | {fmt(sty.get('forward_seconds_mean'), 3)} | "
                 f"{fmt(sty.get('peak_memory_mb'), 0)} | {fmt(e.get('parameters_m'), 3)} | {sty.get('output_size')} | {r['n']}{' (partial)' if r['partial'] else ''} |")
    for key, row in prior.items():
        L.append(f"| {LABELS.get(key, key)} · quartz-04 风格 512 协议 | {fmt(row.get('lpips_alex'), 4)} | {fmt(row.get('fid'), 2)} | {fmt(row.get('art_fid'), 2)} | – | – | {fmt(row.get('cfsd'), 4)} | "
                 f"{fmt(row.get('ssim'), 3)} | {fmt(row.get('content_upstream'), 3)} | {fmt(row.get('style_upstream'), 3)} | – | – | – | [512, 512] | 800 |")
    L.append(f"| 论文 Table 1 SaMam | {PAPER_ROW['lpips_alex']:.4f} | {PAPER_ROW['fid']:.3f} | {PAPER_ROW['art_fid']:.3f} | – | – | {PAPER_ROW['cfsd']:.4f} | – | – | – | – | – | – | – | 800 |")
    L += ["", "论文行来自 `paper/paper_facts.md` §7；quartz-04 行来自 `results/r1/styleid_set_512.json`。指标分辩率：协议 A 512、协议 B 256（内容 / 风格参考按该分辩率载入）。", ""]
    L += ["## 3. 协议效应", "",
          f"- 上游默认 − quartz-04 风格 512（同权重同图源，只换风格图尺寸 512 → 256）：{effect_text(verdict.get('protocol_effect_vs_style_512'))}",
          f"- 内容 256 − 上游默认（再把内容 / 输出 / 指标分辩率降到 256）：{effect_text(verdict.get('content_256_effect'))}", ""]
    L += ["## 4. 限定语与 notes", "",
          "- 图源同 quartz-04（jiwoogit/StyleID data/cnt + data/sty，全 512²）；论文是否用的正是这 800 张未写；论文的 FID 参考池未写，此处两种参考都报。",
          "- “上游默认”指 TEST/test_image.py 的 argparse 默认与 TEST/test_utils.py 的变换（§0 逐项）；ckpt 用 Drive 发布权重（默认路径是作者私有路径，不可得）；x4 是 --patch-size 默认 8 的变体。",
          "- 指标：B 的 metrics_suite（quartz-04 已证 LPIPS / CFSD 与 StyleID 自表逐位一致、FID +0.26）；协议 B 的 FID 由 256² 输出 Resize(512) 进 Inception。",
          f"- CUDA 守卫（建模后 device_count）：{out['cuda_guard']}。单卡 T4 单次运行。"]
    for note in out["notes"]:
        L.append(f"- note: {note}")
    for name, error in out["errors"].items():
        L.append(f"- error {name}: {error}")
    L += ["", "## 5. 文件", "",
          f"- 本文与 `{Path(args.out).name}.json` 由 `common/post_quartz05.py` 生成；raw `results/r1/raw/lab-quartz-05/artifacts/`（summary.json、table.md、report.md、pairs_KEY__PROTOCOL.json、comparison_grid.jpg）。",
          "- 生成 kernel：`common/make_lab_quartz05.py` → `common/kernels/lab-quartz-05/main.ipynb`（job 模块 protocol_eval.py）。", ""]
    Path(args.out + ".md").write_text("\n".join(L), encoding="utf-8")
    Path(args.out + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"reading {reading.get('case')} x8 {verdict.get('x8_close_by_protocol')} x4 {verdict.get('x4_close_by_protocol')}")
    for name in CONFIG_ORDER:
        if name in rows:
            r = rows[name]
            print(f"  {name}: LPIPS {fmt(r['lpips_alex'], 4)} FID {fmt(r['fid'], 2)} ArtFID {fmt(r['art_fid'], 2)} FIDin {fmt(r['fid_inputs'], 2)} CFSD {fmt(r['cfsd'], 4)} n {r['n']}")
    print(f"  effect {effect_text(verdict.get('protocol_effect_vs_style_512'))}")
    print(f"  elapsed {s.get('elapsed_seconds')} notes {out['notes']} errors {list(out['errors'])}")
    print(f"wrote {args.out}.md ({len(chr(10).join(L))} chars)")


if __name__ == "__main__":
    main()
