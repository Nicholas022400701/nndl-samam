#!/usr/bin/env python3
"""Turn the lab-quartz-03 summary.json (four-network FID reference-pool scan) into results/r1/pool_scan_512.md/.json.

Usage: python3 common/post_quartz03.py [--summary PATH] [--quartz01 PATH] [--out-dir results/r1]
Prints a short digest to stdout. All numbers come from the two summary files; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

NETWORK_ORDER = ["adain", "stytr2", "samam_x8", "samam_x4"]
LABELS = {"adain": "AdaIN", "stytr2": "StyTR²", "samam_x8": "SaMam x8", "samam_x4": "SaMam x4"}
PAIR_LABELS = {"samam_x8_before_stytr2": "SaMam x8 < StyTR²", "samam_x8_before_adain": "SaMam x8 < AdaIN",
               "samam_x4_before_samam_x8": "SaMam x4 < SaMam x8"}
FIRST = "fid_fixed_800_vs_first_references"
DISJOINT = "fid_fixed_800_vs_disjoint_references"


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def load(path: Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def reference_sizes(summary: dict) -> list[int]:
    sizes: set[int] = set()
    for entry in summary.get("networks", {}).values():
        sizes.update(int(k) for k in entry.get("by_reference_size", {}))
    return sorted(sizes)


def ranked_networks(summary: dict) -> list[str]:
    return [key for key in NETWORK_ORDER if "by_reference_size" in summary.get("networks", {}).get(key, {})]


def order_string(order: list[str] | None) -> str:
    return " < ".join(LABELS.get(k, k) for k in order) if order else "–"


def quartz01_links(q01: dict | None) -> dict[int, dict[str, float]]:
    """quartz-01 phase B points for the same pool order: fixed 800 vs first / disjoint N_r references."""
    links: dict[int, dict[str, float]] = {}
    if not q01:
        return links
    for point in q01.get("phase_b", {}).get("points", []):
        n_r = int(point["n_references"])
        links[n_r] = {FIRST: point.get(FIRST), DISJOINT: point.get(DISJOINT),
                      "growing_fid": point.get("fid"), "growing_lpips": point.get("lpips_mean")}
    return links


def build(summary: dict, q01: dict | None) -> tuple[dict, str, list[str]]:
    sizes = reference_sizes(summary)
    ranked = ranked_networks(summary)
    networks = summary.get("networks", {})
    criterion = summary.get("criterion_result") or {}
    boot = summary.get("paired_bootstrap", {})
    boot_by = boot.get("by_reference_size", {})
    links = quartz01_links(q01)
    out: dict[str, Any] = {"source": "lab-quartz-03 artifacts/summary.json", "started_at": summary.get("started_at"),
                           "finished_at": summary.get("finished_at"), "elapsed_seconds": summary.get("elapsed_seconds"),
                           "reference_sizes": sizes, "networks_ranked": ranked, "criterion": summary.get("criterion"),
                           "criterion_result": criterion, "ranking": summary.get("ranking"), "notes": summary.get("notes", []),
                           "extension": summary.get("extension"), "table": {}, "link_to_quartz01": {},
                           "paired_bootstrap": boot}
    lines: list[str] = ["# 四网 FID 参考池扫描（lab-quartz-03，512²）", "",
                        f"来源：`results/r1/raw/lab-quartz-03/artifacts/summary.json`（{summary.get('started_at', '?')} → "
                        f"{summary.get('finished_at', '?')}，代码 {fmt(summary.get('elapsed_seconds'), 0)} s）。"
                        "同 quartz-01 的 seed-0 池顺序（lab-subset/data512/style 前 1000 张为嵌套参考、第 1000–1999 张为 disjoint 池）"
                        "与同 20 张 R1 COCO 内容；每网 20 内容 × 前 40 画 = 800 张，in-memory 8-bit 量化后取 Inception 特征。"
                        "预注册判据（跑前写死）：四网 FID 排序在 N_r = 1000 下是否与 N_r = 40 一致。", ""]
    # §0 verdict
    lines += ["## 0. 判据读数", ""]
    if criterion:
        lines.append(f"- 排序 @N_r={sizes[0] if sizes else '?'}：**{order_string(criterion.get('order_at_smallest'))}**")
        lines.append(f"- 排序 @N_r={sizes[-1] if sizes else '?'}：**{order_string(criterion.get('order_at_largest'))}**")
        lines.append(f"- **排序一致：{fmt(criterion.get('consistent'))}**（判据答案）")
        for name, by_n in (criterion.get("pairwise_first_references") or {}).items():
            cells = "、".join(f"N_r={n}: {fmt(v)}" for n, v in by_n.items())
            lines.append(f"- {PAIR_LABELS.get(name, name)}：{cells}")
    else:
        lines.append("- summary 里没有 criterion_result（网络不足或分析未到）——见 §5 notes。")
    if boot_by:
        lines.append(f"- paired bootstrap（{boot.get('replicates')} 次，同行同列）：" + "；".join(
            f"N_r={n}: 点估计排序频率 {fmt(v.get('frequency_same_order'))}，" + "，".join(
                f"{PAIR_LABELS.get(p, p)} {fmt(f)}" for p, f in (v.get('pairwise_frequency') or {}).items())
            for n, v in boot_by.items()))
    lines.append("")
    # §1 table
    lines += ["## 1. 每网 × N_r（固定 800 张风格化图）", "",
              "| 网络 | 参数 M | LPIPS(800) | " + " | ".join(f"FID@{n} 首 / 未用" for n in sizes) + " | " +
              " | ".join(f"ArtFID@{n} 首 / 未用" for n in sizes) + " |",
              "|---|---|---|" + "---|" * (2 * len(sizes))]
    for key in ranked:
        entry = networks[key]
        by = entry.get("by_reference_size", {})
        row = {"label": LABELS.get(key, key), "parameters_m": entry.get("parameters_m"), "lpips_mean_fixed_800": entry.get("lpips_mean_fixed_800"),
               "by_reference_size": by, "growing_set": entry.get("growing_set", {}),
               "main_pass": entry.get("main_pass")}
        out["table"][key] = row
        fid_cells = " | ".join(f"{fmt(by.get(str(n), {}).get(FIRST))} / {fmt(by.get(str(n), {}).get(DISJOINT))}" for n in sizes)
        art_cells = " | ".join(f"{fmt(by.get(str(n), {}).get('art_' + FIRST))} / {fmt(by.get(str(n), {}).get('art_' + DISJOINT))}" for n in sizes)
        lines.append(f"| {LABELS.get(key, key)} | {fmt(entry.get('parameters_m'), 3)} | {fmt(entry.get('lpips_mean_fixed_800'), 4)} | {fid_cells} | {art_cells} |")
    lines += ["", "“首”= 池顺序的前 N_r 张（含用来风格化的 40 张）；“未用”= 第 1000 张起从未用于风格化的 N_r 张。ArtFID = (1+LPIPS)(1+FID)，LPIPS 取该网 800 张均值。", ""]
    # §2 link to quartz-01
    lines += ["## 2. 与 quartz-01（SaMam x8 单网，同池同内容）对拍", ""]
    x8 = networks.get("samam_x8", {}).get("by_reference_size", {})
    if links and x8:
        lines += ["| N_r | quartz-01 首 | quartz-03 首 | Δ | quartz-01 未用 | quartz-03 未用 | Δ |", "|---|---|---|---|---|---|---|"]
        for n in sizes:
            a, b = links.get(n, {}), x8.get(str(n), {})
            d_first = (b.get(FIRST) - a.get(FIRST)) if a.get(FIRST) is not None and b.get(FIRST) is not None else None
            d_dis = (b.get(DISJOINT) - a.get(DISJOINT)) if a.get(DISJOINT) is not None and b.get(DISJOINT) is not None else None
            out["link_to_quartz01"][str(n)] = {"q01_first": a.get(FIRST), "q03_first": b.get(FIRST), "delta_first": d_first,
                                               "q01_disjoint": a.get(DISJOINT), "q03_disjoint": b.get(DISJOINT), "delta_disjoint": d_dis}
            lines.append(f"| {n} | {fmt(a.get(FIRST))} | {fmt(b.get(FIRST))} | {fmt(d_first, 3)} | {fmt(a.get(DISJOINT))} | {fmt(b.get(DISJOINT))} | {fmt(d_dis, 3)} |")
        lines += ["", "同权重、同池顺序、同内容、同 Inception；Δ 只含 GPU 非确定性与 batch 组合差，|Δ| 应 ≪ 1。", ""]
    else:
        lines += ["- quartz-01 summary 或 samam_x8 结果缺失，未对拍。", ""]
    # §3 growing set
    ks = sorted({int(k) for key in ranked for k in networks[key].get("growing_set", {})})
    if ks:
        lines += ["## 3. 扩展：20·K 张风格化图 vs 前 K 张参考（growing set）", "",
                  "| 网络 | " + " | ".join(f"K={k}: FID / ArtFID / FID vs 1000 未用" for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for key in ranked:
            g = networks[key].get("growing_set", {})
            cells = " | ".join(f"{fmt(g.get(str(k), {}).get('fid_vs_first_k_references'))} / {fmt(g.get(str(k), {}).get('art_fid'))} / "
                               f"{fmt(g.get(str(k), {}).get('fid_vs_1000_disjoint'))}" for k in ks)
            lines.append(f"| {LABELS.get(key, key)} | {cells} |")
        ext = summary.get("extension", {})
        lines += ["", f"扩展到达的画作数：{ext.get('paintings_reached')}；quartz-01 x8 的同口径值（K=40/100 → 前 K 参考）：" +
                  "、".join(f"K={n}: {fmt(v.get('growing_fid'))}" for n, v in sorted(links.items()) if n in (40, 100)), ""]
    # §4 bootstrap detail
    if boot_by:
        lines += ["## 4. paired bootstrap 分位（同一组行 / 列重采样，读宽度不读位置）", "",
                  "| N_r | " + " | ".join(f"{LABELS.get(k, k)} p2.5 / 均值 / p97.5" for k in ranked) + " | 秒 |", "|---|" + "---|" * (len(ranked) + 1)]
        for n, v in boot_by.items():
            per = v.get("per_network", {})
            cells = " | ".join(f"{fmt(per.get(k, {}).get('p2_5'))} / {fmt(per.get(k, {}).get('median', per.get(k, {}).get('mean')))} / {fmt(per.get(k, {}).get('p97_5'))}" for k in ranked)
            lines.append(f"| {n} | {cells} | {fmt(v.get('seconds'), 0)} |")
        lines.append("")
    # §5 qualifiers
    lines += ["## 5. 限定语与 notes", "",
              "- 参考池是 lab-subset 的 WikiArt 子集（不是论文的参考池）；四网共用同一批 800 张内容 × 风格组合，故网间比较是成对的，但 FID 绝对值仍随 N_r 单调下降（1/N 偏差），只比排序与差值。",
              "- 单卡 T4 单次运行；四网常驻显存" + (f"，峰值 {fmt(summary.get('peak_memory_mb_all_networks_resident'), 0)} MB" if summary.get("peak_memory_mb_all_networks_resident") else "") + "。",
              "- 预处理：内容短边 Resize + CenterCrop 512²，风格图同；输出 8-bit 量化后进 Inception（与 PNG 落盘路径 quartz-01 已校 |ΔFID| < 1e-4）。"]
    for note in summary.get("notes", []):
        lines.append(f"- note: {note}")
    for key, entry in networks.items():
        if entry.get("error"):
            lines.append(f"- {LABELS.get(key, key)} error: {entry['error'][:200]}")
    lines += ["", "## 6. 文件", "",
              "- 本文与 `pool_scan_512.json` 由 `common/post_quartz03.py` 生成；raw：`results/r1/raw/lab-quartz-03/artifacts/`（summary.json、table.md、report.md、fid_vs_references.svg；features/*.npy 留在 Kaggle）。",
              "- 生成 kernel：`common/make_lab_quartz03.py` → `common/kernels/lab-quartz-03/main.ipynb`。", ""]
    digest = [f"criterion consistent: {criterion.get('consistent')}  small: {order_string(criterion.get('order_at_smallest'))}  large: {order_string(criterion.get('order_at_largest'))}"]
    for name, by_n in (criterion.get("pairwise_first_references") or {}).items():
        digest.append(f"  {name}: {by_n}")
    for key in ranked:
        by = networks[key].get("by_reference_size", {})
        digest.append(f"  {key}: first " + ", ".join(f"{n}:{fmt(by.get(str(n), {}).get(FIRST))}" for n in sizes) +
                      " | disjoint " + ", ".join(f"{n}:{fmt(by.get(str(n), {}).get(DISJOINT))}" for n in sizes) +
                      f" | lpips {fmt(networks[key].get('lpips_mean_fixed_800'), 4)}")
    for n, v in boot_by.items():
        digest.append(f"  boot {n}: same-order {fmt(v.get('frequency_same_order'))} pairwise {v.get('pairwise_frequency')}")
    for n, v in out["link_to_quartz01"].items():
        digest.append(f"  link {n}: dFirst {fmt(v['delta_first'], 3)} dDisjoint {fmt(v['delta_disjoint'], 3)}")
    digest.append(f"  elapsed {summary.get('elapsed_seconds')} s; notes {len(summary.get('notes', []))}; extension {summary.get('extension', {}).get('paintings_reached')}")
    return out, "\n".join(lines), digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/r1/raw/lab-quartz-03/artifacts/summary.json")
    parser.add_argument("--quartz01", default="results/r1/raw/lab-quartz-01/artifacts/summary.json")
    parser.add_argument("--out-dir", default="results/r1")
    args = parser.parse_args()
    summary = load(Path(args.summary))
    q01 = load(Path(args.quartz01)) if Path(args.quartz01).exists() else None
    out, text, digest = build(summary, q01)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pool_scan_512.md").write_text(text)
    (out_dir / "pool_scan_512.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("\n".join(digest))
    print(f"wrote {out_dir / 'pool_scan_512.md'} ({len(text)} chars)")


if __name__ == "__main__":
    main()
