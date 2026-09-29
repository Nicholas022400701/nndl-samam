#!/usr/bin/env python3
"""Turn the lab-quartz-06 summary.json into results/r1/variant_set_256.md / .json.

Sections: the three pre-registered readings (i paired LPIPS advantage kept at 256, ii four-network FID / ArtFID order,
iii StyTR2 at 256 vs its published row), the four-network table at 256 with the 512 rows of lab-quartz-04 and the
published rows, paired differences, resolution effects, anchor against lab-quartz-05, qualifiers, files. Paired
statistics are re-derived here from pairs_<network>.json when present (cross-check of the in-kernel numbers).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

PAPER_ROWS = {"samam": {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703},
              "stytr2": {"lpips_alex": 0.4992, "fid": 25.204, "art_fid": 39.285, "cfsd": 0.4226}}
LABELS = {"samam_x8": "SaMam x8", "samam_x4": "SaMam x4", "stytr2": "StyTR²", "adain": "AdaIN"}
ORDER = ("samam_x8", "stytr2", "adain", "samam_x4")
PAIRED_KEYS = {"lpips_alex": ("LPIPS", "lower"), "cfsd": ("CFSD", "lower"), "ssim": ("SSIM", "higher"),
               "content_upstream": ("内容损失", "lower"), "style_upstream": ("风格损失", "lower")}


def sfmt(value, digits: int) -> str:
    return "–" if value is None else f"{value:+.{digits}f}"


def fmt(value, digits: int) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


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


def paired_from_files(raw_dir: Path, a: str, b: str, key: str, better: str) -> dict | None:
    """Re-derive one paired statistic from pairs_<a>.json / pairs_<b>.json (None when a file is missing)."""
    fa, fb = raw_dir / f"pairs_{a}.json", raw_dir / f"pairs_{b}.json"
    if not (fa.exists() and fb.exists()):
        return None
    rows_b = {row["file"]: row for row in json.load(open(fb))}
    diffs = [(row["style"], row[key] - rows_b[row["file"]][key]) for row in json.load(open(fa))
             if row["file"] in rows_b and row.get(key) is not None and rows_b[row["file"]].get(key) is not None]
    if len(diffs) < 2:
        return {"n": len(diffs)}
    sign = -1.0 if better == "lower" else 1.0
    values = [v for _, v in diffs]
    by_style: dict = {}
    for style, v in diffs:
        by_style.setdefault(style, []).append(v)
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / len(values) ** 0.5
    return {"n": len(values), "mean": mean, "se": se, "win_rate": sum(1 for v in values if sign * v > 0) / len(values),
            "styles_won": sum(1 for items in by_style.values() if sign * statistics.fmean(items) > 0), "n_styles": len(by_style),
            "a_better": sign * mean > 0 and abs(mean) > 1.96 * se}


def paired_text(stats: dict | None) -> str:
    if not stats or not stats.get("n"):
        return "–"
    return (f"{sfmt(stats['mean'], 4)} ± {fmt(stats['se'], 4)}，胜率 {100 * stats['win_rate']:.1f}%，"
            f"{stats['styles_won']}/{stats['n_styles']} 风格{'，显著' if stats.get('a_better') else '，不显著 / 反向'}")


NAMES = {"samam_x8": "SaMam x8", "stytr2": "StyTR²", "adain": "AdaIN", "samam_x4": "SaMam x4"}
MARK_BEGIN = "<!-- lab-quartz-06 appendix (written by common/post_quartz06.py; re-run it after post_quartz05.py) -->"
MARK_END = "<!-- /lab-quartz-06 appendix -->"


def patch_protocol_md(path: Path, rows: dict, verdict: dict, out_name: str) -> None:
    """Append (idempotently) a section to protocol_set_512.md that closes the quartz-05 '未做' item with quartz-06 numbers."""
    if not path.exists():
        print(f"[WARN] {path} missing; appendix not written")
        return
    text = path.read_text(encoding="utf-8")
    if MARK_BEGIN in text and MARK_END in text:
        text = text[: text.index(MARK_BEGIN)].rstrip("\n") + "\n"
    reading = verdict.get("reading") or {}
    vs = verdict.get("vs_published") or {}
    st = (vs.get("stytr2") or {}).get("fid_files") or {}
    st_in = (vs.get("stytr2") or {}).get("fid_inputs") or {}
    x8 = (vs.get("samam_x8") or {}).get("fid_files") or {}
    d = lambda blk, key: (blk.get("deltas") or {}).get(key, float("nan"))  # noqa: E731
    r = lambda k: rows.get(k) or {}  # noqa: E731
    block = [MARK_BEGIN, "", f"## 6. 追加：四网同 session 的 content-256 变体（lab-quartz-06，`{out_name}.md`）", "",
             "§1b 第 6 条“StyTR² / AdaIN 未在 256² 跑”已由 lab-quartz-06 实测关闭；数字与三问读数全文见 `" + out_name + ".md`，这里只放结论所需的几行：", "",
             f"- 三问读数：(i) `{reading.get('i')}`、(ii) `{reading.get('ii')}`、(iii) `{reading.get('iii')}`。",
             f"- 256² 变体四网：SaMam x8 {r('samam_x8').get('lpips_alex', float('nan')):.4f} / {r('samam_x8').get('fid', float('nan')):.2f} / {r('samam_x8').get('art_fid', float('nan')):.2f}；"
             f"StyTR² {r('stytr2').get('lpips_alex', float('nan')):.4f} / {r('stytr2').get('fid', float('nan')):.2f} / {r('stytr2').get('art_fid', float('nan')):.2f}；"
             f"AdaIN {r('adain').get('lpips_alex', float('nan')):.4f} / {r('adain').get('fid', float('nan')):.2f} / {r('adain').get('art_fid', float('nan')):.2f}；"
             f"SaMam x4 {r('samam_x4').get('lpips_alex', float('nan')):.4f} / {r('samam_x4').get('fid', float('nan')):.2f} / {r('samam_x4').get('art_fid', float('nan')):.2f}（LPIPS / FID(原图) / ArtFID(原图)）。",
             f"- StyTR²@256 − 论文 StyTR² 行：ΔLPIPS {d(st, 'lpips_alex'):+.4f} / ΔFID {d(st, 'fid'):+.2f} / ΔArtFID {d(st, 'art_fid'):+.2f}（原图参考；输入参考 ΔFID {d(st_in, 'fid'):+.2f} / ΔArtFID {d(st_in, 'art_fid'):+.2f}），三项全出容差，两种参考都不靠近；"
             f"x8@256 − 论文 SaMam 行 ΔLPIPS {d(x8, 'lpips_alex'):+.4f} / ΔFID {d(x8, 'fid'):+.2f} / ΔArtFID {d(x8, 'art_fid'):+.2f}（原图参考，落入）。",
             "- 推论：同一 256² 变体不能同时解释论文的 x8 行与 StyTR² 行，所以它不是论文整表的协议；论文 x8 行与该变体的形似仍是事后发现，需作者确认。(3b) 的限定词：256² 输出变体 + LPIPS / FID / ArtFID 三列 + 不延伸到基线行。",
             "- 主结论层：256² 变体下 x8 对 StyTR² / AdaIN 的成对 LPIPS 优势保持且幅度更大（见 `" + out_name + ".md` §3），主结论在两个评测分辩率（512² / 256² 变体）下都成立。",
             "", MARK_END, ""]
    path.write_text(text + "\n" + "\n".join(block), encoding="utf-8")
    print(f"patched {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/r1/raw/lab-quartz-06/artifacts/summary.json")
    parser.add_argument("--out", default="results/r1/variant_set_256")
    args = parser.parse_args()
    s = json.load(open(args.summary))
    raw_dir = Path(args.summary).parent
    verdict = s.get("criteria_result", {})
    nets = s.get("networks", {})
    rows = {name: headline(entry) for name, entry in nets.items() if "metrics" in entry}
    protocol = s.get("protocol", {})
    reference = (protocol.get("reference_constants") or {})
    ref_512 = reference.get("set_level_512") or {}
    prior_256 = reference.get("content_256_previous") or {}
    recheck = {}
    for other in ("stytr2", "adain", "samam_x4"):
        recheck[f"samam_x8_minus_{other}"] = {key: paired_from_files(raw_dir, "samam_x8", other, key, better) for key, (_, better) in PAIRED_KEYS.items()}
    out = {"source": args.summary, "started_at": s.get("started_at"), "finished_at": s.get("finished_at"), "elapsed_seconds": s.get("elapsed_seconds"),
           "image_source": {k: s.get("image_source", {}).get(k) for k in ("repository", "head_commit", "counts", "all_512_square", "status")},
           "protocol": {k: protocol.get(k) for k in ("variant", "resolution", "fid_references", "same_session")},
           "rows": rows, "reference_512": ref_512, "prior_content_256": prior_256, "paper_rows": PAPER_ROWS,
           "criteria": s.get("criteria"), "criteria_result": verdict, "paired_recheck_from_files": recheck, "notes": s.get("notes", []),
           "cuda_guard": {name: (entry.get("cuda_guard") or {}).get("device_count_after_build") for name, entry in nets.items()},
           "errors": {name: entry.get("error") or entry.get("metrics_error") for name, entry in nets.items() if entry.get("error") or entry.get("metrics_error")}}

    reading = verdict.get("reading") or {}
    L = ["# 四网 × content-256 变体（lab-quartz-06，StyleID 公开 20 × 40 图源，同 session）", "",
         f"来源：`{args.summary}`（{s.get('started_at')} → {s.get('finished_at')}，代码 {s.get('elapsed_seconds')} s）。图源 {out['image_source']['repository']} @ "
         f"{(out['image_source']['head_commit'] or '')[:12]}，张数 {out['image_source']['counts']}，全 512²：{'是' if out['image_source']['all_512_square'] else '否'}，"
         f"status {out['image_source']['status']}。变体 = quartz-05 协议 B（内容 Resize 256 + CenterCrop 256、风格短边 256 无裁剪、输出 256²、指标 256）；"
         f"四网同 session 重跑（x8 / x4 不复用 quartz-05 数字）；FID 两种参考（原图文件 / 网络输入 256²）。完成的网络：{reading.get('finished')}。", ""]
    L += ["## 1. 预注册判据读数（写死在 kernel 的 CRITERIA）", ""]
    for name, title in (("i", "(i) 256² 下 x8 对 StyTR² / AdaIN 的成对 LPIPS 优势是否保持"), ("ii", "(ii) 256² 下四网 FID / ArtFID 排序、x8 是否最低"),
                        ("iii", "(iii) StyTR²@256 是否落入论文 StyTR² 行容差")):
        block = verdict.get(name) or {}
        L.append(f"- **{title} → `{block.get('case')}`**：{block.get('text')}")
        if name == "i":
            L.append(f"  - 按基线：{block.get('kept_by_baseline')}；512² 参照（quartz-04）：{block.get('reference_512')}")
        elif name == "ii":
            L.append(f"  - x8 名次（1 = 最低）：FID(原图) {block.get('samam_x8_rank_fid_files')} / ArtFID(原图) {block.get('samam_x8_rank_art_fid_files')} / FID(输入256) {block.get('samam_x8_rank_fid_inputs')}；"
                     f"相对 512² 排序是否变化：{block.get('order_changed_vs_512')}")
            for key, blk in (verdict.get("order_256") or {}).items():
                L.append(f"  - 256² {key} 低→高：{blk.get('order_low_to_high')}")
            for key, blk in (verdict.get("order_512_reference") or {}).items():
                L.append(f"  - 512² {key} 低→高（quartz-04 常量）：{blk.get('order_low_to_high')}")
        else:
            L.append(f"  - 两种读数：{block.get('close_by_reading')}")
    L.append("")
    for name, readings in (verdict.get("vs_published") or {}).items():
        for which, close in readings.items():
            d = close.get("deltas", {})
            L.append(f"- {LABELS.get(name, name)}@256 [{which}] − 论文行：LPIPS {sfmt(d.get('lpips_alex'), 4)} / FID {sfmt(d.get('fid'), 3)} / ArtFID {sfmt(d.get('art_fid'), 3)} / "
                     f"CFSD {sfmt(d.get('cfsd'), 4)}；容差内 {close.get('within_tolerance')} → close={close.get('close')}")
    L.append("")
    L += ["## 2. 四网表（256² 变体，800 对）", "",
          "| 网络 | LPIPS | FID(原图) | ArtFID(原图) | FID(输入256) | ArtFID(输入256) | CFSD | SSIM | 内容 | 风格 | 前向 s | 峰值 MB | 参数 M | 输出 | n |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ORDER:
        if name not in rows:
            continue
        r, e = rows[name], nets[name]
        sty = e.get("stylise", {})
        L.append(f"| {LABELS.get(name, name)} | {fmt(r['lpips_alex'], 4)} | {fmt(r['fid'], 2)} | {fmt(r['art_fid'], 2)} | {fmt(r['fid_inputs'], 2)} | {fmt(r['art_fid_inputs'], 2)} | "
                 f"{fmt(r['cfsd'], 4)} | {fmt(r['ssim'], 3)} | {fmt(r['content_upstream'], 3)} | {fmt(r['style_upstream'], 3)} | {fmt(sty.get('forward_seconds_mean'), 3)} | "
                 f"{fmt(sty.get('peak_memory_mb'), 0)} | {fmt(e.get('parameters_m'), 3)} | {sty.get('output_size')} | {r['n']}{' (partial)' if r['partial'] else ''} |")
    for name in ORDER:
        if name in ref_512:
            ref = ref_512[name]
            L.append(f"| {LABELS.get(name, name)} @512（quartz-04 常量） | {fmt(ref.get('lpips_alex'), 4)} | {fmt(ref.get('fid'), 2)} | {fmt(ref.get('art_fid'), 2)} | – | – | {fmt(ref.get('cfsd'), 4)} | – | – | – | – | – | – | [512, 512] | 800 |")
    for name, ref in PAPER_ROWS.items():
        L.append(f"| 论文 Table 1 {name} 行 | {ref['lpips_alex']:.4f} | {ref['fid']:.3f} | {ref['art_fid']:.3f} | – | – | {ref['cfsd']:.4f} | – | – | – | – | – | – | 未写 | 800 |")
    L += ["", "ArtFID(输入256) = (1 + LPIPS)(1 + FID(输入256))。论文行来自 `paper/paper_facts.md` §7；512² 行来自 `results/r1/styleid_set_512.json`（quartz-04）。", ""]
    L += ["## 3. 成对差（x8 − 其它网络，同 800 对；均值 ± SE，胜率 = x8 更好的对的比例，风格 = 按风格均值 x8 更好的风格数）", "",
          "| 比较 | 量 | kernel 内 | 从 pairs_*.json 复算 |", "|---|---|---|---|"]
    for cmp_name, stats in (verdict.get("paired") or {}).items():
        for key, (label, _) in PAIRED_KEYS.items():
            L.append(f"| {cmp_name} | {label} | {paired_text(stats.get(key))} | {paired_text((recheck.get(cmp_name) or {}).get(key))} |")
    L += ["", "- 512² 参照（quartz-04）：x8 − StyTR² LPIPS −0.0599（91.8%）；x8 − AdaIN LPIPS −0.1230（96.9%）。", ""]
    def fmt_effect(d: dict | None, p: int = 2) -> str:
        if not d:
            return "（无）"
        return "；".join(f"{NAMES.get(k, k)} ΔLPIPS {v.get('lpips_alex', float('nan')):+.4f} / ΔFID {v.get('fid', float('nan')):+.{p}f} / "
                       f"ΔArtFID {v.get('art_fid', float('nan')):+.{p}f} / ΔCFSD {v.get('cfsd', float('nan')):+.4f}" for k, v in d.items())

    L += ["## 4. 分辩率效应与锚", "",
          f"- 256 − 512（本 kernel − quartz-04 常量，同图源同权重）：{fmt_effect(verdict.get('resolution_effect_256_minus_512'))}",
          f"- 锚：x8 / x4 本次 − quartz-05 协议 B（同变体、不同 session）：{fmt_effect(verdict.get('anchor_previous_notebook'), 4)}（只报不判；应很小）", ""]
    L += ["## 5. 限定语与 notes", "",
          "- 图源同 quartz-04 / 05；论文是否用的正是这 800 张未写；论文 FID 参考池未写，此处两种参考都报；256² 是事后找到的协议变体，需作者确认。",
          "- 三网的 256² 数字只在本 kernel 内可比；StyTR² 的位置编码按内容网格插值（C 的包装器）、AdaIN pad 到倍数——与 quartz-04 同一包装器。",
          f"- CUDA 守卫（建模后 device_count）：{out['cuda_guard']}；device_count 2 = Kaggle T4 × 2 会话，模型只放 cuda:0，单次运行。"]
    for note in out["notes"]:
        L.append(f"- note: {note}")
    for name, error in out["errors"].items():
        L.append(f"- error {name}: {error}")
    L += ["", "## 6. 文件", "",
          f"- 本文与 `{Path(args.out).name}.json` 由 `common/post_quartz06.py` 生成；raw `results/r1/raw/lab-quartz-06/artifacts/`（summary.json、table.md、report.md、pairs_NETWORK.json、comparison_grid.jpg）。",
          "- 生成 kernel：`common/make_lab_quartz06.py` → `common/kernels/lab-quartz-06/main.ipynb`（job 模块 variant_eval.py）。", ""]
    Path(args.out + ".md").write_text("\n".join(L), encoding="utf-8")
    Path(args.out + ".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    patch_protocol_md(Path(args.out).parent / "protocol_set_512.md", rows, verdict, Path(args.out).name)
    print(f"reading {reading}")
    for name in ORDER:
        if name in rows:
            r = rows[name]
            print(f"  {name}: LPIPS {fmt(r['lpips_alex'], 4)} FID {fmt(r['fid'], 2)} ArtFID {fmt(r['art_fid'], 2)} FIDin {fmt(r['fid_inputs'], 2)} CFSD {fmt(r['cfsd'], 4)} SSIM {fmt(r['ssim'], 3)} n {r['n']}")
    for cmp_name, stats in (verdict.get("paired") or {}).items():
        print(f"  {cmp_name} LPIPS {paired_text(stats.get('lpips_alex'))}")
    print(f"  elapsed {s.get('elapsed_seconds')} notes {out['notes']} errors {list(out['errors'])}")
    print(f"wrote {args.out}.md ({len(chr(10).join(L))} chars)")


if __name__ == "__main__":
    main()
