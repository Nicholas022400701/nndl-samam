#!/usr/bin/env python3
"""Turn the lab-quartz-04 summary.json (four networks on the public 20 x 40 evaluation images) into results/r1/styleid_set_512.md/.json.

Usage: python3 common/post_quartz04.py [--summary PATH] [--quartz02 PATH] [--out-dir results/r1]
Also prints a short digest. Every number comes from the summary files or from PAPER_ROWS (paper_facts.md §7 / §11).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

ORDER = ["samam_x8", "stytr2", "adain", "samam_x4"]
LABELS = {"adain": "AdaIN", "stytr2": "StyTR²", "samam_x8": "SaMam x8", "samam_x4": "SaMam x4"}
Q02_KEY = {"adain": "adain", "stytr2": "stytr2", "samam_x8": "samam"}  # quartz-02 used one state-space entry (x8)
PAPER_ROWS = {"samam": {"lpips_alex": 0.3884, "fid": 17.946, "art_fid": 26.305, "cfsd": 0.2703},
              "stytr2": {"lpips_alex": 0.4992, "fid": 25.204, "art_fid": 39.285, "cfsd": 0.4226}}
STYLEID_ROWS = {"stytr2": {"lpips_alex": 0.5445, "fid": 18.890, "art_fid": 30.720, "cfsd": 0.3011}}
R1_X4_512 = {"lpips_alex": 0.5327, "fid": 21.28, "art_fid": 34.15, "cfsd": 0.1826}  # R1 protocol (stretch resize), our image source
METRICS = ["lpips_alex", "fid", "art_fid", "cfsd", "ssim", "content_upstream", "style_upstream"]


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def sfmt(value: Optional[float], digits: int) -> str:
    return "–" if value is None else f"{value:+.{digits}f}"


def agg(entry: dict, key: str, stat: str = "mean") -> Optional[float]:
    return entry.get("metrics", {}).get("aggregate", {}).get(key, {}).get(stat)


def set_level(entry: dict, key: str) -> Optional[float]:
    return entry.get("metrics", {}).get("set_level", {}).get(key)


def row_of(entry: dict) -> dict:
    return {"lpips_alex": agg(entry, "lpips_alex"), "fid": set_level(entry, "fid"), "art_fid": set_level(entry, "art_fid"),
            "cfsd": agg(entry, "cfsd"), "ssim": agg(entry, "ssim"), "content_upstream": agg(entry, "content_upstream"),
            "style_upstream": agg(entry, "style_upstream"), "n": entry.get("metrics", {}).get("n"),
            "partial": entry.get("metrics", {}).get("partial"), "forward_seconds": entry.get("stylise", {}).get("forward_seconds_mean"),
            "peak_memory_mb": entry.get("stylise", {}).get("peak_memory_mb"), "parameters_m": entry.get("parameters_m")}


def diff(a: dict, b: dict, keys: list[str]) -> dict:
    return {k: (a[k] - b[k]) if a.get(k) is not None and b.get(k) is not None else None for k in keys}


def build(s: dict, q02: Optional[dict]) -> tuple[dict, str, list[str]]:
    src = s.get("image_source", {})
    nets = s.get("networks", {})
    rows = {k: row_of(e) for k, e in nets.items() if "metrics" in e}
    verdict = s.get("criteria_result", {})
    criteria = s.get("criteria", {})
    out: dict[str, Any] = {"source": "lab-quartz-04 artifacts/summary.json", "started_at": s.get("started_at"), "finished_at": s.get("finished_at"),
                           "elapsed_seconds": s.get("elapsed_seconds"), "image_source": {k: v for k, v in src.items() if k != "files"},
                           "image_files": src.get("files"), "rows": rows, "criteria": criteria, "criteria_result": verdict,
                           "notes": s.get("notes", []), "image_source_effect": {}, "errors": {k: e.get("error") or e.get("metrics_error") for k, e in nets.items() if e.get("error") or e.get("metrics_error")}}
    L: list[str] = ["# 四网 × StyleID 公开 20 × 40 评测图（lab-quartz-04，512²）", "",
                    f"来源：`results/r1/raw/lab-quartz-04/artifacts/summary.json`（{s.get('started_at', '?')} → {s.get('finished_at', '?')}，代码 {fmt(s.get('elapsed_seconds'), 0)} s）。"
                    f"图源：{src.get('repository')} @ {str(src.get('head_commit', ''))[:12]}（pin {src.get('pinned')}），张数 {src.get('counts')}（期望 {src.get('expected_counts')}），"
                    f"全部 512²：{fmt(src.get('all_512_square'))}，status：**{src.get('status')}**。四网同一预处理（短边 Resize + CenterCrop 512²），800 对，参考池 = 那 40 张风格图，B 的 metrics_suite 同口径。", ""]
    if src.get("status") != "ok":
        L += ["**任务按预注册规则中止（张数不是 20 + 40），没有任何网络被评测；不拿别的图替。**", ""]
    # §0 criteria
    L += ["## 0. 预注册判据读数", ""]
    tol = criteria.get("tolerance", {})
    L.append(f"- 容差（跑前写死）：|ΔLPIPS| ≤ {tol.get('lpips_alex')}，|ΔFID| ≤ {tol.get('fid')}，|ΔArtFID| ≤ {tol.get('art_fid')}；三项同时满足才算“靠近”；CFSD 只报不判。")
    L.append(f"- (i) samam_x8 靠近论文行 0.3884 / 17.946 / 26.305：**{fmt(verdict.get('i_samam_x8_close'))}**")
    L.append(f"- (ii) stytr2 靠近论文行 0.4992 / 25.204 / 39.285：**{fmt(verdict.get('ii_stytr2_close'))}**")
    L.append(f"- (iii)（我们 − 论文）符号逐指标一致：{verdict.get('iii_sign_consistent')}")
    reading = verdict.get("reading") or {}
    L.append(f"- 读法（跑前写死的三种之一）：**{reading.get('case')}** — {reading.get('text')}")
    L.append(f"- samam_x4 对同一论文行：{fmt(verdict.get('x4_close'))}")
    for key, close in (verdict.get("closeness_to_paper_rows") or {}).items():
        L.append(f"- {LABELS.get(key, key)} − 论文行：" + "，".join(f"{m} {sfmt(v, 4 if m in ('lpips_alex', 'cfsd') else 3)}" for m, v in close["deltas"].items()) +
                 f"；容差内 {close['within_tolerance']}")
    for key, close in (verdict.get("closeness_to_image_source_rows") or {}).items():
        L.append(f"- {LABELS.get(key, key)} − StyleID 自表同名行（同图源、StyleID 管道）：" + "，".join(f"{m} {sfmt(v, 4 if m in ('lpips_alex', 'cfsd') else 3)}" for m, v in close["deltas"].items()) +
                 f"；容差内 {close['within_tolerance']}")
    L.append("")
    # §0b post-hoc reading (hand-written by A after the run, 09-28 22:1xZ; the pre-registered readings above are untouched)
    L += ["## 0b. 事后归结（A 手写，判据读数在上，不改动）", "",
          "1. **最重的事实是附加锚**：同图源上我们的 StyTR² 与 StyleID 自表的 StyTR² 行 LPIPS / CFSD 四位全同（0.5445 / 0.3011）、FID +0.26、ArtFID +0.40。即 B 的 metrics_suite（LPIPS AlexNet、CFSD 按 StyleID 描述实现）与 StyleID 的评测协议一致，FID 的 +0.26 是 Inception 特征实现差的量级。此前把“CFSD 三网比论文低 50–63%”归为“自写口径差”是**错判**：quartz-04 − quartz-02 四网 ΔCFSD 都是 +0.13–0.15（§2），CFSD 的差是图源效应，不是口径。",
          "2. **SaMam 论文自己的 StyTR² 行（0.4992 / 25.204 / 39.285 / 0.4226）谁也复现不出**：与 StyleID 自表（0.5445 / 18.890 / 30.720 / 0.3011）和我们（0.5445 / 19.15 / 31.12 / 0.3011）都相距 |ΔFID| ≈ 6、|ΔCFSD| ≈ 0.12。论文的 800 对 / 参考池 ≠ StyleID 公开集（paper_facts §11 已核：论文自述基线是同集重测）。",
          "3. **图源效应是共同平移**（§2）：换到 StyleID 图源后四网 FID −1.2 … −2.7、ArtFID −1.9 … −3.5、CFSD +0.13 … +0.15、LPIPS −0.007 … +0.017，SaMam x8 与 StyTR² 的差型（LPIPS 优 0.06、FID 差 2.2、ArtFID 差 2.0）与 quartz-02 / 03 相同；x8 在公开图源上离论文行仍差 LPIPS +0.096 / FID +3.4 / ArtFID +6.8。",
          "4. 归结到候选：(3) 图源分两层——在能拿到的公开图源上它**不**解释 SaMam 侧的差幅；论文私有集无法测，不能排除。(1) “发布 x8 ≠ 报告模型”保留、不升级为结论（两个公开 ckpt 都不靠近论文行，x4 只有 FID 落在容差内）。(4) 已排除。“我们的评测有问题”划掉（附加锚）。",
          "5. **CFSD 单独看**：x8 的 CFSD 0.2880 离论文 0.2703 只差 +0.018 而 LPIPS 差 +0.096——未解释，与 (1)(3) 两种假设相容：CFSD 只看 patch 自相似结构、对纹理 / 色彩偏移不敏感、动态范围窄（四网 0.288–0.325）而 LPIPS 宽（0.48–0.61）；且论文的 StyTR² CFSD 0.4226 比 StyleID / 我们的 0.3011 高 0.12，与一次图源平移的量级（+0.13–0.15）相当，x8 CFSD 靠近论文可能是图源平移与模型差反向抵消的巧合，**不能当作结构复现的证据**；论文 CFSD 列不宜用我们的管线解读。",
          "6. 若按“共同平移”粗分解（用论文 StyTR² 行 − 公开集 StyTR²：LPIPS −0.045 / FID +6.05 / ArtFID +8.2 当作论文图源相对公开集的平移），SaMam 模型侧残差（我们的 x8 + 平移 − 论文 x8）≈ LPIPS +0.05 / FID +9.4 / ArtFID +15.0；同法算 CFSD 残差 +0.14，是四网量程（0.288–0.325）的 4 倍、与 LPIPS 残差（+10%）不成比例——共同平移假设在 CFSD 列上不自洽（也就是第 5 条的“抵消”），故这一分解只给量级，不作结论。", ""]
    # §1 table
    L += ["## 1. 四网同协议表（StyleID 图源）", "",
          "| 网络 | LPIPS | FID | ArtFID | CFSD | SSIM | 内容损失 | 风格损失 | 前向 s | 峰值 MB | 参数 M | n |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        if k in rows:
            r = rows[k]
            L.append(f"| {LABELS[k]} | {fmt(r['lpips_alex'], 4)} | {fmt(r['fid'])} | {fmt(r['art_fid'])} | {fmt(r['cfsd'], 4)} | {fmt(r['ssim'], 3)} | {fmt(r['content_upstream'], 3)} | "
                     f"{fmt(r['style_upstream'], 3)} | {fmt(r['forward_seconds'], 3)} | {fmt(r['peak_memory_mb'], 0)} | {fmt(r['parameters_m'], 3)} | {r['n']}{' (partial)' if r['partial'] else ''} |")
    for name, ref in PAPER_ROWS.items():
        L.append(f"| 论文 Table 1 {name} | {ref['lpips_alex']:.4f} | {ref['fid']:.3f} | {ref['art_fid']:.3f} | {ref['cfsd']:.4f} | – | – | – | – | – | – | 800 |")
    for name, ref in STYLEID_ROWS.items():
        L.append(f"| StyleID Table 1 {name}（同图源） | {ref['lpips_alex']:.4f} | {ref['fid']:.3f} | {ref['art_fid']:.3f} | {ref['cfsd']:.4f} | – | – | – | – | – | – | 800 |")
    L += ["", "论文行来自 `paper/paper_facts.md` §7；StyleID 行来自 §11.2。前向 s 是本 session 每张的前向时间（T4）。", ""]
    # §2 image-source effect vs quartz-02
    L += ["## 2. 图源效应：同权重同管道，StyleID 图源（quartz-04）− 我们的 R1 图源（quartz-02，短边裁切协议）", ""]
    if q02:
        L += ["| 网络 | ΔLPIPS | ΔFID | ΔArtFID | ΔCFSD | ΔSSIM | Δ内容 | Δ风格 |", "|---|---|---|---|---|---|---|---|"]
        for k in ("samam_x8", "stytr2", "adain"):
            if k in rows and Q02_KEY[k] in q02.get("models", {}):
                base = row_of(q02["models"][Q02_KEY[k]])
                d = diff(rows[k], base, METRICS)
                out["image_source_effect"][k] = {"quartz04": rows[k], "quartz02": base, "delta": d}
                L.append(f"| {LABELS[k]} | {sfmt(d['lpips_alex'], 4)} | {sfmt(d['fid'], 2)} | {sfmt(d['art_fid'], 2)} | {sfmt(d['cfsd'], 4)} | {sfmt(d['ssim'], 3)} | {sfmt(d['content_upstream'], 3)} | {sfmt(d['style_upstream'], 3)} |")
        if "samam_x4" in rows:
            d = diff(rows["samam_x4"], R1_X4_512, ["lpips_alex", "fid", "art_fid", "cfsd"])
            out["image_source_effect"]["samam_x4_vs_r1_x4"] = {"quartz04": rows["samam_x4"], "r1_x4_512": R1_X4_512, "delta": d}
            L.append(f"| SaMam x4（对 R1 x4@512，拉伸协议，非同管道） | {sfmt(d['lpips_alex'], 4)} | {sfmt(d['fid'], 2)} | {sfmt(d['art_fid'], 2)} | {sfmt(d['cfsd'], 4)} | – | – | – |")
        L += ["", "读法：若各网 Δ 同号同量级 → 图源对各网是共同平移；SaMam 一侧若多出一块 → 权重 / 协议。x4 行的基线是 R1（拉伸 Resize），只供参考。", ""]
    else:
        L += ["- quartz-02 summary 缺失，未算。", ""]
    # §3 image source record
    files = src.get("files") or {}
    L += ["## 3. 图源记录", "",
          f"- 仓库 {src.get('repository')}，HEAD {src.get('head_commit')}，pin {src.get('pinned')}；content {len(files.get('content', []))} 张，style {len(files.get('style', []))} 张；文件名 / md5 / 宽高见 `styleid_set_512.json` 的 image_files。"]
    if files:
        sizes = sorted({(r['width'], r['height']) for g in files.values() for r in g})
        L.append(f"- 原图尺寸集合：{sizes}；{'全部 512²，短边缩放 + 中心裁与 StyleID 的中心裁等价' if src.get('all_512_square') else '并非全部 512²：我们的短边缩放 + 中心裁与 StyleID 的纯中心裁视场不同（见 notes）'}。")
    L.append("")
    # §4 qualifiers
    L += ["## 4. 限定语与 notes", "",
          "- 图源与论文/StyleID 协议相同（20 内容 + 40 风格 = 800 对，中心裁 512²），但论文是否用的正是这 800 张未写（paper_facts §11.4）；我们的管道（B 的 metrics_suite：LPIPS AlexNet、FID art_inception 40 张参考、CFSD 按 StyleID 描述实现）不是 StyleID 的 eval_artfid.py 代码本身，但在同图源上对 StyTR² 逐位复现了 StyleID 自表的 LPIPS 0.5445 与 CFSD 0.3011（四位全同），FID 只差 +0.26（Inception 特征实现差量级）——即我们的 LPIPS / CFSD 口径与 StyleID 一致，可与 StyleID 表直比；与 SaMam 论文表能否直比取决于论文的图源，仍未知。",
          "- 权重：SaMam x8 / x4 官方 ckpt；StyTR² 官方 iter_160000；AdaIN 官方 release decoder。单卡 T4 单次运行。",
          f"- CUDA 守卫：{ {k: (e.get('cuda_guard') or {}).get('device_count_after_build') for k, e in nets.items()} }（每网建模后 device_count；导入是否改动环境变量见 summary.networks.KEY.cuda_guard）。"]
    for note in s.get("notes", []):
        L.append(f"- note: {note}")
    for k, err in out["errors"].items():
        L.append(f"- {LABELS.get(k, k)} error: {str(err)[:200]}")
    L += ["", "## 5. 文件", "", "- 本文与 `styleid_set_512.json` 由 `common/post_quartz04.py` 生成；raw：`results/r1/raw/lab-quartz-04/artifacts/`（summary.json、table.md、report.md、pairs_KEY.json、comparison_grid.jpg）。",
          "- 生成 kernel：`common/make_lab_quartz04.py` → `common/kernels/lab-quartz-04/main.ipynb`。", ""]
    digest = [f"status {src.get('status')} counts {src.get('counts')} all512 {src.get('all_512_square')} head {str(src.get('head_commit',''))[:8]}",
              f"i {verdict.get('i_samam_x8_close')} ii {verdict.get('ii_stytr2_close')} iii {verdict.get('iii_sign_consistent')} reading {reading.get('case')} x4 {verdict.get('x4_close')}"]
    for k in ORDER:
        if k in rows:
            r = rows[k]
            digest.append(f"  {k}: LPIPS {fmt(r['lpips_alex'], 4)} FID {fmt(r['fid'])} ArtFID {fmt(r['art_fid'])} CFSD {fmt(r['cfsd'], 4)} SSIM {fmt(r['ssim'], 3)} fwd {fmt(r['forward_seconds'], 3)} n {r['n']} partial {r['partial']}")
    for k, v in out["image_source_effect"].items():
        d = v["delta"]; digest.append(f"  effect {k}: dLPIPS {sfmt(d.get('lpips_alex'), 4)} dFID {sfmt(d.get('fid'), 2)} dArtFID {sfmt(d.get('art_fid'), 2)} dCFSD {sfmt(d.get('cfsd'), 4)}")
    digest.append(f"  elapsed {s.get('elapsed_seconds')} notes {s.get('notes')} errors {list(out['errors'])}")
    return out, "\n".join(L), digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/r1/raw/lab-quartz-04/artifacts/summary.json")
    parser.add_argument("--quartz02", default="results/r1/raw/lab-quartz-02/artifacts/summary.json")
    parser.add_argument("--out-dir", default="results/r1")
    args = parser.parse_args()
    s = json.load(open(args.summary))
    q02 = json.load(open(args.quartz02)) if Path(args.quartz02).exists() else None
    out, text, digest = build(s, q02)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "styleid_set_512.md").write_text(text)
    (out_dir / "styleid_set_512.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("\n".join(digest)); print(f"wrote {out_dir / 'styleid_set_512.md'} ({len(text)} chars)")


if __name__ == "__main__":
    main()
