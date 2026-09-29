#!/usr/bin/env python3
"""Fact-check of the face-like fragment in the top-left corner of SaMam video outputs (Rococo style).

Inputs (all CPU, no model runs):
  --demo     results/r3/frames_demo/frames   local 30-frame demo dumps (input / samam / samam+blend / stytr2 / adain; cows, dog)
  --fetched  frames pulled from the video job output for the other sequences (input f0/f15/f29, samam f0/f15/f29,
             samam+blend f15 for Rococo; samam f15 for the other two styles)
  --styles   the three 512x512 style images (same files the job used)
Outputs (--out): fig_leakage_summary.png (one summary figure), panel PNGs, cows_allframes_contact.png, leakage_numbers.json.

Method: (1) landmark coordinates read manually from grid overlays (see LANDMARKS); (2) eye-template test: the eye of the
fragment in cows/samam frame 0 (high-passed luminance, box EYE) is matched (normalised cross-correlation) inside the top-left
REGION of every other frame; a high score at the same (x, y) means the same rendering of the eye at the same position;
(3) temporal std of luminance inside EYE across the 30 cows frames per stream.
No mechanism is inferred here; the script only measures and draws.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROCOCO = "Rococo__jean-baptiste-simeon-chardin_portrait-of-a-young-girl-1777"
CUBISM = "Cubism__pyotr-konchalovsky_still-life-with-violin-1916"
NAIVE = "Naive_Art_Primitivism__henri-rousseau_the-wedding-party"
STYLE_SHORT = {ROCOCO: "Rococo", CUBISM: "Cubism", NAIVE: "Naive Art"}
SEQS = ["blackswan", "camel", "cows", "dog", "kite-surf"]
EYE = (4, 22, 60, 62)          # x0, y0, x1, y1 of the fragment's eye in cows/samam f0 (frame px, 856x480)
REGION = (0, 0, 220, 180)      # search window (top-left corner)
CORNER = (0, 0, 220, 180)      # crop shown in the grids
ZOOM_CROP_FRAME = (0, 0, 90, 150)        # fragment crop for the side-by-side
ZOOM_CROP_STYLE = (280, 150, 370, 300)   # style crop (right eye / nose / mouth / cheek edge), same 90x150 size
# landmarks read from 10-px grid overlays (style 512x512 px; frame = cows/samam f0, 856x480 px)
LANDMARKS = {
    "eye_centre":      {"style": (325, 182), "frame": (22, 25)},
    "eye_span_x":      {"style": (305, 345), "frame": (5, 38)},    # inner..outer corner (frame inner corner may be clipped)
    "nostrils_centre": {"style": (313, 230), "frame": (21, 78)},
    "mouth_centre":    {"style": (300, 252), "frame": (22, 98)},
    "cheek_edge":      {"style": (355, 200), "frame": (45, 45)},   # face -> dark background, ~18 px below eye level
}
OTHER_T = (0, 5, 10, 15, 20, 25, 29)   # SaMam frames pulled from the job output for the other four sequences
FONT = cv2.FONT_HERSHEY_SIMPLEX


def hp(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 5)


def ncc_in_region(img: np.ndarray, template: np.ndarray):
    g = hp(img)[REGION[1]:REGION[3], REGION[0]:REGION[2]]
    r = cv2.matchTemplate(g, template, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return round(float(mx), 3), [int(loc[0]) + REGION[0], int(loc[1]) + REGION[1]]


def label(img: np.ndarray, text: str, org=(4, 14), scale=0.45, color=(255, 255, 255), bg=True):
    if bg:
        (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
        cv2.rectangle(img, (org[0] - 2, org[1] - h - 3), (org[0] + w + 2, org[1] + 3), (0, 0, 0), -1)
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)
    return img


def pad_to(img: np.ndarray, w: int, h: int, value=(30, 30, 30)) -> np.ndarray:
    out = np.full((h, w, 3), value, np.uint8)
    out[:img.shape[0], :img.shape[1]] = img[:h, :w]
    return out


def hstack(imgs, gap=6, bg=(30, 30, 30)):
    h = max(i.shape[0] for i in imgs)
    parts = []
    for k, i in enumerate(imgs):
        parts.append(pad_to(i, i.shape[1], h, bg))
        if k < len(imgs) - 1:
            parts.append(np.full((h, gap, 3), bg, np.uint8))
    return np.concatenate(parts, axis=1)


def vstack(imgs, gap=6, bg=(30, 30, 30)):
    w = max(i.shape[1] for i in imgs)
    parts = []
    for k, i in enumerate(imgs):
        parts.append(pad_to(i, w, i.shape[0], bg))
        if k < len(imgs) - 1:
            parts.append(np.full((gap, w, 3), bg, np.uint8))
    return np.concatenate(parts, axis=0)


def title_bar(text: str, width: int, height=28, scale=0.6):
    bar = np.full((height, width, 3), (60, 60, 60), np.uint8)
    cv2.putText(bar, text, (8, height - 9), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def crop(img, box):
    return img[box[1]:box[3], box[0]:box[2]].copy()


def zoom(img, z):
    return cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", type=Path, default=Path("results/r3/frames_demo/frames"))
    ap.add_argument("--fetched", type=Path, required=True)
    ap.add_argument("--styles", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/r3/video_leakage"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    def frame(stream: str, seq: str, style: str | None, t: int) -> np.ndarray:
        rel = Path(stream) / seq / (style or "") / f"{t:05d}.png" if style else Path(stream) / seq / f"{t:05d}.png"
        for root in (a.demo, a.fetched):
            p = root / rel
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    return img
        raise FileNotFoundError(rel)

    style_img = {k: cv2.imread(str(a.styles / f"{k}.jpg")) for k in (ROCOCO, CUBISM, NAIVE)}
    ref = frame("samam", "cows", ROCOCO, 0)
    T_eye = hp(ref)[EYE[1]:EYE[3], EYE[0]:EYE[2]]
    numbers: dict = {"eye_box_frame_px": EYE, "search_region": REGION, "landmarks": LANDMARKS}

    # ---- eye-template test on every available frame -------------------------------------------------------------
    eye: dict = {}
    for st in ("samam", "samam+blend", "stytr2", "adain"):
        for t in range(30):
            eye[f"cows/{st}/f{t}"] = ncc_in_region(frame(st, "cows", ROCOCO, t), T_eye)
    for t in range(30):
        eye[f"cows/input/f{t}"] = ncc_in_region(frame("input", "cows", None, t), T_eye)
    for s in ("blackswan", "camel", "dog", "kite-surf"):
        for t in OTHER_T:
            eye[f"{s}/samam/f{t}"] = ncc_in_region(frame("samam", s, ROCOCO, t), T_eye)
        for t in (0, 15, 29):
            eye[f"{s}/input/f{t}"] = ncc_in_region(frame("input", s, None, t), T_eye)
        eye[f"{s}/samam+blend/f15"] = ncc_in_region(frame("samam+blend", s, ROCOCO, 15), T_eye)
    for s in ("dog", "kite-surf"):
        for st in ("stytr2", "adain"):
            for t in (0, 29):
                eye[f"{s}/{st}/f{t}"] = ncc_in_region(frame(st, s, ROCOCO, t), T_eye)
    for s in SEQS:
        for sty in (CUBISM, NAIVE):
            try:
                eye[f"{s}/samam/{STYLE_SHORT[sty]}/f15"] = ncc_in_region(frame("samam", s, sty, 15), T_eye)
            except FileNotFoundError:
                pass
    numbers["eye_ncc"] = eye

    def summ(prefix):
        ks = [k for k in eye if k.startswith(prefix)]
        v = sorted(eye[k][0] for k in ks)
        return {"n": len(ks), "min": v[0], "median": v[len(v) // 2], "max": v[-1],
                "n_at_fragment_position": sum(1 for k in ks if abs(eye[k][1][0] - EYE[0]) <= 5 and abs(eye[k][1][1] - EYE[1]) <= 5)}
    numbers["eye_ncc_summary_cows"] = {p: summ(f"cows/{p}/f") for p in ("samam", "samam+blend", "stytr2", "adain", "input")}
    numbers["eye_ncc_summary_other_seqs_samam"] = {s: summ(f"{s}/samam/f") for s in ("blackswan", "camel", "dog", "kite-surf")}

    # ---- temporal mean / std of the corner over 30 cows frames ---------------------------------------------------
    stats = {}
    means = {}
    for st in ("samam", "samam+blend", "stytr2", "adain", "input"):
        stack = np.stack([cv2.cvtColor(frame(st, "cows", None if st == "input" else ROCOCO, t), cv2.COLOR_BGR2GRAY).astype(np.float32)
                          for t in range(30)])
        std = stack.std(axis=0)
        means[st] = np.stack([frame(st, "cows", None if st == "input" else ROCOCO, t) for t in range(30)]).mean(axis=0).astype(np.uint8)
        stats[st] = {"std_in_eye_box": round(float(std[EYE[1]:EYE[3], EYE[0]:EYE[2]].mean()), 2),
                     "std_whole_frame": round(float(std.mean()), 2),
                     "std_control_box_400_200": round(float(std[200:240, 400:456].mean()), 2)}
    numbers["temporal_luminance_std_cows_30f"] = stats

    # ---- derived scale ratios from landmarks ---------------------------------------------------------------------
    L = LANDMARKS
    ratios = {
        "eye_width_frame_over_style": round((L["eye_span_x"]["frame"][1] - L["eye_span_x"]["frame"][0]) / (L["eye_span_x"]["style"][1] - L["eye_span_x"]["style"][0]), 2),
        "eye_to_nostrils_vertical": round((L["nostrils_centre"]["frame"][1] - L["eye_centre"]["frame"][1]) / (L["nostrils_centre"]["style"][1] - L["eye_centre"]["style"][1]), 2),
        "eye_to_mouth_vertical": round((L["mouth_centre"]["frame"][1] - L["eye_centre"]["frame"][1]) / (L["mouth_centre"]["style"][1] - L["eye_centre"]["style"][1]), 2),
        "eye_to_cheek_edge_horizontal": round((L["cheek_edge"]["frame"][0] - L["eye_centre"]["frame"][0]) / (L["cheek_edge"]["style"][0] - L["eye_centre"]["style"][0]), 2),
    }
    numbers["scale_ratios_frame_over_style"] = ratios

    # ---- Panel A: identity / scale -------------------------------------------------------------------------------
    Z = 4
    sty = style_img[ROCOCO].copy()
    cv2.rectangle(sty, ZOOM_CROP_STYLE[:2], ZOOM_CROP_STYLE[2:], (0, 255, 255), 2)
    sty_full = label(cv2.resize(sty, (600, 600)), "style image 512x512 (box = crop shown right)", (6, 590), 0.5)
    sty_crop = zoom(crop(style_img[ROCOCO], ZOOM_CROP_STYLE), Z)
    for name, pts in L.items():
        if name == "eye_span_x":
            continue
        x, y = pts["style"]
        cv2.circle(sty_crop, ((x - ZOOM_CROP_STYLE[0]) * Z, (y - ZOOM_CROP_STYLE[1]) * Z), 6, (0, 255, 255), 2)
    label(sty_crop, f"style crop x{ZOOM_CROP_STYLE[0]}-{ZOOM_CROP_STYLE[2]} y{ZOOM_CROP_STYLE[1]}-{ZOOM_CROP_STYLE[3]}, x{Z}", (4, 14))
    frag = zoom(crop(ref, ZOOM_CROP_FRAME), Z)
    for name, pts in L.items():
        if name == "eye_span_x":
            continue
        x, y = pts["frame"]
        cv2.circle(frag, (x * Z, y * Z), 6, (0, 255, 255), 2)
    label(frag, "SaMam cows f0, frame x0-90 y0-150, x4", (4, 14))
    frag_mean = label(zoom(crop(means["samam"], ZOOM_CROP_FRAME), Z), "SaMam cows, mean of 30 frames, x4", (4, 14))
    frag_blend = label(zoom(crop(frame("samam+blend", "cows", ROCOCO, 0), ZOOM_CROP_FRAME), Z), "SaMam+blend cows f0, x4", (4, 14))
    sx, sy = ratios["eye_to_cheek_edge_horizontal"], ratios["eye_to_mouth_vertical"]
    warped = cv2.resize(style_img[ROCOCO], None, fx=sx, fy=sy, interpolation=cv2.INTER_AREA)
    ex, ey = L["eye_centre"]["style"]
    fx, fy = L["eye_centre"]["frame"]
    x0, y0 = int(round(ex * sx - fx)), int(round(ey * sy - fy))
    canvas = np.full((150, 90, 3), 30, np.uint8)
    src = warped[max(y0, 0):y0 + 150, max(x0, 0):x0 + 90]
    canvas[max(-y0, 0):max(-y0, 0) + src.shape[0], max(-x0, 0):max(-x0, 0) + src.shape[1]] = src
    warped_crop = label(zoom(canvas, Z), f"style scaled sx={sx} sy={sy}, eye aligned, x4", (4, 14))
    flipped = label(zoom(cv2.flip(crop(style_img[ROCOCO], ZOOM_CROP_STYLE), 1), Z), "style crop flipped horizontally, x4", (4, 14))
    inp = label(zoom(crop(frame("input", "cows", None, 0), ZOOM_CROP_FRAME), Z), "input cows f0 (same crop), x4", (4, 14))
    panel_a = hstack([sty_full, sty_crop, frag, frag_mean, frag_blend, warped_crop, flipped, inp])
    txt = np.full((150, panel_a.shape[1], 3), (30, 30, 30), np.uint8)
    lines = [
        "Landmarks (style px -> frame px): " + "; ".join(f"{k} {v['style']}->{v['frame']}" for k, v in L.items()),
        "Ratios frame/style: " + ", ".join(f"{k}={v}" for k, v in ratios.items()) + "  (read-off uncertainty ~ +/-0.1; fragment is blurry)",
        "Layout: eye above nostrils above lips, iris toward frame right, face -> dark background to the right of the cheek, no second eye at x 60-90:",
        "        consistent with the un-flipped viewer's-right half of the style face cut by the left frame edge (compare with the flipped crop).",
        f"Temporal luminance std over 30 cows frames inside the eye box {EYE}: " + ", ".join(f"{k} {v['std_in_eye_box']}" for k, v in stats.items())
        + "   (whole frame: " + ", ".join(f"{k} {v['std_whole_frame']}" for k, v in stats.items()) + ")",
    ]
    for i, t in enumerate(lines):
        cv2.putText(txt, t, (8, 24 + 26 * i), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    panel_a = vstack([title_bar("A. Is it the style face? side-by-side at matched zoom (Rococo: Chardin, Portrait of a Young Girl, 1777)", panel_a.shape[1]), panel_a, txt], gap=0)
    cv2.imwrite(str(a.out / "panel_A_identity.png"), panel_a)

    # ---- Panel B: five Rococo cells --------------------------------------------------------------------------------
    rows = []
    for s in SEQS:
        cells = []
        c = crop(frame("input", s, None, 0), CORNER)
        label(c, f"{s} input f0", (4, 14))
        cells.append(c)
        for st, t in [("samam", t) for t in OTHER_T] + [("samam+blend", 15)]:
            c = crop(frame(st, s, ROCOCO, t), CORNER)
            v, (x, y) = eye[f"{s}/{st}/f{t}"]
            col = (0, 255, 0) if v >= 0.5 else (0, 165, 255) if v >= 0.4 else (128, 128, 128)
            cv2.rectangle(c, (EYE[0], EYE[1]), (EYE[2], EYE[3]), (255, 255, 0), 1)
            cv2.rectangle(c, (x, y), (x + EYE[2] - EYE[0], y + EYE[3] - EYE[1]), col, 1)
            label(c, f"{'SaMam' if st == 'samam' else '+blend'} f{t} {v:.2f} @({x},{y})", (4, 14))
            cells.append(c)
        rows.append(hstack(cells))
    panel_b = vstack([title_bar("B. Same corner (0-220 x 0-180 px) in the five Rococo cells: input f0, SaMam f0/5/10/15/20/25/29, SaMam+blend f15. cyan = eye box of cows f0 (4,22)-(60,62); green/orange/grey = best eye-template match >=0.5 / >=0.4 / lower", 2000, scale=0.5)] + rows, gap=4)
    cv2.imwrite(str(a.out / "panel_B_rococo_cells.png"), panel_b)

    # ---- Panel C: cows controls, 7 frames x 5 streams -----------------------------------------------------------------
    rows = []
    for st in ("input", "stytr2", "adain", "samam+blend", "samam"):
        cells = []
        for t in (0, 5, 10, 15, 20, 25, 29):
            c = crop(frame(st, "cows", None if st == "input" else ROCOCO, t), CORNER)
            v, (x, y) = eye[f"cows/{st}/f{t}"]
            cv2.rectangle(c, (EYE[0], EYE[1]), (EYE[2], EYE[3]), (255, 255, 0), 1)
            label(c, f"{st} f{t} {v:.2f} @({x},{y})", (4, 14))
            cells.append(c)
        rows.append(hstack(cells))
    cells = []
    for s in ("dog", "kite-surf"):
        for st in ("stytr2", "adain"):
            for t in (0, 29):
                c = crop(frame(st, s, ROCOCO, t), CORNER)
                v, (x, y) = eye[f"{s}/{st}/f{t}"]
                cv2.rectangle(c, (EYE[0], EYE[1]), (EYE[2], EYE[3]), (255, 255, 0), 1)
                label(c, f"{s} {st} f{t} {v:.2f}", (4, 14))
                cells.append(c)
    rows.append(hstack(cells[:4]))
    rows.append(hstack(cells[4:]))
    S = numbers["eye_ncc_summary_cows"]
    summary_txt = "30-frame eye-template NCC min/median/max (frames matched at the fragment position): " + "; ".join(
        f"{k} {v['min']:.2f}/{v['median']:.2f}/{v['max']:.2f} ({v['n_at_fragment_position']}/30)" for k, v in S.items())
    panel_c = vstack([title_bar("C. cows x Rococo controls: same corner, input / StyTR2 / AdaIN / SaMam+blend / SaMam, frames 0-29; last two rows: dog and kite-surf x Rococo StyTR2 / AdaIN f0, f29", 1600, scale=0.5)] + rows
                     + [title_bar(summary_txt, 1600, scale=0.45)], gap=4)
    cv2.imwrite(str(a.out / "panel_C_cows_controls.png"), panel_c)

    # ---- Panel D: other two styles ---------------------------------------------------------------------------------
    rows = []
    for sty in (CUBISM, NAIVE):
        cells = [label(cv2.resize(style_img[sty], (180, 180)), f"style: {STYLE_SHORT[sty]}", (4, 14))]
        for s in SEQS:
            try:
                c = crop(frame("samam", s, sty, 15), CORNER)
            except FileNotFoundError:
                c = np.full((180, 220, 3), 30, np.uint8)
            v, (x, y) = eye.get(f"{s}/samam/{STYLE_SHORT[sty]}/f15", (float("nan"), (0, 0)))
            label(c, f"{s} SaMam f15  eyeNCC {v:.2f}", (4, 14))
            cells.append(c)
        rows.append(hstack(cells))
    panel_d = vstack([title_bar("D. Other two styles, SaMam frame 15, same corner: no face / figure / object seen; eye-template NCC low everywhere", 1400, scale=0.5)] + rows, gap=4)
    cv2.imwrite(str(a.out / "panel_D_other_styles.png"), panel_d)

    # ---- summary figure ------------------------------------------------------------------------------------------------
    W = max(p.shape[1] for p in (panel_a, panel_b, panel_c, panel_d))
    head = title_bar("SaMam video output: face-like fragment in the top-left corner (Rococo style). Facts only; frames from the video job output and the local demo dumps; style from the 512 style pool.", W, 34, 0.6)
    summary = vstack([head, panel_a, panel_b, panel_c, panel_d], gap=10)
    cv2.imwrite(str(a.out / "fig_leakage_summary.png"), summary)

    # ---- all-frames contact sheet (cows, 5 streams x 30 frames) ----------------------------------------------------------
    sheets = []
    for st in ("input", "stytr2", "adain", "samam+blend", "samam"):
        cells = []
        for t in range(30):
            c = crop(frame(st, "cows", None if st == "input" else ROCOCO, t), (0, 0, 110, 150))
            label(c, f"f{t} {eye[f'cows/{st}/f{t}'][0]:.2f}", (2, 12), 0.4)
            cells.append(c)
        sheets.append(vstack([title_bar(f"cows x Rococo  {st}  frames 0-29, crop 0-110 x 0-150 px (number = eye-template NCC in the corner)", 15 * 116, scale=0.5),
                              hstack(cells[:15]), hstack(cells[15:])], gap=2))
    cv2.imwrite(str(a.out / "cows_allframes_contact.png"), vstack(sheets, gap=8))

    json.dump(numbers, open(a.out / "leakage_numbers.json", "w"), indent=1)
    print(json.dumps({"summary": str(a.out / "fig_leakage_summary.png"), "size": summary.shape[:2][::-1],
                      "eye_ncc_summary_cows": S, "temporal_std": stats, "ratios": ratios}, indent=1))


if __name__ == "__main__":
    main()
