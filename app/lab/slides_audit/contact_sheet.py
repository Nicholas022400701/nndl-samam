"""Contact sheet + pixel checks for one audit run (reads <dir>/audit.json and the shot_*.png written by audit.cjs).

  python contact_sheet.py <audit dir> [--thumb 384] [--columns 6]

Checks written to <dir>/checks.json and printed:
  (1) first frame delay  – 'firstframe' log entry of the audited slide's entry (ms since the slide change) and the first shot whose
                           video region differs from the poster / previous shot;
  (2) frames advance     – mean |Δ| of the video region between consecutive 'enter' shots (> 1.0/255 means a new frame);
  (3) no controls        – controls attribute absent, pointer-events none (from audit.json; the visual check is the sheet);
  (4) geometry           – video box inside the safe-area frame, 16:9 within 1 %, no intersection with the avoid list;
  (5) loop boundary      – shots at 8.5–9.5 s: none near-black (mean luminance of the video region < 8/255) and currentTime moving;
  (6) paused after leave – paused flag of the 'left' shot; currentTime reset and playing again on 'return'.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/google-noto-cjk/NotoSansSC-Bold.otf"


def region(image: Image.Image, rect: dict) -> np.ndarray:
    box = (int(rect["x"]), int(rect["y"]), int(rect["x"] + rect["w"]), int(rect["y"] + rect["h"]))
    return np.asarray(image.crop(box).convert("RGB"), dtype=np.float32)


def intersects(a: dict, b: dict) -> bool:
    return not (a["x"] + a["w"] <= b["x"] or b["x"] + b["w"] <= a["x"] or a["y"] + a["h"] <= b["y"] or b["y"] + b["h"] <= a["y"])


def collides(video: dict, other: dict, scale: float = 1.0) -> bool:
    """True when the element's painted box touches the video: a frame that merely surrounds the video (video inside its
    padding box, i.e. inside the border) does not count. ``scale`` converts the CSS border widths (stage px) into
    viewport px when the deck scales its stage."""
    if not intersects(video, other):
        return False
    top, right, bottom, left = [b * scale for b in (other.get("border") or [0, 0, 0, 0])]
    inner = {"x": other["x"] + left, "y": other["y"] + top, "w": other["w"] - left - right, "h": other["h"] - top - bottom}
    tolerance = 1.0
    inside = (video["x"] >= inner["x"] - tolerance and video["y"] >= inner["y"] - tolerance and video["x"] + video["w"] <= inner["x"] + inner["w"] + tolerance
              and video["y"] + video["h"] <= inner["y"] + inner["h"] + tolerance)
    return not inside


def main() -> int:
    directory = Path(sys.argv[1])
    thumb = int(sys.argv[sys.argv.index("--thumb") + 1]) if "--thumb" in sys.argv else 384
    columns = int(sys.argv[sys.argv.index("--columns") + 1]) if "--columns" in sys.argv else 6
    audit = json.loads((directory / "audit.json").read_text())
    shots = audit["shots"]
    images = [Image.open(directory / s["file"]) for s in shots]
    rect = audit["initial"]["rect"] if audit["initial"].get("rect") else shots[0]["rect"]
    previous = None
    for shot, image in zip(shots, images):
        area = region(image, shot["rect"])
        shot["luma"] = float((0.2126 * area[..., 0] + 0.7152 * area[..., 1] + 0.0722 * area[..., 2]).mean())
        shot["diff_prev"] = float(np.abs(area - previous).mean()) if previous is not None and previous.shape == area.shape else None
        previous = area
    enter = [s for s in shots if s["phase"] == "enter"]
    loop = [s for s in shots if s["phase"] == "loop"]
    left = next(s for s in shots if s["phase"] == "left")
    back = next(s for s in shots if s["phase"] == "return")
    settled = audit.get("afterLeaveSettled") or {}
    # the 'firstframe' entry of the audited slide's own entry: the log is deck-wide (the slide visited before the target
    # may itself be a video slide), so keep the entries logged at or after the flip and, when audit.json says which
    # video slide was audited (located.nth, 1-based = index into __deckVideo.videos), only that video's entries
    flip_at = audit.get("flipAtMs") or 0
    nth = (audit.get("located") or {}).get("nth")
    first_frame_log = [e for e in audit["log"] if e["event"] == "firstframe" and e.get("t", flip_at) >= flip_at - 1
                       and (nth is None or e.get("slide") == nth - 1)]
    advancing = [s["diff_prev"] for s in enter[1:] if s["diff_prev"] is not None]
    first_visible = next((s["sinceFlipMs"] for s in enter if s["currentTimeBefore"] > 0), None)
    ratio = rect["w"] / rect["h"] if rect["h"] else 0
    frame = audit["initial"]["frame"]
    rect = audit.get("finalState", audit["initial"])["rect"] if audit.get("finalState", {}).get("rect") else rect
    frame = audit.get("finalState", audit["initial"])["frame"] if audit.get("finalState", {}).get("frame") else frame
    ratio = rect["w"] / rect["h"] if rect["h"] else 0
    inside = rect["x"] >= frame["x"] - 0.5 and rect["y"] >= frame["y"] - 0.5 and rect["x"] + rect["w"] <= frame["x"] + frame["w"] + 0.5 and rect["y"] + rect["h"] <= frame["y"] + frame["h"] + 0.5
    rect = audit.get("finalState", audit["initial"])["rect"] if audit.get("finalState", {}).get("rect") else rect
    frame = audit.get("finalState", audit["initial"])["frame"] if audit.get("finalState", {}).get("frame") else audit["initial"]["frame"]
    # stage scale: the deck fits a 1920 x 1080 stage into the viewport, so CSS border widths are scaled on screen
    stage_scale = min(audit["viewport"]["width"] / 1920, audit["viewport"]["height"] / 1080) if audit.get("hasDeck") else 1.0
    overlaps = {name: {k: v for k, v in r.items() if k != "border"} for name, r in audit["geometry"]["avoid"].items() if collides(rect, r, stage_scale)}
    checks = {
        "viewport": audit["viewport"],
        "1_first_frame_ms": {"log_first_entry": first_frame_log[0]["sinceEnterMs"] if first_frame_log else None,
                              "first_shot_with_currentTime_gt_0_ms": first_visible, "pass": bool(first_frame_log) and first_frame_log[0]["sinceEnterMs"] <= 400},
        "2_frames_advance": {"mean_abs_diff_between_consecutive_enter_shots": [round(d, 2) for d in advancing],
                              "pass": all(d > 1.0 for d in advancing)},
        "3_no_controls": {"controls_attr": audit["initial"]["hasControlsAttr"], "controls_prop": audit["initial"]["controls"],
                           "autoplay_attr": audit["initial"]["autoplayAttr"], "pointer_events": audit["initial"]["pointerEvents"],
                           "pass": not audit["initial"]["hasControlsAttr"] and not audit["initial"]["controls"] and audit["initial"]["pointerEvents"] == "none"},
        "4_geometry": {"video_rect": rect, "safe_area": frame, "aspect": round(ratio, 4), "inside_safe_area": inside,
                        "intrinsic": [audit["initial"]["videoWidth"], audit["initial"]["videoHeight"]], "object_fit": audit["initial"]["objectFit"],
                        "overlaps": overlaps, "pass": inside and abs(ratio - 16 / 9) / (16 / 9) < 0.003 and not overlaps},
        "5_loop_boundary": {"shots": [{"ms": s["sinceFlipMs"], "currentTime": round(s["currentTimeBefore"], 3), "luma": round(s["luma"], 1), "diff_prev": None if s["diff_prev"] is None else round(s["diff_prev"], 2)} for s in loop],
                             "pass": all(s["luma"] > 8 for s in loop) and len({round(s["currentTimeBefore"], 2) for s in loop}) == len(loop)},
        "6_leave_return": {"paused_after_leave": left["paused"], "paused_after_leave_settled": settled.get("paused"),
                            "return_paused": back["paused"], "return_currentTime": round(back["currentTimeBefore"], 3),
                            "pass": left["paused"] and settled.get("paused", True) and not back["paused"] and back["currentTimeBefore"] < 1.5},
        "console_errors": audit["consoleErrors"],
        "failed_requests": audit.get("failedRequests", []),
    }
    checks["all_pass"] = all(v.get("pass") for k, v in checks.items() if isinstance(v, dict) and "pass" in v)
    (directory / "checks.json").write_text(json.dumps(checks, indent=1))
    # contact sheet
    scale = thumb / images[0].width
    th = int(images[0].height * scale)
    rows = (len(images) + columns - 1) // columns
    label_h = 44
    sheet = Image.new("RGB", (columns * thumb, rows * (th + label_h) + 40), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONT, 15)
    title_font = ImageFont.truetype(FONT, 22)
    draw.text((8, 6), f"{Path(audit['html']).name} · {audit['viewport']['width']}×{audit['viewport']['height']} · {audit['chromium']} · all_pass={checks['all_pass']}", font=title_font, fill=(255, 212, 0))
    for n, (shot, image) in enumerate(zip(shots, images)):
        x, y = (n % columns) * thumb, 40 + (n // columns) * (th + label_h)
        sheet.paste(image.resize((thumb, th), Image.BILINEAR), (x, y))
        r = shot["rect"]
        draw.rectangle([x + r["x"] * scale, y + r["y"] * scale, x + (r["x"] + r["w"]) * scale, y + (r["y"] + r["h"]) * scale], outline=(0, 255, 120), width=1)
        line1 = f"{shot['phase']} +{shot['sinceFlipMs']} ms  t={shot['currentTimeBefore']:.2f}s  {'paused' if shot['paused'] else 'playing'}"
        line2 = f"luma {shot['luma']:.0f}  Δprev {shot['diff_prev']:.1f}" if shot["diff_prev"] is not None else f"luma {shot['luma']:.0f}"
        draw.text((x + 4, y + th + 2), line1, font=font, fill=(255, 255, 255))
        draw.text((x + 4, y + th + 22), line2, font=font, fill=(180, 180, 180))
    out = directory / "contact_sheet.png"
    sheet.save(out)
    print(json.dumps({k: (v if k in ("all_pass", "viewport") else v.get("pass")) for k, v in checks.items() if isinstance(v, dict) or k == "all_pass"}))
    print("first frame ms:", checks["1_first_frame_ms"], "\ncontact sheet:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
