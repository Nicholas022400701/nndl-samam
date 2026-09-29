"""Contact sheet + pixel checks for one audit run (reads <dir>/audit.json and the shot_*.png written by audit.cjs).

  python contact_sheet.py <audit dir> [--thumb 384] [--columns 6]

Two kinds of video slide are understood (audit.json located.kind): "slide-video" (video.js pages, poster -> <video>
mounted into .video-frame, restart from 0 on re-entry) and "vid" (the deck engine's Remotion clip boxes, object-fit
cover, played by the engine when the page is active).  Checks written to <dir>/checks.json and printed:
  (1) first frame delay  – slide-video: 'firstframe' entry of the audited slide's own entry (video.js log); both kinds: media
                           events of the recorder (playing / first presented frame, ms since the page became active) and the
                           blank-frame analysis of the per-frame luma samples (first frame that differs from the first one);
  (2) frames advance     – mean |Δ| of the video region between consecutive 'enter' shots (> 1.0/255 means a new frame);
  (3) no controls        – controls attribute / property absent (slide-video also: pointer-events none);
  (4) geometry           – video box inside its frame, no intersection with the avoid list; slide-video: 16:9 within 0.3 %;
                           vid: the visible band of the source under object-fit cover is reported (crop fraction);
  (5) loop boundary      – shots around duration ± 0.5 s: no uniform black frame (mean luma < 6 and std < 3) and currentTime moving;
  (6) paused after leave – paused flag after leaving (0.4 s and settled); playing again on return; return from 0 (< 1.5 s).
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


def first_state_with_rect(audit: dict) -> dict:
    for key in ("finalState", "afterReturnSettled", "afterEnter", "beforeLeave", "initial"):
        state = audit.get(key) or {}
        if state.get("rect") and state["rect"].get("w"):
            return state
    return audit["initial"]


def main() -> int:
    directory = Path(sys.argv[1])
    thumb = int(sys.argv[sys.argv.index("--thumb") + 1]) if "--thumb" in sys.argv else 384
    columns = int(sys.argv[sys.argv.index("--columns") + 1]) if "--columns" in sys.argv else 6
    audit = json.loads((directory / "audit.json").read_text())
    located = audit.get("located") or {}
    kind = located.get("kind") or "slide-video"
    shots = [s for s in audit["shots"] if s.get("file")]
    images = [Image.open(directory / s["file"]) for s in shots]
    previous = None
    for shot, image in zip(shots, images):
        area = region(image, shot["rect"])
        luma = 0.2126 * area[..., 0] + 0.7152 * area[..., 1] + 0.0722 * area[..., 2]
        shot["luma"] = float(luma.mean())
        shot["std"] = float(luma.std())
        shot["diff_prev"] = float(np.abs(area - previous).mean()) if previous is not None and previous.shape == area.shape else None
        previous = area
    enter = [s for s in shots if s["phase"] == "enter"]
    loop = [s for s in shots if s["phase"] == "loop"]
    left = next(s for s in shots if s["phase"] == "left")
    back = next(s for s in shots if s["phase"] == "return")
    settled = audit.get("afterLeaveSettled") or {}
    back_settled = audit.get("afterReturnSettled") or {}
    flip_at = audit.get("flipAtMs") or 0
    nth = located.get("nth")
    # the 'firstframe' entry of the audited slide's own entry (video.js log is deck-wide; the slide before the target may
    # itself be a video slide): entries at or after the flip and, when known, only this video's (located.nth − 1)
    # video.js numbers its slides among .slide-video elements only, while nth counts every video-bearing slide
    # (.vid pages included), so derive the .slide-video ordinal from the located kinds
    kinds = located.get("videoSlideKinds") or []
    sv_ordinal = sum(1 for k in kinds[:nth - 1] if k == "slide-video") if (nth and len(kinds) >= nth) else (nth - 1 if nth else None)
    first_frame_log = [e for e in audit.get("log", []) if e["event"] == "firstframe" and e.get("t", flip_at) >= flip_at - 1
                       and (sv_ordinal is None or kind != "slide-video" or e.get("slide") == sv_ordinal)]
    # recorder events (both kinds): ms since the page became active
    events = audit.get("events") or []
    rel = lambda e: round(e["t"] - flip_at)  # noqa: E731
    ev_after = [e for e in events if e["t"] >= flip_at - 1]
    playing = next((e for e in ev_after if e["ev"] == "playing"), None)
    frame = next((e for e in ev_after if e["ev"] == "frame"), None)
    has = next((e for e in events if e["ev"] == "vid_has_on"), None)
    pend = next((e for e in events if e["ev"] == "vid_pend_on"), None)   # deck >= 0e6feb3: poster (= frame 0) shown while the clip loads
    loadeddata = next((e for e in events if e["ev"] == "loadeddata"), None)
    samples = [s for s in (audit.get("lumaSamples") or []) if s.get("luma") is not None and s["t"] >= -1]
    blank = None
    if samples and kind == "vid":   # animation clips open on an empty grid; the DAVIS grids (slide-video) have no blank phase to measure
        base = samples[0]["luma"]
        nonblank = next((s for s in samples if s["luma"] > base + 2.0), None)
        # what the viewer sees before the first non-blank clip frame: the poster from the moment the page is active (pend),
        # else the video element from .has (page-load case) or from playing
        if pend is not None:
            visible_from = max(0, rel(pend))
        else:
            visible_from = rel(has) if (located.get("fromLoad") and has and has["t"] >= flip_at - 1) else (rel(playing) if playing else 0)
        blank = {"baseline_luma": base, "first_nonblank_ms_from_active": nonblank["t"] if nonblank else None,
                 "first_nonblank_mediaTime": nonblank["mediaTime"] if nonblank else None, "video_visible_from_ms": visible_from,
                 "poster_mode": pend is not None, "blank_visible_ms": (nonblank["t"] - visible_from) if nonblank else None,
                 "blank_over_500ms": bool(nonblank and nonblank["t"] - visible_from > 500), "samples": len(samples)}
    advancing = [s["diff_prev"] for s in enter[1:] if s["diff_prev"] is not None]
    monotonic = all(b["currentTimeBefore"] > a["currentTimeBefore"] for a, b in zip(enter, enter[1:]))
    first_visible = next((s["sinceFlipMs"] for s in enter if s["currentTimeBefore"] > 0), None)
    state = first_state_with_rect(audit)
    rect, frame_rect = state["rect"], state["frame"]
    ratio = rect["w"] / rect["h"] if rect["h"] else 0
    inside = rect["x"] >= frame_rect["x"] - 0.5 and rect["y"] >= frame_rect["y"] - 0.5 and rect["x"] + rect["w"] <= frame_rect["x"] + frame_rect["w"] + 0.5 and rect["y"] + rect["h"] <= frame_rect["y"] + frame_rect["h"] + 0.5
    # stage scale: the deck fits a 1920 x 1080 stage into the viewport, so CSS border widths are scaled on screen
    stage_scale = min(audit["viewport"]["width"] / 1920, audit["viewport"]["height"] / 1080) if audit.get("hasDeck") else 1.0
    overlaps = {name: {k: v for k, v in r.items() if k != "border"} for name, r in audit["geometry"]["avoid"].items() if collides(rect, r, stage_scale)}
    vw, vh = state.get("videoWidth") or 0, state.get("videoHeight") or 0
    crop = None
    if kind == "vid" and vw and vh and rect["w"] and rect["h"]:
        scale = max(rect["w"] / vw, rect["h"] / vh)
        vis_w, vis_h = rect["w"] / scale, rect["h"] / scale
        pos = (state.get("objectPosition") or "50% 50%").split()
        fy = float(pos[1].rstrip("%")) / 100 if len(pos) > 1 and pos[1].endswith("%") else 0.5
        fx = float(pos[0].rstrip("%")) / 100 if pos and pos[0].endswith("%") else 0.5
        crop = {"object_fit": state.get("objectFit"), "object_position": state.get("objectPosition"), "box_aspect": round(ratio, 3),
                "visible_source_x": [round((vw - vis_w) * fx), round((vw - vis_w) * fx + vis_w)], "visible_source_y": [round((vh - vis_h) * fy), round((vh - vis_h) * fy + vis_h)],
                "crop_fraction": round(1 - (vis_w * vis_h) / (vw * vh), 3)}
    aspect_ok = abs(ratio - 16 / 9) / (16 / 9) < 0.003 if kind == "slide-video" else True
    initial = audit["initial"]
    ctrl = {"controls_attr": state.get("hasControlsAttr", initial.get("hasControlsAttr")), "controls_prop": state.get("controls", initial.get("controls")),
            "autoplay_attr": state.get("autoplayAttr", initial.get("autoplayAttr")), "pointer_events": state.get("pointerEvents", initial.get("pointerEvents")),
            "muted": state.get("muted"), "loop": state.get("loop"), "playsinline": state.get("playsinline"), "preload": state.get("preload"), "poster": state.get("poster")}
    black = [s for s in loop if s["luma"] < 6 and s["std"] < 3]
    seek_gap = None  # loop wrap: 'seeking' (currentTime back to 0) until the next 'playing' — the frozen interval at the boundary
    for i, e in enumerate(ev_after):
        if e["ev"] == "seeking" and e.get("ct", 1) < 0.5:
            nxt = next((f for f in ev_after[i + 1:] if f["ev"] == "playing"), None)
            seek_gap = round(nxt["t"] - e["t"]) if nxt else None
            break
    return_from_zero = back["currentTimeBefore"] < 1.5
    checks = {
        "viewport": audit["viewport"], "kind": kind, "section": located.get("id"), "slide_index": audit.get("target"), "src": state.get("src"),
        "duration_s": audit.get("duration"), "from_load": bool(located.get("fromLoad")),
        "1_first_frame_ms": {"log_first_entry": first_frame_log[0]["sinceEnterMs"] if first_frame_log else None,
                              "first_shot_with_currentTime_gt_0_ms": first_visible,
                              "events": {"loadeddata": rel(loadeddata) if loadeddata else None, "vid_has": rel(has) if has else None,
                                         "playing": rel(playing) if playing else None, "first_frame_presented": rel(frame) if frame else None,
                                         "first_frame_mediaTime": frame.get("mediaTime") if frame else None},
                              "blank": blank,
                              # criterion: video.js pages log their first frame within 400 ms of the flip; clip boxes must be playing
                              # within 400 ms — except the page the deck is opened on (fromLoad): its clip is fetched at page load, so
                              # what counts is that the poster (= frame 0) is up from the moment the page is active (deck >= 0e6feb3,
                              # .pend) and the clip starts within 1.5 s; the raw latency is still reported above
                              "criterion": ("video.js firstframe <= 400 ms" if kind == "slide-video" else
                                            ("poster from <= 50 ms after active and playing <= 1500 ms (page-load case)" if (located.get("fromLoad") and pend is not None) else "playing <= 400 ms")),
                              "poster_from_ms": (max(0, rel(pend)) if pend is not None else None),
                              "pass": ((bool(first_frame_log) and first_frame_log[0]["sinceEnterMs"] <= 400) if kind == "slide-video" else
                                       ((rel(pend) <= 50 and playing is not None and rel(playing) <= 1500) if (located.get("fromLoad") and pend is not None) else (playing is not None and rel(playing) <= 400)))},
        "2_frames_advance": {"mean_abs_diff_between_consecutive_enter_shots": [round(d, 2) for d in advancing],
                              "currentTime_monotonic": monotonic, "shots_with_new_frame": sum(d > 1.0 for d in advancing),
                              # animation clips hold still for a while (title letters, chain rows): the media clock must advance
                              # between every pair of shots and at least three pairs must show a new frame (rendering not frozen)
                              "pass": monotonic and sum(d > 1.0 for d in advancing) >= 3},
        "3_no_controls": {**ctrl, "pass": not ctrl["controls_attr"] and not ctrl["controls_prop"] and (kind != "slide-video" or ctrl["pointer_events"] == "none")},
        "4_geometry": {"video_rect": rect, "frame": frame_rect, "aspect": round(ratio, 4), "inside_frame": inside,
                        "intrinsic": [vw, vh], "object_fit": state.get("objectFit"), "crop": crop,
                        "overlaps": overlaps, "pass": inside and aspect_ok and not overlaps},
        "5_loop_boundary": {"shots": [{"ms": s["sinceFlipMs"], "currentTime": round(s["currentTimeBefore"], 3), "luma": round(s["luma"], 1), "std": round(s["std"], 1), "diff_prev": None if s["diff_prev"] is None else round(s["diff_prev"], 2)} for s in loop],
                             "loop_reached": audit.get("loopReached"), "black_frames": len(black),
                             "seek_gap_ms": seek_gap,
                             "pass": not black and len({round(s["currentTimeBefore"], 2) for s in loop}) == len(loop) and bool(audit.get("loopReached", True))},
        "6_leave_return": {"paused_after_leave": left["paused"], "paused_after_leave_settled": settled.get("paused"),
                            "pause_currentTime": settled.get("currentTime"), "return_paused": back["paused"], "return_currentTime": round(back["currentTimeBefore"], 3),
                            "return_settled_currentTime": back_settled.get("currentTime"), "return_from_zero": return_from_zero,
                            "pass": bool(left["paused"] and settled.get("paused", True) and not back["paused"] and return_from_zero)},
        "console_errors": audit["consoleErrors"],
        "failed_requests": audit.get("failedRequests", []),
    }
    if kind == "vid" and not return_from_zero:
        checks["6_leave_return"]["note"] = "deck engine playVideos() resumes at the paused position (no currentTime reset)"
    checks["all_pass"] = all(v.get("pass") for k, v in checks.items() if isinstance(v, dict) and "pass" in v) and not audit.get("failedRequests")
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
    draw.text((8, 6), f"{Path(audit['html']).name} · {located.get('id')} ({kind}, {state.get('src')}) · {audit['viewport']['width']}×{audit['viewport']['height']} · {audit['chromium']} · all_pass={checks['all_pass']}", font=title_font, fill=(255, 212, 0))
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
    print(json.dumps({k: (v if k in ("all_pass", "viewport", "kind", "section") else v.get("pass")) for k, v in checks.items() if isinstance(v, dict) or k in ("all_pass", "kind", "section")}))
    print("first frame:", json.dumps(checks["1_first_frame_ms"]), "\ncontact sheet:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
