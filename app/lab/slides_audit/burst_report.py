#!/usr/bin/env python3
"""Summarise a loadburst.cjs capture: per-frame mean abs. difference of the clip box (poster/fallback -> clip hand-over
jumps), fallback visibility before the clip takes over, and a strip image of the box region of every frame.
usage: burst_report.py DIR [--expect-fallback]  (writes DIR/strip.png and DIR/report.json, prints the summary)"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw

def main(d, expect_fallback=False):
    b = json.load(open(os.path.join(d, "burst.json")))
    box = b.get("box") or {"x": 72, "y": 60, "w": 1776, "h": 600}
    x0, y0, x1, y1 = int(box["x"]), int(box["y"]), int(box["x"] + box["w"]), int(box["y"] + box["h"])
    frames = sorted(b["frames"], key=lambda f: f["ts"])
    imgs, rows = [], []
    prev = None
    for f in frames:
        im = Image.open(f["file"]).convert("RGB")
        sx, sy = im.width / b["viewport"]["width"], im.height / b["viewport"]["height"]
        crop = im.crop((int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)))
        a = np.asarray(crop, dtype=np.int16)
        mad = None if prev is None else float(np.abs(a - prev).mean())
        rows.append({"file": os.path.basename(f["file"]), "t_page_ms": f["t_page"], "mad_prev": None if mad is None else round(mad, 2), "luma": round(float(a.mean()), 1)})
        imgs.append(crop.resize((444, max(1, int(444 * crop.height / crop.width)))))
        prev = a
    samples = b["samples"]; events = b["events"]
    landing = next((s["active"] for s in samples if s["active"]), None)
    t_has = next((s["t"] for s in samples if s["has"]), None)
    t_err = next((s["t"] for s in samples if s.get("err")), None)
    fb_before = [s["t"] for s in samples if s["fbVisible"] and not s["has"]]
    fb_after = [s["t"] for s in samples if s["fbVisible"] and s["has"]]
    ev = {e["ev"]: e["t"] for e in events if e.get("slide") == landing and e["ev"] in ("loadstart", "loadedmetadata", "loadeddata", "playing", "error")}
    # the deck's first paint: the leading frames show the blank document (luma 255) and then the page background
    # (luma ~238) until the landing page is painted; that first painted frame is a page paint, not a poster/clip
    # hand-over, so it and everything before it are excluded from both jump windows (rows[:first_paint + 1]).
    # If the landing page's box itself is that light (no frame below the threshold) nothing is excluded.
    first_paint = next((i for i, r in enumerate(rows) if r["luma"] < 235), None)
    skip = set(range(first_paint + 1)) if first_paint is not None else set()
    # frames around the take-over (has) and their jumps
    around = [r for i, r in enumerate(rows) if i not in skip and t_has is not None and r["mad_prev"] is not None and abs(r["t_page_ms"] - t_has) <= 250]
    max_jump_takeover = max((r["mad_prev"] for r in around), default=None)
    # frames before the take-over (after the first paint)
    before = [r for i, r in enumerate(rows) if i not in skip and t_has is not None and r["mad_prev"] is not None and r["t_page_ms"] < t_has - 30]
    max_jump_before = max((r["mad_prev"] for r in before), default=None)
    # first frame in which the box content starts moving after the take-over (letters dropping etc.)
    first_motion = next((r["t_page_ms"] for r in rows if t_has is not None and r["t_page_ms"] > t_has + 60 and (r["mad_prev"] or 0) > 1.0), None)
    playing = [s for s in samples if s["ct"] and s["ct"] > 0.05]
    # fallback animation actually moving (frames whose box changed while the fallback was the visible layer)
    fb_span = (fb_before[0], fb_before[-1]) if fb_before else None
    fb_motion = sum(1 for r, p in zip(rows[1:], rows) if fb_span and fb_span[0] <= r["t_page_ms"] <= fb_span[1] + 40 and p["luma"] < 200 and (r["mad_prev"] or 0) > 1.0)
    summary = {"dir": d, "hash": b.get("hash"), "query": b.get("query"), "landing_slide": landing, "frames": len(rows), "samples": len(samples),
               "first_frame_t_ms": rows[0]["t_page_ms"] if rows else None, "media_events_ms": ev,
               "vid_has_at_ms": t_has, "vid_err_at_ms": t_err,
               "fallback_visible_before_takeover_ms": [fb_before[0], fb_before[-1]] if fb_before else None,
               "fallback_visible_after_takeover": bool(fb_after),
               "max_box_jump_before_takeover": max_jump_before, "max_box_jump_at_takeover": max_jump_takeover,
               "first_paint_frame_index": first_paint, "first_motion_after_takeover_ms": first_motion, "clip_started": bool(playing), "fallback_motion_frames": fb_motion,
               "failed_requests": b.get("failedRequests"), "console_errors": b.get("consoleErrors"),
               "expect_fallback": expect_fallback,
               "pass": ((bool(fb_before) and fb_motion >= 3) if expect_fallback else (not fb_before and not fb_after and (max_jump_takeover is None or max_jump_takeover < 2.0) and bool(playing)))}
    # strip
    if imgs:
        cols = 6; tw, th = imgs[0].size; pad = 4
        n = len(imgs); rws = (n + cols - 1) // cols
        W = Image.new("RGB", (cols * (tw + pad) + pad, rws * (th + pad + 14) + pad), "white"); dr = ImageDraw.Draw(W)
        for i, (im, r) in enumerate(zip(imgs, rows)):
            x = pad + (i % cols) * (tw + pad); y = pad + (i // cols) * (th + pad + 14)
            W.paste(im, (x, y + 12)); dr.text((x, y), f"{r['t_page_ms']} ms  d={r['mad_prev']}", fill="black")
        W.save(os.path.join(d, "strip.png"))
    json.dump({"summary": summary, "frames": rows, "samples": samples, "events": events}, open(os.path.join(d, "report.json"), "w"), indent=1)
    print(json.dumps(summary))

if __name__ == "__main__":
    main(sys.argv[1], "--expect-fallback" in sys.argv)
