#!/usr/bin/env bash
# Frame-sampling audit of every video-bearing page of the deck (video.js pages and the engine's Remotion clip boxes) at
# 1920x1080 and 1280x720, then the pixel checks + contact sheets; optionally the video.js harness (HARNESS=1: 1080 / 720 /
# 1080 ?noevents).
#   bash app/lab/slides_audit/run_deck_audit.sh [tag]     (tag names the result folders: results/r3/slides_audit/deck_<tag>_<WxH>_vs<N>)
# Requires: playwright in $NODE_PATH (default /vercel/sandbox/node_modules), a Chromium at $CHROMIUM (default /usr/local/bin/chromium).
set -euo pipefail
cd "$(dirname "$0")/../../.."
TAG="${1:-v2}"
DECK=paper/slides/index.html
OUT=results/r3/slides_audit
# elements the video box must not touch: the video-page furniture, the HUD, and every sibling of a clip box on its page
AVOID="${AVOID:-.tag,.video-frame,.video-line,#hud,#pager,#spk,.sh,.src,.lim,.sticker,.body > *:not(.vid),.cols > *:not(.vid)}"
export NODE_PATH="${NODE_PATH:-/vercel/sandbox/node_modules}"
LIST=$(node app/lab/slides_audit/audit.cjs --html "$DECK" --list)
COUNT=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["videoSlideCount"])' "$LIST")
echo "video-bearing pages in $DECK: $LIST"
[ "$COUNT" -gt 0 ] || { echo "no video page found"; exit 2; }
summary() {
  python3 - "$1" <<'PY'
import json, sys
d = sys.argv[1]; c = json.load(open(f"{d}/checks.json")); a = json.load(open(f"{d}/audit.json"))
loc = a.get("located", {}); ff = c["1_first_frame_ms"]; ev = ff.get("events") or {}; bl = ff.get("blank") or {}
print(f"{d}: {loc.get('id')} ({c.get('kind')}, slide {a['target'] + 1} of {loc.get('slideCount')}, {c.get('src')}) all_pass={c['all_pass']} | "
      f"first frame log {ff['log_first_entry']} ms, poster from {ff.get('poster_from_ms')} ms, playing {ev.get('playing')} ms, presented {ev.get('first_frame_presented')} ms, blank {bl.get('blank_visible_ms')} ms | "
      f"rect {[round(v, 1) for v in c['4_geometry']['video_rect'].values()]} crop {(c['4_geometry'].get('crop') or {}).get('visible_source_y')} overlaps {list(c['4_geometry']['overlaps'])} | "
      f"loop black {c['5_loop_boundary']['black_frames']} seek gap {c['5_loop_boundary']['seek_gap_ms']} ms | leave paused {c['6_leave_return']['paused_after_leave_settled']} return t={c['6_leave_return']['return_currentTime']} from0={c['6_leave_return']['return_from_zero']} | "
      f"reqfail {len(a.get('failedRequests', []))} console {len(a.get('consoleErrors', []))}")
PY
}
for size in 1920x1080 1280x720; do
  W=${size%x*}; H=${size#*x}
  for n in ${PAGES:-$(seq 1 "$COUNT")}; do   # PAGES="1 2 3" restricts to those video-bearing pages (DOM order)
    dir="$OUT/deck_${TAG}_${size}_vs${n}"
    rm -rf "$dir"
    node app/lab/slides_audit/audit.cjs --html "$DECK" --width "$W" --height "$H" --video-slide "$n" --out "$dir" --avoid "$AVOID" > "$dir.log" 2>&1 || { echo "audit failed: $dir (see $dir.log)"; tail -3 "$dir.log"; exit 1; }
    python3 app/lab/slides_audit/contact_sheet.py "$dir" > "$dir.checks.log" 2>&1
    summary "$dir"
  done
done
if [ "${HARNESS:-0}" = "1" ]; then
  HH=app/lab/slides_audit/harness.html
  for run in "1920 1080 " "1280 720 " "1920 1080 noevents"; do
    set -- $run; W=$1; H=$2; Q=${3:-}
    dir="$OUT/harness_${TAG}_${W}x${H}${Q:+_$Q}"; rm -rf "$dir"
    node app/lab/slides_audit/audit.cjs --html "$HH" --width "$W" --height "$H" --target 1 ${Q:+--query $Q} --out "$dir" > "$dir.log" 2>&1 || { echo "harness audit failed: $dir"; tail -3 "$dir.log"; exit 1; }
    python3 app/lab/slides_audit/contact_sheet.py "$dir" > "$dir.checks.log" 2>&1
    summary "$dir"
  done
fi
