#!/usr/bin/env bash
# Frame-sampling audit of every video slide of the deck at 1920x1080 and 1280x720, then the pixel checks + contact sheets.
#   bash app/lab/slides_audit/run_deck_audit.sh [tag]        (tag names the result folders: results/r3/slides_audit/deck_<tag>_<WxH>_vs<N>)
# Requires: playwright in $NODE_PATH (default /vercel/sandbox/node_modules), a Chromium at $CHROMIUM (default /usr/local/bin/chromium).
set -euo pipefail
cd "$(dirname "$0")/../../.."
TAG="${1:-v2}"
DECK=paper/slides/index.html
OUT=results/r3/slides_audit
AVOID="${AVOID:-.tag,.video-frame,.video-line,#hud,#pager,#spk}"
export NODE_PATH="${NODE_PATH:-/vercel/sandbox/node_modules}"
COUNT=$(grep -cE '<section[^>]*class="[^"]*(^|[[:space:]])slide-video([[:space:]]|")' "$DECK" || true)
echo "video slides in $DECK: $COUNT"
[ "$COUNT" -gt 0 ] || { echo "no .slide-video section found"; exit 2; }
for size in 1920x1080 1280x720; do
  W=${size%x*}; H=${size#*x}
  for n in $(seq 1 "$COUNT"); do
    dir="$OUT/deck_${TAG}_${size}_vs${n}"
    node app/lab/slides_audit/audit.cjs --html "$DECK" --width "$W" --height "$H" --video-slide "$n" --out "$dir" --avoid "$AVOID" > "$dir.log" 2>&1 || { echo "audit failed: $dir (see $dir.log)"; tail -3 "$dir.log"; exit 1; }
    python3 app/lab/slides_audit/contact_sheet.py "$dir" > "$dir.checks.log" 2>&1
    python3 - "$dir" <<'PY'
import json, sys
d = sys.argv[1]; c = json.load(open(f"{d}/checks.json")); a = json.load(open(f"{d}/audit.json"))
loc = a.get("located", {})
print(f"{d}: section {loc.get('id')} (slide {a['target']} of {loc.get('slideCount')}), all_pass={c['all_pass']}, first frame {c['1_first_frame_ms']['log_first_entry']} ms, "
      f"shot {c['1_first_frame_ms']['first_shot_with_currentTime_gt_0_ms']} ms, rect {[round(v, 1) for v in c['4_geometry']['video_rect'].values()]}, overlaps {list(c['4_geometry']['overlaps'])}, "
      f"failed requests {len(a.get('failedRequests', []))}")
PY
  done
done
