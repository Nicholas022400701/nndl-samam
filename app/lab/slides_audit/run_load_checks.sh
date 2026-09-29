#!/usr/bin/env bash
# What the viewer sees while the deck loads (screencast frame-by-frame, first seconds): opened on page 1, deep-linked to
# page 8 (#8), with ?novideo (CSS fallback must play), and with a clip file missing (error -> fallback). Results go to
# results/r3/slides_audit/load_<tag>_<mode>/ (frames/, burst.json, report.json, strip.png).
#   bash app/lab/slides_audit/run_load_checks.sh [tag]
set -euo pipefail
cd "$(dirname "$0")/../../.."
TAG="${1:-v2}"; DECK=paper/slides/index.html; OUT=results/r3/slides_audit
export NODE_PATH="${NODE_PATH:-/vercel/sandbox/node_modules}"
run() { # name, expect-fallback flag, loadburst args...
  local name=$1 flag=$2; shift 2
  local dir="$OUT/load_${TAG}_$name"; rm -rf "$dir"
  node app/lab/slides_audit/loadburst.cjs --html "$DECK" --out "$dir" "$@" > "$dir.log" 2>&1 || { echo "loadburst failed: $dir"; tail -3 "$dir.log"; exit 1; }
  python3 app/lab/slides_audit/burst_report.py "$dir" $flag | python3 -c 'import json,sys; s=json.load(sys.stdin); print(sys.argv[1], "pass=%s" % s["pass"], "landing", s["landing_slide"], "has@%s" % s["vid_has_at_ms"], "err@%s" % s["vid_err_at_ms"], "fb_before", s["fallback_visible_before_takeover_ms"], "fb_after", s["fallback_visible_after_takeover"], "fb_motion", s["fallback_motion_frames"], "jump_before", s["max_box_jump_before_takeover"], "jump_at", s["max_box_jump_at_takeover"], "motion@%s" % s["first_motion_after_takeover_ms"], "started", s["clip_started"], "events", s["media_events_ms"], "reqfail", len(s["failed_requests"] or []))' "$dir"
  rm -rf "$dir/frames"   # the strip keeps the box region of every frame; full frames are not kept in the repo
}
run p1 "" --seconds 1.5
run p1_720 "" --seconds 1.5 --size 1280x720
run p8_deeplink "" --hash 8 --seconds 2.0
run p1_novideo --expect-fallback --query novideo --seconds 2.5
# missing clip: rename page 1's mp4, expect error -> fallback (or the 3 s timer), then restore and verify the file
MP4=paper/slides/media/01_title.mp4; SUM=$(sha256sum "$MP4" | cut -c1-64)
mv "$MP4" "$MP4.hidden"; trap 'mv -f "$MP4.hidden" "$MP4" 2>/dev/null || true' EXIT
run p1_missing_clip --expect-fallback --seconds 3.8
mv "$MP4.hidden" "$MP4"; trap - EXIT
[ "$(sha256sum "$MP4" | cut -c1-64)" = "$SUM" ] && echo "clip restored, sha256 unchanged" || { echo "CLIP RESTORE FAILED"; exit 1; }
