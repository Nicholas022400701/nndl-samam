#!/usr/bin/env bash
# All-in-one packer. Runs on the public scheduler runner, so the log is public: never print account names.
# env in: SRC_DIR (full checkout of this repo incl. .git), OUT_DIR, DL_DIR, KAGGLE_API_TOKEN, KAGGLE_USER,
#         GH_TOKEN (PAT with contents:write on SRC_REPO), SRC_REPO (owner/repo), TAG (optional)
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
srcDir=${SRC_DIR:-$PWD/src}; outDir=${OUT_DIR:-$PWD/out}; dlDir=${DL_DIR:-$PWD/dl}; stageDir=$outDir/stage
aioDir=$srcDir/deliverables/aio
headSha=$(git -C "$srcDir" rev-parse HEAD); shortSha=${headSha:0:7}
tag=${TAG:-allinone-$shortSha}
say(){ printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
mask(){ sed -e "s#${KAGGLE_USER}#***#g"; }
fetchDs(){ # label slug dest
  local log; log=$(mktemp)
  if ! kaggle datasets download -d "$KAGGLE_USER/$2" -p "$3" --unzip -q >"$log" 2>&1; then say "download failed: $1"; mask <"$log" | tail -n 20; rm -f "$log"; return 1; fi
  rm -f "$log"; say "fetched $1: $(find "$3" -type f | wc -l) files, $(du -sh "$3" | cut -f1)"
}
manifest(){ (cd "$1" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum >MANIFEST.sha256); }
mkdir -p "$outDir" "$dlDir" "$stageDir"
say "source $headSha"
# 0) full history as a git bundle
git -C "$srcDir" bundle create "$outDir/nndl-samam-$shortSha.bundle" --all >/dev/null 2>&1
say "bundle: $(stat -c %s "$outDir/nndl-samam-$shortSha.bundle") bytes"
# 1) part1: working tree + the deliverables that only exist as base64 text here + demo videos
p1=$stageDir/part1; repoOut=$p1/nndl-samam; mkdir -p "$p1/reports" "$p1/demo_video"
git -C "$srcDir" archive --format=tar --prefix=nndl-samam/ HEAD | tar -x -C "$p1"
for f in "$aioDir"/b64/*.b64.part00; do base=$(basename "$f" .b64.part00); cat "$aioDir/b64/$base".b64.part* | base64 -d >"$p1/reports/$base"; done
(cd "$p1/reports" && sha256sum -c --quiet "$aioDir/MANIFEST.sha256") && say "decoded deliverables verified: $(ls "$p1/reports" | wc -l) files"
for f in 01_title.mp4 03_scan.mp4 06_chain.mp4; do mv "$p1/reports/$f" "$repoOut/paper/slides/media/$f"; done
fetchDs ds1 lab-demo-video "$dlDir/lab-demo-video"
cp -a "$dlDir/lab-demo-video/." "$p1/demo_video/"
for f in typical_dog_naive_art_primitivism_grid.mp4 exception_cows_rococo_grid.mp4; do cp "$dlDir/lab-demo-video/$f" "$repoOut/paper/slides/media/$f"; done
say "slides media: $(ls "$repoOut/paper/slides/media" | wc -l) files"
cp "$aioDir/README.md" "$p1/README.md"
manifest "$p1"
(cd "$p1" && zip -qr "$outDir/nndl-samam-allinone-part1-code-slides-paper-$shortSha.zip" .)
rm -rf "$p1" "$dlDir/lab-demo-video"
# 2) part2: weights (official SaMam / evaluation nets / baselines / our checkpoints)
p2=$stageDir/part2; mkdir -p "$p2/weights"
i=2; for ds in lab-weights lab-refnets lab-ckpt-a; do fetchDs "ds$i" "$ds" "$p2/weights/$ds"; i=$((i+1)); done
manifest "$p2"
(cd "$p2" && zip -qr -0 "$outDir/nndl-samam-allinone-part2-weights-$shortSha.zip" .)
rm -rf "$p2"
# 3) part3 / part4: the 512^2 training subset, content and style halves
fetchDs ds5 lab-subset "$dlDir/lab-subset"
n=3; for sub in content style; do d=$stageDir/part$n; mkdir -p "$d/data512"; mv "$dlDir/lab-subset/data512/$sub" "$d/data512/$sub"; manifest "$d"; (cd "$d" && zip -qr -0 "$outDir/nndl-samam-allinone-part$n-data512-$sub-$shortSha.zip" .); rm -rf "$d"; n=$((n+1)); done
rm -rf "$dlDir"
# 4) publish as a release of the (private) source repository
(cd "$outDir" && sha256sum *.zip *.bundle >SHA256SUMS.txt && ls -l *.zip *.bundle SHA256SUMS.txt)
notes=$outDir/notes.md
{ echo "All-in-one archive of nndl-samam @ $headSha (built by the aio workflow, $(date -u +%FT%TZ))."; echo; echo '```'; cat "$outDir/SHA256SUMS.txt"; echo '```'; echo; echo "Restore the repository with full history: \`git clone nndl-samam-$shortSha.bundle nndl-samam\`. What is in each part: README.md inside part1. Every part carries a MANIFEST.sha256 of its files."; } >"$notes"
export GH_TOKEN
gh release view "$tag" --repo "$SRC_REPO" >/dev/null 2>&1 || gh release create "$tag" --repo "$SRC_REPO" --target "$headSha" --title "All-in-one $shortSha" --notes-file "$notes" >/dev/null
for f in "$outDir"/*.zip "$outDir"/*.bundle "$outDir/SHA256SUMS.txt"; do for try in 1 2 3; do if gh release upload "$tag" "$f" --repo "$SRC_REPO" --clobber >/dev/null; then say "uploaded $(basename "$f")"; break; fi; say "upload retry $try: $(basename "$f")"; sleep 30; done; done
gh release view "$tag" --repo "$SRC_REPO" --json url,assets --jq '.url, (.assets[] | "\(.name) \(.size)")'
