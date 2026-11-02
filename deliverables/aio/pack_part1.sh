#!/usr/bin/env bash
# Part 1 of the all-in-one archive (code · slides · paper), rebuilt from the current commit without any Kaggle download.
# Writes to OUT_DIR:
#   nndl-samam-allinone-part1-code-slides-paper-<sha7>.zip  working tree + the five slide mp4s + reports (PDF, DOCX) + single-file deck + demo_video
#   nndl-samam-<sha7>.bundle                                  full git history (git clone <bundle> nndl-samam)
#   SHA256SUMS.txt  README.md  notes.md
# Parts 2-4 (weights, data512) are unchanged since release allinone-39120e5 and are not rebuilt here.
# env: SRC_DIR (repo checkout, default $PWD)  OUT_DIR (default $PWD/out)  GITHUB_REPOSITORY owner/repo (set by Actions)
#      VIDEO_TAG (release that holds the five mp4s + SHA256SUMS.txt)  GH_TOKEN (gh: release download; create + upload when PUBLISH=1)
#      PUBLISH=0|1  TAG (release tag, default allinone-part1-<sha7>)  EXPECT_HTML_SHA (optional sha256 of the single-file deck; mismatch only warns)
# The zip is reproducible for a given commit + build date: entry mtimes = commit time, sorted entries, no extra attributes.
set -euo pipefail
srcDir=${SRC_DIR:-$PWD}; outDir=${OUT_DIR:-$PWD/out}; videoTag=${VIDEO_TAG:-slides-videos-20261004}
repo=${GITHUB_REPOSITORY:?GITHUB_REPOSITORY owner/repo}
aioDir=$srcDir/deliverables/aio; stage=$outDir/stage; dl=$outDir/dl
headSha=$(git -C "$srcDir" rev-parse HEAD); shortSha=${headSha:0:7}; commitTime=$(git -C "$srcDir" log -1 --format=%ct HEAD)
name=nndl-samam-allinone-part1-code-slides-paper-$shortSha; bundleName=nndl-samam-$shortSha.bundle; buildDate=$(date -u +%F)
say(){ printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
rm -rf "$stage" "$dl"; mkdir -p "$dl" "$stage/reports" "$stage/demo_video" "$stage/slides_single"
say "source $headSha ($(git -C "$srcDir" log -1 --format='%cI %s' HEAD))"
# 1 history bundle (all refs) + working tree of HEAD
git -C "$srcDir" bundle create "$outDir/$bundleName" --all >/dev/null 2>&1
git -C "$srcDir" bundle verify "$outDir/$bundleName" >/dev/null && say "bundle ok: $(stat -c %s "$outDir/$bundleName") bytes"
git -C "$srcDir" archive --format=tar --prefix=nndl-samam/ HEAD | tar -x -C "$stage"
# 2 the five slide mp4s from release $videoTag, checked against its SHA256SUMS.txt
gh release download "$videoTag" --repo "$repo" --dir "$dl" --pattern '*.mp4' --pattern 'SHA256SUMS.txt'
(cd "$dl" && sha256sum -c --quiet SHA256SUMS.txt) && say "videos verified: $(ls "$dl"/*.mp4 | wc -l) mp4 from $videoTag"
cp "$dl"/*.mp4 "$stage/nndl-samam/paper/slides/media/"
# 3 demo_video: README + posters from the repo, the two grid mp4s (the flicker renders stay on release allinone-39120e5, see README)
cp "$srcDir"/results/r3/video_demo/README.md "$srcDir"/results/r3/video_demo/poster_*.svg "$stage/demo_video/"
cp "$dl"/typical_dog_naive_art_primitivism_grid.mp4 "$dl"/exception_cows_rococo_grid.mp4 "$stage/demo_video/"
# 4 reports: the PDFs committed by paper-build-bot (named after the commit they were built from) + DOCX rendered from SCRIPT.md
buildSha=$(git -C "$srcDir" log -1 --format=%s -- paper/build/final.pdf | sed -n 's/.*PDFs from \([0-9a-f]\{7,\}\).*/\1/p'); buildSha=${buildSha:-$shortSha}
scriptSha=$(git -C "$srcDir" log -1 --format=%h --abbrev=7 -- paper/slides/script/SCRIPT.md)
cp "$srcDir/paper/build/final.pdf" "$stage/reports/final_report_$buildSha.pdf"
cp "$srcDir/paper/build/progress.pdf" "$stage/reports/progress_report_$buildSha.pdf"
python3 "$srcDir/tools/script_docx.py" "$srcDir/paper/slides/script/SCRIPT.md" "$stage/reports/SaMam_speaker_script_bilingual_$scriptSha.docx"
# 5 single-file deck, built from the staged slides (which now hold the mp4s)
htmlName=SaMam_slides_allinone_$buildDate.html
python3 "$stage/nndl-samam/paper/slides/tools/bundle_single.py" "$stage/nndl-samam/paper/slides/index.html" "$stage/slides_single/$htmlName" >/dev/null
htmlSha=$(sha256sum "$stage/slides_single/$htmlName" | cut -c1-64); say "single-file deck: $htmlName $(stat -c %s "$stage/slides_single/$htmlName") bytes sha256 $htmlSha"
[ -z "${EXPECT_HTML_SHA:-}" ] || [ "$htmlSha" = "$EXPECT_HTML_SHA" ] || say "WARNING: single-file deck differs from the verified build $EXPECT_HTML_SHA"
# 6 README (placeholders filled), MANIFEST, deterministic zip
sed -e "s|{{SHA}}|$headSha|g" -e "s|{{SHA7}}|$shortSha|g" -e "s|{{DATE}}|$buildDate|g" -e "s|{{BUILDSHA}}|$buildSha|g" \
    -e "s|{{SCRIPTSHA}}|$scriptSha|g" -e "s|{{HTML}}|$htmlName|g" -e "s|{{VIDEOTAG}}|$videoTag|g" "$aioDir/README_part1.md" >"$stage/README.md"
grep -q '{{' "$stage/README.md" && { say "unfilled placeholder in README"; exit 1; }
(cd "$stage" && find . -type f ! -name MANIFEST.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >MANIFEST.sha256)
say "staged: $(find "$stage" -type f | wc -l) files, $(du -sh "$stage" | cut -f1)"
find "$stage" -exec touch -h -d "@$commitTime" {} +
rm -f "$outDir/$name.zip"
(cd "$stage" && find . -type f | LC_ALL=C sort | zip -q -X -n .jpg:.jpeg:.png:.pth:.pt:.ckpt:.mp4:.bundle "$outDir/$name.zip" -@)
rm -rf "$stage" "$dl"
unzip -tq "$outDir/$name.zip" | tail -n 1
unzip -p "$outDir/$name.zip" README.md >"$outDir/README.md"
(cd "$outDir" && sha256sum "$name.zip" "$bundleName" >SHA256SUMS.txt && ls -l)
say "zip: $(stat -c %s "$outDir/$name.zip") bytes, $(unzip -Z1 "$outDir/$name.zip" | wc -l) entries"
{ echo "All-in-one archive, part 1 (code · slides · paper) of nndl-samam @ $headSha, built $(date -u +%FT%TZ) by the aio-part1 workflow."; echo
  echo "- \`$name.zip\` — working tree, the five slide mp4s (release \`$videoTag\`), reports (PDFs from \`$buildSha\`, speaker-script DOCX from \`$scriptSha\`), single-file deck \`$htmlName\`, demo_video. Inside: README.md (what is where) and MANIFEST.sha256 (every file)."
  echo "- \`$bundleName\` — full git history: \`git clone $bundleName nndl-samam\`."; echo "- Parts 2–4 (weights, data512) are unchanged and stay on release \`allinone-39120e5\`."; echo
  echo "Verify: \`sha256sum -c SHA256SUMS.txt\`"; echo; echo '```'; cat "$outDir/SHA256SUMS.txt"; echo '```'; } >"$outDir/notes.md"
[ "${PUBLISH:-0}" = 1 ] || exit 0
tag=${TAG:-allinone-part1-$shortSha}
gh release view "$tag" --repo "$repo" >/dev/null 2>&1 || gh release create "$tag" --repo "$repo" --target "$headSha" --title "All-in-one part 1 (code · slides · paper) $shortSha" --notes-file "$outDir/notes.md" >/dev/null
for f in "$outDir/$name.zip" "$outDir/$bundleName" "$outDir/SHA256SUMS.txt" "$outDir/README.md"; do
  for try in 1 2 3; do if gh release upload "$tag" "$f" --repo "$repo" --clobber >/dev/null; then say "uploaded $(basename "$f")"; break; fi; say "upload retry $try: $(basename "$f")"; sleep 30; done
done
gh release view "$tag" --repo "$repo" --json url,assets --jq '.url, (.assets[] | "\(.name) \(.size)")'
