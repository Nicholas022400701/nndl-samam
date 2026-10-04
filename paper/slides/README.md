# Final-presentation deck · SaMam reproduction / attribution / ablation / video · efficiency (AI3003 NNDL)

Brutalist HTML slides, **plain HTML/CSS/JS with zero external dependencies** (no CDN, no web fonts); plays from `file://`.
**24 talk pages (planned 14:20, five speakers = placeholders Speaker 1–5) + 17 appendix pages (A1–A16, Q&A only)**. Everything visible is English.

## 1. Playing

1. `git clone` the repository — the deck references figures with relative paths, so open it **inside the clone**.
2. Open `paper/slides/index.html` in Chrome / Edge / Chromium (Safari / Firefox work; transitions differ slightly).
3. Press `F` for full screen. The stage is a fixed 1920×1080 canvas scaled to the window; 1280×720 does not break the layout.
4. Speaker machine: open a second window and press `N` for the two-line cue plus timing (planned for this page, cumulative, elapsed). The full script lives in `script/SCRIPT.md`.

### Keys

| Key | Action |
|---|---|
| `→` `Space` `PageDown` `↓` `Enter` / click | next step (finishes the page's fragments first, then changes page); **stops on the conclusion (page 24)** |
| `←` `PageUp` `Backspace` `↑` / Shift+click | previous step |
| `Home` / `End` | title page / conclusion |
| digits (then `Enter`, or wait 0.9 s) | jump to page n — this is how the appendix (pages 25–41) is reached |
| `N` | speaker cues + timing + next title |
| `P` / `Esc` | print view (one screen per page, no motion, all fragments shown); entered automatically when the browser prints (`@page` 1920×1080) |
| `A` | autoplay (3.5 s per step, `?auto=2000` changes the interval) — for recording a backup video of the whole deck |
| `F` | full screen |
| `?` / `H` | key help |
| URL `#n` | start at page n (updated on every page change) |
| URL `?novideo` | disable all videos (CSS/SVG fallbacks only) |
| URL `?all` | show every fragment of the first page on load |
| URL `?print` | start in print view |

With `prefers-reduced-motion: reduce` every transition, fragment, counter and stroke animation becomes instant and videos do not autoplay.

## 2. Videos (`media/`; mp4 files are not committed — the release zip ships them)

| File | Used on | Owner / source |
|---|---|---|
| `media/typical_dog_naive_art_primitivism_grid.mp4` + poster `.svg` of the same name | page 19 (video page, typical clip) | delivered by the video pipeline: DAVIS dog × Naive Art Primitivism, 1920×1080 / 10 fps / 9.0 s |
| `media/exception_cows_rococo_grid.mp4` + poster `.svg` | page 20 (video page, exception clip) | same pipeline: cows × Rococo |
| `media/01_title.mp4` · `03_scan.mp4` · `06_chain.mp4` | embedded clips on pages 1 / 4 / 8 | Remotion compositions `Title` / `Scan` / `Chain` (`motion/`, rendered by GitHub Actions in a public repository) |

**Video-page interface (pages 19 / 20). Playback logic belongs to `video.js` / `video.css`; this directory only provides the container.**

```html
<section class="slide slide-video" data-video="media/<name>.mp4" data-poster="media/<name>.svg">
  <span class="tag">…</span>
  <div class="video-frame"></div>   <!-- mount point: border-box 1712×970 (16:9 + border) at left 104 / top 20, thick black border; the <video> uses object-fit:contain -->
  <p class="video-line">one line, 28 px</p> <!-- left/right 104 (1712 wide), top 996, single line with ellipsis; the video carries its own title and legend -->
</section>
```

- `index.html` links `<link rel="stylesheet" href="video.css">` in `<head>` and `<script src="video.js"></script>` at the end of `<body>`; those two files and `media/` are owned by the video pipeline.
- The slide engine dispatches `document.dispatchEvent(new CustomEvent('slidechange', {detail: {index, el, prevEl}}))` **on every page change** (once on load too, `prevEl = null`); the incoming page carries class `active` from the start of the transition and the outgoing page `leaving`. `video.js` uses these to play / pause (autoplay, no controls, loop, `data-poster` fallback when the file is missing). Public API: `window.DECK = {go, next, prev, setPrint, count, main, current, stats}`; `body.print` marks the print view. The selectors `.video-line`, `.tag`, `#hud`, `#pager`, `#spk` are stable.
- The Remotion clips on pages 1 / 4 / 8 are managed by `assets/video/manifest.js`: when a file is missing the page falls back to its CSS/SVG animation; `?novideo` disables all of them.

## 3. Remotion animations (`motion/`)

See `motion/README.md`: three compositions `Title` (8 s, page 1) / `Scan` (10 s, page 4) / `Chain` (12 s, page 8) at 1920×1080, 30 fps, H.264, muted, and one `Deck` composition that plays them in sequence for the sharded GitHub Actions render (cut locally by frame range afterwards: 0–239 / 240–539 / 540–899). All on-screen text is English and mirrors the slide it sits on; the fonts travel with the source (`tools/subset_fonts.sh` → `public/fonts/`, OFL, binaries not committed).

```bash
cd paper/slides/motion && npm install && bash tools/subset_fonts.sh
npx remotion render src/index.ts Title ../media/01_title.mp4 --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Scan  ../media/03_scan.mp4  --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Chain ../media/06_chain.mp4 --codec=h264 --crf=18 --muted
```

## 4. Sources (`src/`) and the build

`index.html` is **generated** — edit `src/`, never `index.html`:

| File | Content |
|---|---|
| `src/00-head.html` | `<head>`, all CSS, up to `<main id="deck">` |
| `src/m01.html … m24.html` | the talk, one `<section class="slide">` per file, in file-name order |
| `src/a01.html … a16.html` (+ `a08b.html`) | appendix pages; the build adds class `appx`, `data-time="0:00"`, `data-speaker="Appendix · Q&A"`, `data-alabel`/`data-anum` and the corner badge `Appendix A{n} · page {k}`; `a08b` is the continuation of A8 (same number, label "A8 (cont.)") |
| `src/99-tail.html` | HUD, help and cue overlays, fallback-animation CSS, slide engine |
| `tools/build.py` | assembles `index.html`, renumbers section ids, prints the page table and per-speaker time |
| `tools/shot.js` | renders every page to PNG with the local Chromium (fragments expanded) and prints the self-check table (see §6) |
| `tools/check_cjk.py` | fails if any visible text (HTML, SVG assets, media posters, `motion/src`) contains CJK characters; comments are exempt |
| `tools/bundle_single.py` | post-processes the built `index.html` into one offline HTML (`SaMam_slides_allinone_<date>.html`): `video.css` / `video.js` / `assets/video/manifest.js` inlined, every referenced SVG as a data URI, the five mp4 clips as base64 blocks that a bootstrap turns into `blob:` URLs before the engine runs; writes `.sha256` and `.manifest.json` next to it |
| `tools/verify_single.cjs` | offline acceptance of that file in the local Chromium: `http(s)` blocked, every request logged, all pages screenshotted with fragments expanded, images / clips / video slides checked for decode + playback, `?novideo` and the print view exercised, per-page pixel diff against the multi-file deck |

```bash
cd paper/slides
python3 tools/build.py            # -> index.html + page table
python3 tools/check_cjk.py        # --no-motion skips motion/src
node tools/shot.js                # PAGES=1,2 NOSHOT=1 TEXT=1 are optional env switches
```

## 5. Content rules (fixed by the team lead)

- **One claim per page**: title ≤ 8 words, ≤ 3 bullets of ≤ 10 words, or one figure / one small table (≤ 4 columns × 5 rows) / one set of big numbers; ≤ 60 visible words per page (≤ 30 on the title and conclusion pages; a number counts as one word). Body text ≥ 40 px, table text ≥ 32 px, caption / source line 28 px and at most one per page. Everything smaller lives in the `N` cues, `script/SCRIPT.md`, or the appendix pages (after the conclusion, outside the talk flow).
- **Every number** has a `<!-- src: repository path @commit -->` comment next to it in the source; the visible source line names only repository files and the appendix page. Wording follows the settled project vocabulary: at 512² the released x8 weights do not reproduce the paper row under any published protocol; the 256² setting is a *post-hoc protocol variant that needs the authors' confirmation*; under the same protocol SaMam wins LPIPS and is *not better* on FID / ArtFID; ablations at 2000 steps (1 % of the official schedule) are reported as trends within the three-seed range; the identity-loss reading beyond "it first breaks the symmetry" is a hypothesis, not a result; CFSD is reported as a number only.
- Names appear only on the title page (pinyin, family name first); all other pages use Speaker 1–5; no student ids, e-mail addresses or account names anywhere, including comments.
- Figures are self-contained in `assets/` (copies of `mech/figs/*` and `results/**/*.svg`, plus the comparison grids and DAVIS overviews as SVG with embedded JPEG). Zero network requests at show time.

## 6. Self-check

`node tools/shot.js` opens `index.html` with the local Chromium, expands every fragment, renders each page to `sNN.png` (PNGs are not committed) and prints one row per talk page: visible words vs limit, title words, longest bullet, CJK count, smallest body / table / source font size, table size and a verdict; it exits with code 2 when any talk page fails a rule (appendix pages have no word limit). `window.DECK.stats(i)` returns the same measurements in the browser console. Latest run: 41 pages, 0 JavaScript errors; with `?novideo` the only missing resources are `video.css` / `video.js` when they are not present in the checkout.

`node tools/audit_layout.js` (2026-09-30) measures every page's geometry in the same headless Chromium: elements outside 1920×1080, clipped or ellipsised text, figure frames whose content spills, overlapping text boxes, the gap between the body and the NOTE / source footer, missing images and title lines; it prints one row per page, writes `audit.json` and exits with code 2 on an out-of-bounds element or a negative gap (clipped text boxes, e.g. the CSS video fallbacks, are printed as warnings). Pages whose figures are not in the checkout (`assets/*.svg` built elsewhere) still get their boxes measured, but `a08` (`height:auto` image) and the video pages need the real assets.

## 7. Speakers and timing

Planned: Speaker 1 = pages 1–5 (2:25) · Speaker 2 = 6–10 (3:05) · Speaker 3 = 11–15 (3:05) · Speaker 4 = 16–21 (3:40) · Speaker 5 = 22–24 (2:05) = 14:20 (target 13:00, hard window 12–15 min, ≥ 2 min each). `data-time` per page is editable; the cue overlay recomputes the cumulative time. The script (`script/SCRIPT.md`, English with a Chinese reading version) is written against the final slide text: 2,010 words ≈ 14:21 at 140 words per minute; each page's `data-time` is that page's script time rounded to 5 s.

2026-09-30: page 21 (`src/m21.html`, Speaker 4, R3, "The static face follows the image boundary") and appendix A16 (`src/a16.html`) were added after the CPU boundary-context study (`research/cpu_leakage/REPORT.md @f37b0ec`; paper paragraph merged in 2c258fe); the old pages 21–23 became 22–24. The figure `assets/boundary_transfer_failure.svg` is an SVG with embedded JPEG built from the study's review-bundle figures by `tools/add_boundary_slide_20260930.py` (repository root); the yellow boxes are hand-drawn around the visible fragment.

2026-10-03: page 21 rewritten around the mechanism ("The static face is a scan-start artefact", `tools/rewrite_slide21_20261003.py`): the figure `assets/scan_start_face.svg` shows the four snake scans of the model, the cows × Rococo left edge, the same output with a 64-px left pad (face inside the pad) and the output after moving the start of scan 4 to the right column (face on the right edge). Numbers from `research/cpu_leakage/RESULTS_scan_boundary.md` (merge ce7ff99): pad-left moves the fragment in 9/9 face cases, the moved scan start takes the face with it in 6/9, s05 / s06 region-wide faces stay. Script §21 = 93 words (0:40); total 2,006 words ≈ 14:20. A16 unchanged.

2026-10-03 (evening): `assets/scan_start_face.svg` rebuilt by `tools/add_roll4_panel_20261003.py` with a fifth panel — the middle columns of the output after moving the start of scan 4 to the middle column, where the face is now painted (`research/cpu_leakage/RESULTS_scan_layer.md` @751599d: 7/9 face cases; the sharp left face clears in 6/6 follow cases; no single SSM module reproduces the move, 0/6). NOTE line and cues of page 21 and the caption of A16 updated; script §21 = 97 words (still 0:40); total 2,010 words ≈ 14:21. The four other panels are regenerated from the same code and inputs (id / padL via `code_scan/harness.py`, rev4 via `code_scan/swap_scan.py`), not copied from the morning build.

2026-10-04: A16 caption extended with the source-repair result (`tools/update_a16_repair_20261004.py`; numbers from `research/cpu_leakage/RESULTS_scan_repair.md` @a606291, 29 cases): a warm start of each scan from its own first segment removes 0/9 faces; warming all four scans removes 6/9 but paints 3 new faces at 2.1× time; whole-image reflect-64 removes 6/9 with no new face at 1.5× time. The 2×4 failure strip was scaled 1456×412 → 1343×380 px so the caption still fits in two lines (audit gap 14 px, 41 pages 0 flagged). Page 21, the script and A15 are unchanged; §21 (97 words) is final — no further rehearsal pass is pending.

2026-10-04 (later): page 9 bar groups reordered to SaMam x8 / StyTR² / AdaIN in both metrics (`tools/reorder_slide9_bars_20261004.py`, repository root); the previous AdaIN / SaMam x8 / StyTR² order matched neither the [click ×3] order of script §09 nor the column order of the comparison grid on the same page. Widths, values and src comments unchanged; 39 words / 60. The three Remotion clips render locally with the preinstalled Remotion 4.0.454 after `bash motion/tools/subset_fonts.sh` (240 / 300 / 360 frames); mp4 files stay out of the repository.

2026-10-04 (single-file build): `tools/bundle_single.py` + `tools/verify_single.cjs` added. `python3 tools/bundle_single.py index.html` → `SaMam_slides_allinone_2026-10-04.html`, 51,175,144 bytes, sha256 `abbe486932c579185c7e3dbed6b9f15be8312244f7b5803e5ec25ea551ad8e56`, built from this `index.html` (git blob 401e881) with the release mp4 files (sha256 as in `media/README.md` / the `slides-videos-20261004` release). Embedded: 15 SVG (4,207,436 bytes), 5 mp4 (32,704,932 bytes), 3 text files; the deck engine and `video.js` are unchanged — the bootstrap only rewrites `data-video` to a `blob:` URL (original name kept in `data-video-file`). `node tools/verify_single.cjs SaMam_slides_allinone_2026-10-04.html out index.html`: 41 pages, 0 JS errors, 0 requests besides the document, all images decoded, clips on pages 1 / 4 / 8 get `.has` and play, video slides 19 / 20 decode 1920×1080 and play from the blob, `?novideo` shows the posters, print view shows the posters; 36 non-video pages 0.000 % pixels different from the multi-file deck, the 5 video pages differ only by the frame being shown. `tools/audit_layout.js` on the single file: 41 pages, 0 flagged, per-page rows identical to the multi-file deck in the same Chromium (same two CSS-fallback warnings on pages 1 / 4). The file is not committed (51 MB); it is stored as an attachment of the Notion handover page.
