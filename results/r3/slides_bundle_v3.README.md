# SaMam final-presentation deck — bundle v3

Course project deck (AI3003 NNDL, "SaMam — Reproduction · Attribution · Ablation · Video / Efficiency"), packaged for
offline playback. `slides/` is `paper/slides` of the project repository at commit **9a1f2d8** (79 files, each verified
against the repository tree by git blob hash) plus the five mp4 clips that are not committed to git (`slides/media/*.mp4`).

What changed since bundle v2 (443883c): the deck text on pages 16, 20, 23, 34 and 39 now states what the video demo shows
(SaMam has the lowest warping error *and* the highest style loss of the three networks, i.e. it stylises least; the cows ×
Rococo cell carries a static face fragment from the style portrait), the latency-ratio wording of pages 18 / 28 / 35 is
kept, and the two DAVIS grid clips on pages 19 / 20 (and their still posters) were re-rendered with the style image shown
in the legend card. Same frames, numbers, resolution, duration and frame rate as before; the three animated clips are
unchanged.

## Play

1. Unzip; keep the folder layout.
2. Open `slides/index.html` in Chrome or Edge (a `file://` URL is fine, no web server needed). Firefox plays the clips
   too; Safari is untested.
3. Keys: `→` / `Space` / `PageDown` / click = next step, `←` / `PageUp` / `Backspace` = previous, `Home` / `End`,
   digits = jump to a page, `F` = fullscreen, `N` = speaker cues, `P` = print view, `A` = autoplay, `?` = help.
   `→` stops on the conclusion (page 23); pages 24–39 are the Q&A appendix, reached by typing a page number.
4. `slides/index.html?novideo` shows the CSS/SVG fallbacks instead of the clips (for machines without video decoding).
5. Video pages: 1 (title clip), 4 (scan clip), 8 (attribution chain clip), 19 and 20 (DAVIS video stylisation grids).
   Clips are muted, loop, start from frame 0 whenever a page is entered and pause when it is left. While a clip is
   still loading its box shows the poster (= the clip's frame 0); the CSS/SVG fallback appears only if the file is
   missing or cannot be decoded, if nothing has loaded after 3 s, with `?novideo`, or in the print view.

## Contents

| path | what | from |
|---|---|---|
| `slides/index.html` | the deck (single file, 39 pages, no external dependency) | git 9a1f2d8 |
| `slides/src/`, `slides/tools/build.py` | page sources and the assembler (`index.html` is built from `src/`) | git |
| `slides/assets/` | figures (SVG) and the three clip posters (`poster_01/03/06.svg` = frame 0 of each clip) | git |
| `slides/media/*.mp4` | five clips (see table below) | shared machine, not in git |
| `slides/media/*.svg`, `slides/media/README.md` | still versions of the two DAVIS grids (v3, with the style image in the legend card) and their provenance | git |
| `slides/video.js`, `slides/video.css` | player for pages 19/20 | git |
| `slides/motion/` | Remotion source of the three animated clips (TypeScript, ~30 KB; fonts and `node_modules` are not included — render steps in `slides/motion/README.md`) | git |
| `slides/script/SCRIPT.md` | full speaker script (1914 words) | git |
| `slides/README.md` | deck README (structure, self-checks, page list) | git |
| `SHA256SUMS` | sha256 of every file in this zip (`cd` into the unzipped folder and run `sha256sum -c SHA256SUMS`) | this bundle |

### Clips

| file | bytes | sha256 | page |
|---|---:|---|---|
| `slides/media/01_title.mp4` | 414,060 | b3916a6c6d417ae5abf1114e55fe68aae9e803301f613089aed1b61e7f5b9416 | 1 |
| `slides/media/03_scan.mp4` | 782,038 | ff0b9560eaed2ce91d41336d3073cee000e7df67baf69bc4356ba4af2f3062dc | 4 |
| `slides/media/06_chain.mp4` | 891,618 | 7de4ce3e2c209cf7c9d3441e24e3e8e3d7d5555f9189c324becd089211fa25bc | 8 |
| `slides/media/typical_dog_naive_art_primitivism_grid.mp4` | 20,984,835 | 8a8a1f44606042af7063e4d8e67a05bcf21c6a377f293f3af22660d5a4b29471 | 19 |
| `slides/media/exception_cows_rococo_grid.mp4` | 9,767,594 | a0b5df74dec868d1801c824f9a9581d49653848ee95bf91edd4f6250205fadfc | 20 |

The three animated clips are 1920×1080 / 30 fps H.264 (8 s, 10 s, 12 s) rendered from `slides/motion/`; the two DAVIS
grids are 1920×1080 / 10 fps H.264 comparison grids (input · SaMam · SaMam + flow blend · StyTR² · AdaIN, 30 frames × 3
loops = 9.0 s) built from the video experiment frames, v3 with the style image in the legend card (provenance and the
previous v2 hashes in `slides/media/README.md`).

## Audit (deck 9a1f2d8, headless Chromium, 1920×1080 and 1280×720)

Compared with the last audited deck (0e6feb3, bundle v2 at 443883c) this commit changes the page CSS (`src/00-head.html`:
the second caption line of page 20), the engine's self-check (`src/99-tail.html`), pages 16 / 18 / 20 / 23 / 28 / 34 /
35 / 39, the two grid clips and their posters, `script/SCRIPT.md` and the two READMEs. Because the CSS, the engine and
two of the five clips changed, **every video page was audited again at 9a1f2d8** — nothing is carried over from v2.
Tools: `app/lab/slides_audit/` in the repository; results `results/r3/slides_audit/deck_9a1f2d8_<WxH>_vs<1..5>/{audit,checks}.json`
(+ `.log`, `.checks.log`, contact sheets on the shared machine), harness runs `harness_9a1f2d8_*`, load-time screencasts
`load_9a1f2d8_*/report.json`, 39 page screenshots `shots_9a1f2d8/` (`stats.tsv` and the log in the repository).

- five video pages × two viewports + three player-harness runs: **13 / 13 all_pass** (first frame, frames advance, no
  controls, geometry, loop boundary, leave / return);
- start-up: `playing` 3–41 ms after the page becomes active on pages 4 / 8 / 19 / 20 (clips are preloaded at deck load;
  page 19 / 20 first frame logged by video.js 3–29 ms after entry, criterion ≤ 400 ms); page 1 is the deck's first page,
  so its clip is fetched at page load — `playing` 0.16 s (1080p) / 0.46 s (720p) after the page appears, with the poster
  (identical to frame 0) on screen from the first paint;
- load-time screencast (every compositor frame; opened on page 1 at 1080p and 720p, deep-linked to page 8): the fallback
  layer never shows, the poster → frame 0 hand-over differs by 0.66 / 0.87 / 0.72 (page 1 at 1080p / 720p, page 8) mean abs. difference on a 0–255 scale, the clip then plays;
  `?novideo` plays the CSS title animation; with a clip file removed the fallback appears right after the `error` event;
- controls hidden, no `controls` attribute, pointer events off on the player pages;
- geometry: clip boxes inside their frames, zero overlap with tags / speaker label / pager / sources line and, on page 20,
  with the new second caption line; object-fit `cover` crop bands: page 1 shows source rows 124–761 of the 1080-row clip
  (letters + subtitle complete), page 8 rows 288–925 (all four candidate rows and their verdict stamps), page 4 rows 7–1073;
- loop boundary: no black frame, seek gap 0–3 ms, media clock continuous;
- leaving a page pauses the clip (checked 0.4 s and 1.5 s after the key), returning restarts it from 0;
- all 39 pages screenshot with clips enabled: 0 failed requests, 0 console errors or warnings, 0 page errors
  (`shots_9a1f2d8.log`: `errors 0`; word limits of the 23 main pages met, page 23 at its 30-word cap); pages 16 / 18 / 20 / 23 / 28 / 34 / 35 read by eye
  (style-loss fragment 1.12 / 0.83 / 0.93; 0.229; the page-20 caption lines; "ratio 0.23 vs 0.088"; 2.6× / 4.4× / 11.3×
  with their bases; the cows × Rococo box; "0.229 here (108.4 / 472.9 ms, bench medians)") — no overflow, no clipping.

Known behaviour (by design of the title clip): its first 0.4 s show only the background grid before the letters drop,
so on page 1 the viewer sees the grid for the load time plus ≈0.4 s before the animation starts.
