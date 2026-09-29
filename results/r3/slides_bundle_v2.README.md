# SaMam final-presentation deck — bundle v2

Course project deck (AI3003 NNDL, "SaMam — Reproduction · Attribution · Ablation · Video / Efficiency"), packaged for
offline playback. `slides/` is `paper/slides` of the project repository at commit **443883c** (79 files, each verified
against the repository tree by git blob hash) plus the five mp4 clips that are not committed to git (`slides/media/*.mp4`).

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
| `slides/index.html` | the deck (single file, 39 pages, no external dependency) | git 443883c |
| `slides/src/`, `slides/tools/build.py` | page sources and the assembler (`index.html` is built from `src/`) | git |
| `slides/assets/` | figures (SVG) and the three clip posters (`poster_01/03/06.svg` = frame 0 of each clip) | git |
| `slides/media/*.mp4` | five clips (see table below) | shared machine, not in git |
| `slides/media/*.svg`, `slides/media/README.md` | still versions of the two DAVIS grids and their provenance | git |
| `slides/video.js`, `slides/video.css` | player for pages 19/20 | git |
| `slides/motion/` | Remotion source of the three animated clips (TypeScript, ~30 KB; fonts and `node_modules` are not included — render steps in `slides/motion/README.md`) | git |
| `slides/script/SCRIPT.md` | full speaker script | git |
| `slides/README.md` | deck README (structure, self-checks, page list) | git |
| `SHA256SUMS` | sha256 of every file in this zip (`cd` into the unzipped folder and run `sha256sum -c SHA256SUMS`) | this bundle |

### Clips

| file | bytes | sha256 | page |
|---|---:|---|---|
| `slides/media/01_title.mp4` | 414,060 | b3916a6c6d417ae5abf1114e55fe68aae9e803301f613089aed1b61e7f5b9416 | 1 |
| `slides/media/03_scan.mp4` | 782,038 | ff0b9560eaed2ce91d41336d3073cee000e7df67baf69bc4356ba4af2f3062dc | 4 |
| `slides/media/06_chain.mp4` | 891,618 | 7de4ce3e2c209cf7c9d3441e24e3e8e3d7d5555f9189c324becd089211fa25bc | 8 |
| `slides/media/typical_dog_naive_art_primitivism_grid.mp4` | 20,955,649 | 6295b3a1498902a0d26b69664a5ca18e5af429725cf4ec0811189b33dc7bd7c7 | 19 |
| `slides/media/exception_cows_rococo_grid.mp4` | 9,744,254 | 892071986decc508b3d537bf4838bb85965bc4253796d0501e7207a4137021dc | 20 |

The three animated clips are 1920×1080 / 30 fps H.264 (8 s, 10 s, 12 s) rendered from `slides/motion/`; the two DAVIS
grids are 856×480-cell comparison grids (input · SaMam · SaMam + flow blend · StyTR² · AdaIN) built from the video
experiment frames (provenance in `slides/media/README.md`).

## Audit (video pages audited at 0e6feb3, headless Chromium, 1920×1080 and 1280×720; 39-page pass repeated at 443883c)

Commit 443883c changes only text on pages 18, 28 and 35 (latency-ratio wording: `src/m18.html`, `src/a05.html`,
`src/a11.html`, the rebuilt `index.html`, `script/SCRIPT.md`). Every file the video pages depend on (`src/m01|m04|m08|m19|m20.html`,
`src/00-head.html`, `src/99-tail.html`, `video.js`, `video.css`, the three posters, `assets/video/manifest.js`, the five clips)
has the same git blob hash as at 0e6feb3, so the video-page audit below was not re-run; the 39-page screenshot pass was
repeated at 443883c (`shots_443883c/`: 0 failed requests, 0 console errors, 0 page errors; pages 18 / 23 / 28 / 35 read by eye).

Automated review of the five video pages (`app/lab/slides_audit/` in the repository; results
`results/r3/slides_audit/deck_0e6feb3_<WxH>_vs<1..5>/{audit,checks}.json`, harness runs `harness_0e6feb3_*`,
load-time screencasts `load_0e6feb3_*/report.json`, end-frame stills `endframe_30f3bd7_*` (pages 1/8 unchanged since),
and 39 page screenshots `shots_0e6feb3/` on the shared machine):

- start-up: `playing` 9–31 ms after the page becomes active on pages 4/8/19/20 (clips are preloaded at deck load);
  page 1 is the deck's first page, so its clip is fetched at page load — first frame 0.2–0.5 s after the page appears
  depending on machine load, with the poster (identical to frame 0) on screen from the first paint;
- load-time screencast (every compositor frame): opened on page 1 and deep-linked to page 8 the fallback layer never
  shows, the poster → frame 0 hand-over differs by < 1/255 mean, the clip then plays; `?novideo` plays the CSS title
  animation; with a clip file removed the fallback appears right after the `error` event;
- controls hidden, no `controls` attribute, pointer events off on the player pages;
- geometry: clip boxes inside their frames, zero overlap with tags / speaker label / pager / sources line;
  object-fit `cover` crop bands: page 1 shows source rows 124–761 of the 1080-row clip (letters + subtitle complete),
  page 8 rows 288–925 (all four candidate rows and their verdict stamps), page 4 rows 7–1073;
- loop boundary: no black frame, seek gap 0–2 ms, media clock continuous;
- leaving a page pauses the clip (checked 0.4 s and 1.5 s after the key), returning restarts it from 0;
- posters: `poster_01/03/06.svg` equal frame 0 of their clips (mean abs. difference 0.8 / 4.0 / 2.6 on a 0–255 scale);
- all 39 pages screenshot with clips enabled, at 0e6feb3 and again at 443883c: 0 failed requests, 0 console errors.

Known behaviour (by design of the title clip): its first 0.4 s show only the background grid before the letters drop,
so on page 1 the viewer sees the grid for the load time plus ≈0.4 s before the animation starts.
