# paper/slides/media — media directory of the video slides

The two demo videos played by the video slides (`section.slide.slide-video`; located by that class, not by page number, since the deck's page count changes) and their poster frames. The videos (mp4) are **not in the repository** and are copied into this directory before the talk; the poster SVGs are in the repository.

| File | In repo | Bytes | sha256 | Content |
|---|---|---|---|---|
| `typical_dog_naive_art_primitivism_grid.mp4` | no | 20,984,835 | `8a8a1f44606042af7063e4d8e67a05bcf21c6a377f293f3af22660d5a4b29471` | typical cell: DAVIS dog × Naive Art Primitivism, 1920×1080, H.264 yuv420p, 10 fps, 9.0 s (30 frames × 3 loops), crf 18; legend card shows the style image ("style: Rousseau, The Wedding Party") |
| `exception_cows_rococo_grid.mp4` | no | 9,767,594 | `a0b5df74dec868d1801c824f9a9581d49653848ee95bf91edd4f6250205fadfc` | exception cell: DAVIS cows × Rococo, same parameters; legend card shows the style image ("style: Chardin, Portrait of a Young Girl (1777)") |
| `typical_dog_naive_art_primitivism_grid.svg` | yes | 592,391 | `f4c6672daaa2a700cf8f91aed79e99e12c61216738dd628ed324720fb7a94ae1` | poster: frame 15 of the typical cell, JPEG q80 embedded as a data URI |
| `exception_cows_rococo_grid.svg` | yes | 501,136 | `af8b01918705327bd7730618097ed0297cc040e9f0fba1d0eaf0ffc4ddcf3af1` | poster: frame 20 of the exception cell, same format |

Revision (v3 deck): the two grid videos and both posters were re-rendered with the style-image thumbnail in the legend card (same file names, resolution, duration and frame rate; frames and numbers unchanged). Previous versions: mp4 `6295b3a1…d7c7` / `892071…21dc`, svg `fd013d…5090` / `956f33…2668`.

Origin and verification of the mp4 files: `results/r3/video_demo/README.md` (same file names, same sha256; the two "flicker" versions are not used in the slides). Backup: the group's private dataset `lab-demo-video` on the notebook platform (four mp4 files + two posters). All on-frame text of the videos and posters is English.

## Page interface (provided by index.html, consumed by video.js)

```html
<section class="slide slide-video" data-t="slide-in"
         data-video="media/typical_dog_naive_art_primitivism_grid.mp4"
         data-poster="media/typical_dog_naive_art_primitivism_grid.svg">
  <div class="video-frame"></div>   <!-- mount point: video.js puts the <video> here -->
  <p class="video-line">…</p>
</section>
```

- The current slide carries the class `active` (added when the transition starts; the outgoing slide carries `active` and `leaving` until its transition ends);
- every slide change dispatches `slidechange` on `document`, `detail = {index, el, prevEl}`;
- `window.DECK = {go, next, prev, setPrint, count, current}`; the print view is `body.print`.

## What video.js does

- For every `.slide-video` it builds `<video muted playsinline loop preload="auto" poster=data-poster disablepictureinpicture>` with `<source type="video/mp4">`; **no** `controls`, **no** `autoplay` attribute; mounted into the existing `.video-frame` (or an own `.video-frame--auto` positioned by `--video-inset`).
- Entering the slide (`el` of `slidechange`): `currentTime = 0` then `play()`, at the moment the transition starts; leaving (`prevEl`): `pause()`.
- `play()` rejected (autoplay policy): the poster stays visible, the slide gets the class `video-blocked` (hint "press any key to play" bottom right), and the next keydown / pointerdown / click retries once.
- `document.hidden` → pause; visible again on the same slide → resume. `body.print` → pause, video.css shows the poster instead.
- URL `?novideo` (deck-wide switch): no `<video>` is built, only the poster `<img>`; `prefers-reduced-motion: reduce`: the `<video>` is built but does not start by itself — poster + hint stay, the first key / click only starts the video and does not turn the page.
- Media error → the slide gets `video-failed` and the poster `<img>` replaces the video.
- Fallback: containers that do not dispatch `slidechange` work too — driven by the `active` (and not `leaving`) class; once the event has been seen only the event drives enter, the class observer only pauses when `active` is lost.
- `window.__deckVideo = {videos, log, version, noVideo, reducedMotion}`: `log` records enter / playing / firstframe (with `sinceEnterMs`) for the frame-sampling audit.

## The one override video.css applies to the container (for the deck author)

In index.html (57c8a75) `.slide-video .video-frame{left:112px;top:28px;width:1696px;height:954px;border:8px …}` under the global `box-sizing:border-box` leaves a content box of 1680×938 (ratio 1.791), so `object-fit:contain` letterboxes a 1920×1080 video by 6 px on each side. video.css sets `box-sizing:content-box; left:104px; top:20px`: the video area is exactly 1696×954 (16:9, no bars), the outer frame 1712×970 is centred, its bottom edge 990 px is above `.video-line` (top 996), and at a 1280×720 viewport the fixed-position `#spk`/`#pager` badges no longer touch it. Equivalent border-box values for index.html: `width:1712px;height:970px;left:104px;top:20px` — with those in the deck the override can be deleted.

## Frame-sampling audit

`app/lab/slides_audit/audit.cjs` (Playwright + local Chromium, index.html opened via `file://`) locates the N-th `.slide-video` section (`--video-slide N`), jumps to the slide before it with `DECK.go`, reveals that slide's `.frag` fragments, turns the page with a real ArrowRight, screenshots every 200 ms for 3 s from the `slidechange`, again across the loop boundary (8.5–9.5 s), once after leaving and once after returning; `contact_sheet.py` produces six checks and a contact sheet. Results: `results/r3/slides_audit/deck_*/` (audit.json and checks.json in the repository, PNGs not).

```
NODE_PATH=<node_modules with playwright> node app/lab/slides_audit/audit.cjs --html paper/slides/index.html \
  --width 1920 --height 1080 --video-slide 1 --avoid "#pager,#spk,#hud,.video-line,.tag,.video-frame" \
  --out results/r3/slides_audit/deck_1920x1080
python3 app/lab/slides_audit/contact_sheet.py results/r3/slides_audit/deck_1920x1080
bash app/lab/slides_audit/run_deck_audit.sh v2      # every video slide × 1920x1080 and 1280x720
```

## Reproducing the media files

See `results/r3/video_demo/README.md`: `python3 app/lab/demo_video.py select | fetch | render | poster --cells typical:15,exception:20 --quality 80 | readme`. The posters are renamed to the file names of this directory (same name as the mp4, extension .svg); their content is byte-identical to `results/r3/video_demo/poster_*.svg`.
