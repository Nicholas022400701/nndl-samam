# motion/ · Remotion clips for the defence deck

Three stand-alone compositions plus one combined composition (1920×1080 · 30 fps · H.264 · muted). Rendered files go to `../media/` and are attached to pages 1 / 4 / 8 by `../assets/video/manifest.js`; when a file is missing the page falls back to its CSS/SVG animation, so **the mp4 files are not committed** (the release zip ships them).

| Composition | Frames | Length | Content | Page |
|---|---|---|---|---|
| `Title` | 0–239 | 8 s | letters drop in, subtitle wipes in, three question stickers | 1 |
| `Scan` | 0–299 | 10 s | four-direction zigzag scan over a 6×6 patch grid | 4 |
| `Chain` | 0–359 | 12 s | attribution chain: fact bar, four candidates struck out / boxed one by one | 8 |
| `Deck` | 0–899 | 30 s | `Series`: Title → Scan → Chain, for the sharded render in the public repository; cut locally by frame range | — |

Every number on screen has the same source as `../index.html` (`results/r1/gap_attribution.md`, `results/r1/fid_n/README.md`, `paper/paper_facts.md`, `results/r3/REPORT_LAB.md`; see the comment block at the top of `src/Chain.tsx`). Change a number in `index.html` first, then here. All visible text is English (`../tools/check_cjk.py` covers `motion/src`).

## Local render

```bash
cd paper/slides/motion
npm install                       # or symlink an existing node_modules with the same Remotion version
bash tools/subset_fonts.sh        # builds public/fonts/DeckSans.otf + DeckMono.ttf (binaries are not committed)
npx remotion compositions src/index.ts
npx remotion render src/index.ts Title ../media/01_title.mp4 --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Scan  ../media/03_scan.mp4  --codec=h264 --crf=18 --muted
npx remotion render src/index.ts Chain ../media/06_chain.mp4 --codec=h264 --crf=18 --muted
```

- On a sandbox / GPU-less machine add `--gl=swangle`; without Remotion's own browser add `--browser-executable=/usr/local/bin/chromium`.
- `remotion.config.ts` hands the tsconfig straight to esbuild (`tsconfigRaw`) so the bundler never `require()`s `typescript` to read `tsconfig.json` (the TypeScript 7 preview has no `sys` API and crashes); no effect under TypeScript 5.
- Fonts: `DeckSans` = Noto Sans SC Black, **Latin + symbol subset only** (U+0020–007E plus the few symbols used on screen: ² → × · ≠ −), weight 900; `DeckMono` = Liberation Mono Bold. Both are OFL-licensed and may be redistributed with the source bundle. Impact / Arial Black are Microsoft fonts and may not be redistributed, so the clips use the heavy Noto sans instead of the deck's Impact — close, deliberately not identical. `DeckMono` is the second entry of the sans font stack so that a glyph missing from the subset falls back to it instead of a tofu box; `tools/subset_fonts.sh` asserts that every non-ASCII character in `src/*.tsx` exists in at least one of the two fonts.

## Render in the public repository (free minutes)

The private repository's Actions minutes are used up, so rendering runs in the public render-farm repository (the sample `render.yml` there is untouched; `slides.yml` was added):

1. Pack the source without `node_modules` / `out`: `tar --exclude=node_modules --exclude=out -czf /tmp/deck.tgz motion`
2. Encrypt with the key `RENDER_KEY` that exists only on the local machine and in that repository's Secrets: `openssl enc -aes-256-cbc -pbkdf2 -iter 100000 -salt -pass env:RENDER_KEY -in /tmp/deck.tgz -out /tmp/deck.enc`
3. `base64 -w0 | split -b 700000` into `slides/bundle/NN.b64`; write both fingerprints to `slides/bundle/sha256.txt` (`<sha256 enc>  enc` / `<sha256 tgz>  tgz`); push the chunks to render-farm.
4. Trigger `slides.yml` manually (input `release_tag`, e.g. `deck-2`): check (unpack, `remotion compositions` must list `Deck`) → render (2 machines × 450 frames) → assemble (concat, assert 900 frames / 1920×1080 / 30 fps, encrypt, publish a Release, delete the temporary shard Releases).
5. Fetch `<tag>.mp4.enc` → decrypt → verify against the first line of `sha256.txt` → cut by frame: `0–239 → 01_title.mp4`, `240–539 → 03_scan.mp4`, `540–899 → 06_chain.mp4` (re-encode with `-c:v libx264 -crf 18` for frame-exact cuts) → regenerate `../assets/poster_01/03/06.svg` from the last frame of each clip.

Logs print only frame counts, resolution and fingerprints; the key never appears in a repository file, a command line, a Release note or any report.
