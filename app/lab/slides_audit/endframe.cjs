// End-frame / first-frame stills of the deck's .vid pages: DECK.go(slide), pause the clip, seek to the last frame
// (and to frame 0), screenshot the whole viewport and the .vid box, and report the box geometry, the object-position
// crop band (source rows/cols shown under object-fit: cover) and the box's distance to its neighbours (.sh/.sticker/.src).
// usage: node endframe.cjs --html paper/slides/index.html --slide 0 --size 1920x1080 --out results/r3/slides_audit/endframe_<sha>_1920x1080_s1
const path = require('path'); const fs = require('fs');
const { chromium } = require('playwright');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  const html = path.resolve(arg('html', 'paper/slides/index.html'));
  const slide = parseInt(arg('slide', '0'), 10);
  const [width, height] = arg('size', '1920x1080').split('x').map(Number);
  const out = path.resolve(arg('out', '/tmp/endframe')); fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/local/bin/chromium', headless: true, args: ['--no-sandbox', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const failed = []; page.on('requestfailed', (r) => failed.push(r.url()));
  await page.goto('file://' + html);
  await page.waitForFunction(() => window.DECK && window.DECK.go);
  if (slide > 0) { await page.evaluate((i) => window.DECK.go(i), slide); await sleep(2500); }
  const info = await page.evaluate(async (i) => {
    const s = document.querySelectorAll('.slide')[i]; const box = s.querySelector('.vid'); const v = box && box.querySelector('video');
    if (!v) return { error: 'no .vid video on slide ' + (i + 1) };
    const t0 = performance.now();
    while (!(v.readyState >= 2 && v.duration > 0) && performance.now() - t0 < 8000) await new Promise((r) => setTimeout(r, 50));
    v.pause();
    const seekTo = (t) => new Promise((r) => { v.addEventListener('seeked', () => r(), { once: true }); v.currentTime = t; });
    const fps = 30; const last = (Math.round(v.duration * fps) - 1) / fps + 0.001;   // centre of the last frame
    await seekTo(last);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const cs = getComputedStyle(v); const br = box.getBoundingClientRect(); const vr = v.getBoundingClientRect();
    // object-fit: cover crop band (same maths as the audit's contact sheet)
    const vw = v.videoWidth, vh = v.videoHeight; const scale = Math.max(vr.width / vw, vr.height / vh);
    const [px, py] = cs.objectPosition.split(' ').map((p) => parseFloat(p) / 100);
    const visW = vr.width / scale, visH = vr.height / scale;
    const x0 = (vw - visW) * (isNaN(px) ? 0.5 : px), y0 = (vh - visH) * (isNaN(py) ? 0.5 : py);
    const near = {};
    ['.sh', '.sticker', '.src', '.lim', '.tag', '#hud', '#pager', '#spk'].forEach((sel) => {
      const el = (s.querySelector(sel) || document.querySelector(sel)); if (!el) return; const r = el.getBoundingClientRect(); if (!r.width) return;
      near[sel] = { top: r.top, bottom: r.bottom, left: r.left, right: r.right, gap_above_box: Math.round(br.top - r.bottom), gap_below_box: Math.round(r.top - br.bottom) };
    });
    return { slide: i + 1, id: s.id, src: v.currentSrc.split('/').pop(), duration: v.duration, currentTime: v.currentTime, paused: v.paused,
             box: { x: br.x, y: br.y, w: br.width, h: br.height, bottom: br.bottom }, video: { x: vr.x, y: vr.y, w: vr.width, h: vr.height },
             objectFit: cs.objectFit, objectPosition: cs.objectPosition, intrinsic: [vw, vh],
             visible_source_x: [Math.round(x0), Math.round(x0 + visW)], visible_source_y: [Math.round(y0), Math.round(y0 + visH)], near };
  }, slide);
  if (info.error) { console.error(info.error); await browser.close(); process.exit(2); }
  await sleep(150);
  await page.screenshot({ path: path.join(out, 'end_full.png') });
  const box = page.locator('.slide.active .vid').first();
  await box.screenshot({ path: path.join(out, 'end_box.png') });
  const first = await page.evaluate(async () => {
    const v = document.querySelector('.slide.active .vid video');
    await new Promise((r) => { v.addEventListener('seeked', () => r(), { once: true }); v.currentTime = 0; });
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    return v.currentTime;
  });
  await sleep(150);
  await page.screenshot({ path: path.join(out, 'first_full.png') });
  await box.screenshot({ path: path.join(out, 'first_box.png') });
  info.firstFrameCurrentTime = first; info.viewport = { width, height }; info.failedRequests = failed;
  fs.writeFileSync(path.join(out, 'endframe.json'), JSON.stringify(info, null, 1));
  console.log(JSON.stringify({ slide: info.slide, id: info.id, src: info.src, end_t: +info.currentTime.toFixed(3), objectPosition: info.objectPosition, box: info.box, visible_source_y: info.visible_source_y, near: Object.fromEntries(Object.entries(info.near).map(([k, v]) => [k, [v.gap_above_box, v.gap_below_box]])), failed: failed.length }));
  await browser.close(); process.exit(0);
})().catch((e) => { console.error(e); process.exit(1); });
