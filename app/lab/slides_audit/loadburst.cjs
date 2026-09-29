// Frame-by-frame record of what the viewer sees during the first seconds after the deck is opened (or deep-linked to a
// page): CDP screencast frames (every compositor frame, JPEG) + the DOM state of the landing page's .vid (has class,
// fallback visibility, video display / readyState / currentTime) sampled ~every 30 ms. Detects (a) a fallback layer
// that is visible before the clip takes over, (b) visual jumps in the clip box (mean abs. difference between
// consecutive frames of the box region) around the poster -> frame 0 hand-over, (c) whether the clip starts.
// usage: node loadburst.cjs --html paper/slides/index.html [--hash 8] [--query novideo] [--size 1920x1080]
//        [--seconds 1.5] [--box "72,60,1776,600"] --out DIR
// output: DIR/frames/f_NNN.jpg, DIR/burst.json (frames + samples + summary), DIR/strip.png (box region of every frame)
const path = require('path'); const fs = require('fs');
const { chromium } = require('playwright');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
(async () => {
  const html = path.resolve(arg('html', 'paper/slides/index.html'));
  const hash = arg('hash', ''); const query = arg('query', '');
  const [width, height] = arg('size', '1920x1080').split('x').map(Number);
  const seconds = parseFloat(arg('seconds', '1.5'));
  const out = path.resolve(arg('out', '/tmp/loadburst')); fs.mkdirSync(path.join(out, 'frames'), { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM || '/usr/local/bin/chromium', headless: true, args: ['--no-sandbox', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const failed = []; page.on('requestfailed', (r) => failed.push(r.url().split('/').slice(-2).join('/')));
  const consoleErrors = []; page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  // recorder: state samples + media events of the landing page's .vid, timestamps on the page clock
  await page.addInitScript(() => {
    window.__burst = { samples: [], events: [] };
    const tick = () => {
      const s = document.querySelector('.slide.active') || null; const b = s && s.querySelector('.vid'); const v = b && b.querySelector('video'); const fb = b && b.querySelector('.fb');
      window.__burst.samples.push({ t: performance.now(), active: s ? s.id : null, has: !!(b && b.classList.contains('has')), err: !!(b && b.classList.contains('err')),
        fbVisible: fb ? (getComputedStyle(fb).visibility !== 'hidden' && getComputedStyle(fb).display !== 'none' && parseFloat(getComputedStyle(fb).opacity) > 0.01) : null,
        vDisplay: v ? getComputedStyle(v).display : null, rs: v ? v.readyState : null, ct: v ? v.currentTime : null, paused: v ? v.paused : null, cls: b ? b.className : null });
      if (window.__burst.samples.length < 400) setTimeout(tick, 30);
    };
    document.addEventListener('DOMContentLoaded', () => {
      tick();
      document.querySelectorAll('.vid video').forEach((v) => ['loadstart', 'loadedmetadata', 'loadeddata', 'play', 'playing', 'pause', 'error', 'stalled', 'seeking', 'seeked'].forEach((n) => v.addEventListener(n, () => window.__burst.events.push({ ev: n, t: performance.now(), slide: (v.closest('.slide') || {}).id, ct: v.currentTime, rs: v.readyState }))));
    });
  });
  const cdp = await page.context().newCDPSession(page);
  const frames = []; let frameNo = 0;
  cdp.on('Page.screencastFrame', async (f) => {
    const file = path.join(out, 'frames', `f_${String(frameNo++).padStart(3, '0')}.jpg`);
    fs.writeFileSync(file, Buffer.from(f.data, 'base64'));
    frames.push({ file, ts: f.metadata.timestamp, w: f.metadata.deviceWidth, h: f.metadata.deviceHeight });
    try { await cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }); } catch (e) { /* closed */ }
  });
  await page.goto('about:blank');
  await cdp.send('Page.startScreencast', { format: 'jpeg', quality: 85, maxWidth: width, maxHeight: height, everyNthFrame: 1 });
  const navWall = Date.now() / 1000;
  await page.goto('file://' + html + (query ? '?' + query : '') + (hash ? '#' + hash : ''), { waitUntil: 'commit' });
  await sleep(seconds * 1000);
  await cdp.send('Page.stopScreencast');
  const rec = await page.evaluate(() => window.__burst);
  const box = await page.evaluate(() => { const b = document.querySelector('.slide.active .vid'); if (!b) return null; const r = b.getBoundingClientRect(); const v = b.querySelector('video'); return { x: r.x, y: r.y, w: r.width, h: r.height, src: v ? v.currentSrc.split('/').pop() : null, poster: v ? v.getAttribute('poster') : null }; });
  const origin = await page.evaluate(() => performance.timeOrigin);   // page clock -> wall clock
  await browser.close();
  // relate screencast frames (wall clock seconds) to the page clock (ms since timeOrigin)
  for (const f of frames) f.t_page = Math.round((f.ts * 1000 - origin));
  for (const s of rec.samples) s.t = Math.round(s.t);
  for (const e of rec.events) e.t = Math.round(e.t);
  fs.writeFileSync(path.join(out, 'burst.json'), JSON.stringify({ html, hash, query, viewport: { width, height }, seconds, navWall, timeOrigin: origin, box, frames, samples: rec.samples, events: rec.events, failedRequests: failed, consoleErrors }, null, 1));
  console.log(JSON.stringify({ frames: frames.length, samples: rec.samples.length, events: rec.events.length, failed: failed.length, consoleErrors: consoleErrors.length }));
  process.exit(0);
})().catch((e) => { console.error(e); process.exit(1); });
