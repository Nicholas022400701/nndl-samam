// Offline acceptance of the single-file deck: node tools/verify_single.cjs <deck.html> <outDir> [refDeck.html]  (env CHROME=/path/to/chrome)
// Opens the file via file:// with every network request logged, walks all pages (fragments expanded) like tools/shot.js, screenshots each page,
// checks images / the three Remotion clips / the two video slides actually decode and play, runs ?novideo and the print view, and diffs
// every page screenshot against the multi-file reference deck when one is given.
const { chromium } = require('playwright');
const fs = require('fs'), path = require('path');
const sharp = require('sharp');
const deck = path.resolve(process.argv[2]), outDir = process.argv[3] || 'verify', ref = process.argv[4] ? path.resolve(process.argv[4]) : null;
fs.mkdirSync(outDir, { recursive: true });
const expand = () => { document.querySelectorAll('.slide.active .frag').forEach(f => f.classList.add('on')); document.querySelectorAll('.slide.active .cu').forEach(c => { c.textContent = (parseFloat(c.dataset.v) >= 10000 ? String(Math.round(c.dataset.v)) : parseFloat(c.dataset.v).toFixed(+c.dataset.d || 0)); c.dataset.done = 1; }); };
const probe = () => {
  const sl = document.querySelector('.slide.active');
  const imgs = [...sl.querySelectorAll('img')].map(im => ({ ok: im.complete && im.naturalWidth > 0, w: im.naturalWidth, h: im.naturalHeight }));
  const vids = [...sl.querySelectorAll('video')].map(v => ({ box: v.closest('.vid') ? 'clip' : 'slide', has: !!(v.closest('.vid') && v.closest('.vid').classList.contains('has')), rs: v.readyState, w: v.videoWidth, h: v.videoHeight, paused: v.paused, t: v.currentTime, err: v.error ? v.error.code : null, src: (v.currentSrc || '').slice(0, 12) }));
  return { id: sl.id, imgs, vids, failed: sl.classList.contains('video-failed'), blocked: sl.classList.contains('video-blocked') };
};
async function run(url, tag, shots) {
  const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, args: ['--no-sandbox', '--allow-file-access-from-files', '--autoplay-policy=no-user-gesture-required'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.route(/^https?:/, r => r.abort()); // the deck must never touch the network
  const errs = [], reqs = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errs.push(m.type() + ': ' + m.text()); });
  page.on('pageerror', e => errs.push('pageerror: ' + e.message));
  page.on('requestfailed', r => errs.push('reqfail: ' + r.url()));
  page.on('request', r => reqs.push(r.url()));
  const t0 = Date.now();
  await page.goto(url);
  await page.waitForTimeout(1500);
  const loadMs = Date.now() - t0;
  const info = await page.evaluate(() => ({ n: window.DECK.count, main: window.DECK.main, single: window.__singleFile ? { files: window.__singleFile.files.length, urls: Object.keys(window.__singleFile.urls).length, decodeMs: window.__singleFile.decodeMs, noVideo: window.__singleFile.noVideo } : null, dcl: Math.round(performance.timing.domContentLoadedEventEnd - performance.timing.navigationStart) }));
  const pages = [];
  for (let i = 0; i < info.n; i++) {
    await page.evaluate(i => window.DECK.go(i), i);
    await page.waitForTimeout(1300);
    await page.evaluate(expand);
    await page.waitForTimeout(1500);
    const a = await page.evaluate(probe);
    if (a.vids.length) { await page.waitForTimeout(700); const b = await page.evaluate(probe); a.vids.forEach((v, k) => { v.t2 = b.vids[k].t; v.advanced = b.vids[k].t > v.t; }); }
    if (shots) await page.screenshot({ path: `${outDir}/${tag}_s${String(i + 1).padStart(2, '0')}.png` });
    pages.push(a);
  }
  const vlog = await page.evaluate(() => window.__deckVideo ? window.__deckVideo.log.map(e => e.event + (e.slide !== undefined ? '@' + e.slide : '') + (e.sinceEnterMs !== undefined ? ' +' + e.sinceEnterMs + 'ms' : '')) : null);
  await browser.close();
  return { url, loadMs, info, pages, errs, reqs, vlog };
}
(async () => {
  const main = await run('file://' + deck, 'single', true);
  const bad = [];
  const docReqs = main.reqs.filter(u => u !== 'file://' + deck && !/^(blob|data):/.test(u)); // blob:/data: fetches are in-memory, not network
  if (docReqs.length) bad.push('extra requests: ' + docReqs.join(', '));
  if (main.errs.length) bad.push('console/page errors: ' + main.errs.join(' | '));
  if (!main.info.single || main.info.single.urls !== 5) bad.push('bootstrap did not produce 5 blob URLs');
  main.pages.forEach((p, i) => {
    p.imgs.forEach((im, k) => { if (!im.ok) bad.push(`page ${i + 1}: img ${k} not loaded`); });
    p.vids.forEach((v, k) => {
      if (v.err !== null || v.rs < 2 || v.w !== 1920 || v.h !== 1080) bad.push(`page ${i + 1}: video ${k} ${JSON.stringify(v)}`);
      if (v.box === 'clip' && !v.has) bad.push(`page ${i + 1}: clip box has no .has class`);
      if (v.paused || !v.advanced) bad.push(`page ${i + 1}: video ${k} not playing (paused ${v.paused}, t ${v.t} -> ${v.t2})`);
      if (!v.src.startsWith('blob:')) bad.push(`page ${i + 1}: video ${k} src is not a blob URL (${v.src})`);
    });
    if (p.failed || p.blocked) bad.push(`page ${i + 1}: video-failed ${p.failed} video-blocked ${p.blocked}`);
  });
  const videoPages = main.pages.map((p, i) => p.vids.length ? i + 1 : 0).filter(Boolean);
  console.log(`single file: ${main.info.n} pages (${main.info.main} talk), load ${main.loadMs} ms, DOMContentLoaded ${main.info.dcl} ms, decode ${main.info.single && main.info.single.decodeMs} ms, blob URLs ${main.info.single && main.info.single.urls}`);
  console.log(`requests: ${main.reqs.length} = document + ${main.reqs.filter(u => u.startsWith('blob:')).length} blob: reads; network/file requests besides the document: ${docReqs.length}`);
  console.log(`video pages ${videoPages.join(',')}:`); main.pages.forEach((p, i) => p.vids.forEach(v => console.log(`  page ${i + 1} ${v.box} rs=${v.rs} ${v.w}x${v.h} paused=${v.paused} t=${v.t.toFixed(2)}->${v.t2.toFixed(2)} src=${v.src} has=${v.has}`)));
  console.log('images per page: ' + main.pages.map(p => p.imgs.length).join(' ') + ' | all loaded: ' + main.pages.every(p => p.imgs.every(im => im.ok)));
  console.log('video.js log: ' + (main.vlog || []).join(', '));
  // ?novideo: poster fallbacks only
  const nv = await run('file://' + deck + '?novideo', 'novideo', false);
  const nvBad = [];
  nv.pages.forEach((p, i) => { if (p.vids.some(v => v.src.startsWith('blob:'))) nvBad.push(`page ${i + 1}: blob video present under ?novideo`); p.imgs.forEach((im, k) => { if (!im.ok) nvBad.push(`page ${i + 1}: img ${k} not loaded`); }); });
  if (nv.errs.length) nvBad.push('errors: ' + nv.errs.join(' | '));
  const nvPosters = nv.pages.filter(p => p.id === 's19' || p.id === 's20').map(p => `${p.id}: ${p.imgs.length} img ok=${p.imgs.every(im => im.ok)}`);
  console.log(`?novideo: decode skipped=${nv.info.single && nv.info.single.urls === 0}, poster fallback ${nvPosters.join('; ')}, errors ${nv.errs.length}`);
  bad.push(...nvBad);
  // print view of the two video slides: poster via --poster
  {
    const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, args: ['--no-sandbox', '--allow-file-access-from-files'] });
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    await page.goto('file://' + deck + '#19'); await page.waitForTimeout(1500);
    await page.evaluate(() => window.DECK.setPrint(true)); await page.waitForTimeout(800);
    const pr = await page.evaluate(() => [...document.querySelectorAll('.slide-video')].map(s => { const f = s.querySelector('.video-frame'); const v = s.querySelector('video'); return { id: s.id, poster: (f.style.getPropertyValue('--poster') || '').slice(0, 30), videoHidden: v ? getComputedStyle(v).display === 'none' : null, paused: v ? v.paused : null }; }));
    await page.screenshot({ path: `${outDir}/single_print_s19.png` });
    console.log('print view: ' + JSON.stringify(pr));
    pr.forEach(p => { if (!p.poster.startsWith('url("data:image/svg+xml') || p.videoHidden !== true || p.paused !== true) bad.push(`print view ${p.id}: ${JSON.stringify(p)}`); });
    await browser.close();
  }
  // screenshot diff against the multi-file reference deck
  if (ref) {
    const r = await run('file://' + ref, 'ref', true);
    const rows = [];
    for (let i = 0; i < main.info.n; i++) {
      const n = String(i + 1).padStart(2, '0');
      const A = await sharp(`${outDir}/single_s${n}.png`).raw().toBuffer({ resolveWithObject: true }), B = await sharp(`${outDir}/ref_s${n}.png`).raw().toBuffer({ resolveWithObject: true });
      let diff = 0; const px = A.info.width * A.info.height, ch = A.info.channels;
      for (let p = 0; p < px; p++) { const o = p * ch; if (Math.abs(A.data[o] - B.data[o]) > 16 || Math.abs(A.data[o + 1] - B.data[o + 1]) > 16 || Math.abs(A.data[o + 2] - B.data[o + 2]) > 16) diff++; }
      rows.push({ page: i + 1, diffPct: +(100 * diff / px).toFixed(3), video: !!main.pages[i].vids.length });
    }
    const worst = rows.filter(x => !x.video && x.diffPct > 0.5);
    console.log('screenshot diff vs reference (% pixels differing, >16/255 on any channel):');
    console.log(rows.map(x => `${x.page}:${x.diffPct}${x.video ? 'v' : ''}`).join(' '));
    console.log(`non-video pages above 0.5%: ${worst.length ? JSON.stringify(worst) : 'none'}; reference errors ${r.errs.length}, reference requests ${r.reqs.length}`);
    fs.writeFileSync(`${outDir}/diff.json`, JSON.stringify(rows, null, 1));
    worst.forEach(x => bad.push(`page ${x.page}: ${x.diffPct}% pixels differ from the reference deck`));
  }
  fs.writeFileSync(`${outDir}/verify.json`, JSON.stringify({ main, nv, bad }, null, 1));
  console.log(bad.length ? 'FAIL\n' + bad.join('\n') : 'PASS');
  process.exit(bad.length ? 2 : 0);
})().catch(e => { console.error(e); process.exit(1); });
