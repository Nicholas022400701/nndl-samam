// Layout audit for every page: node tools/audit_layout.js [index.html] [out.json]  (env CHROME=/path/to/chromium). Per page: elements outside 1920x1080, clipped / ellipsised text, figure frames whose content spills, overlapping text boxes (stickers / tags ignored), body bottom vs footer top (gap), missing images, title lines, .src/.lim/.qual counts. Exit 2 when any page has an out-of-bounds element or a negative gap; clipped text boxes (e.g. the CSS video fallbacks) are printed as WARN; elements hidden by an overflow-clipping ancestor (frame stacks) are ignored; inline-span overlaps across wrapped lines are reported, not failed.
const { chromium } = require('playwright');
(async () => {
  const url = 'file://' + require('path').resolve(process.argv[2] || require('path').join(__dirname, '..', 'index.html')) + '?novideo';
  const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, args: ['--no-sandbox', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto(url); await page.waitForTimeout(800);
  const n = await page.evaluate(() => window.DECK.count); const main = await page.evaluate(() => window.DECK.main || window.DECK.count);
  const out = [];
  for (let i = 0; i < n; i++) {
    await page.evaluate(i => window.DECK.go(i), i); await page.waitForTimeout(900);
    await page.evaluate(() => { document.querySelectorAll('.slide.active .frag').forEach(f => f.classList.add('on')); document.querySelectorAll('.slide.active .cu').forEach(c => { c.textContent = (parseFloat(c.dataset.v) >= 10000 ? String(Math.round(c.dataset.v)) : parseFloat(c.dataset.v).toFixed(+c.dataset.d || 0)); c.dataset.done = 1; }); });
    await page.waitForTimeout(1400);
    const r = await page.evaluate((idx) => {
      const sl = document.querySelector('.slide.active'); const W = 1920, H = 1080;
      const vis = el => { const cs = getComputedStyle(el); if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) return false; const b = el.getBoundingClientRect(); return b.width > 0 && b.height > 0; };
      const clippedAway = el => { for (let a = el.parentElement; a && a !== sl; a = a.parentElement) { const cs = getComputedStyle(a); if (cs.overflow !== 'visible' || cs.overflowX !== 'visible' || cs.overflowY !== 'visible') { const R0 = a.getBoundingClientRect(), B = el.getBoundingClientRect(); const A = { left: R0.left + parseFloat(cs.borderLeftWidth), right: R0.right - parseFloat(cs.borderRightWidth), top: R0.top + parseFloat(cs.borderTopWidth), bottom: R0.bottom - parseFloat(cs.borderBottomWidth) }; if (B.right <= A.left + 1 || B.left >= A.right - 1 || B.bottom <= A.top + 1 || B.top >= A.bottom - 1) return true; } } return false; };
      const all = [...sl.querySelectorAll('*')].filter(el => !el.closest('.notes') && el.tagName !== 'SCRIPT' && vis(el) && !clippedAway(el));
      const rect = el => { const b = el.getBoundingClientRect(); return { l: b.left, t: b.top, r: b.right, b: b.bottom }; };
      const desc = el => (el.className && typeof el.className === 'string' ? el.tagName.toLowerCase() + '.' + el.className.trim().split(/\s+/).join('.') : el.tagName.toLowerCase()) + ' "' + (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 40) + '"';
      // 1 out of bounds (ignore the slide's own decoration)
      const oob = all.filter(el => { const b = rect(el); return b.l < -1 || b.t < -1 || b.r > W + 1 || b.b > H + 1; }).map(el => desc(el) + ' ' + JSON.stringify(rect(el), (k, v) => typeof v === 'number' ? Math.round(v) : v));
      // 2 clipped / ellipsised text
      const clipped = all.filter(el => { const cs = getComputedStyle(el); const hid = /hidden|clip|auto|scroll/.test(cs.overflowX + cs.overflowY); return hid && (el.scrollWidth > el.clientWidth + 2 || el.scrollHeight > el.clientHeight + 2) && el.tagName !== 'IMG' && !el.classList.contains('fig') && !el.classList.contains('video-frame'); }).map(el => desc(el) + ` sw ${el.scrollWidth}/${el.clientWidth} sh ${el.scrollHeight}/${el.clientHeight}`);
      // figure frames whose content spills (img bigger than frame)
      const figSpill = [...sl.querySelectorAll('.fig')].filter(vis).filter(f => f.scrollWidth > f.clientWidth + 2 || f.scrollHeight > f.clientHeight + 2).map(f => desc(f) + ` sw ${f.scrollWidth}/${f.clientWidth} sh ${f.scrollHeight}/${f.clientHeight}`);
      // 3 leaf text boxes + images for overlap tests
      const leaves = all.filter(el => { if (el.tagName === 'IMG' || el.tagName === 'VIDEO' || el.tagName === 'svg') return true; if (el.closest('svg')) return false; const hasText = [...el.childNodes].some(nd => nd.nodeType === 3 && nd.textContent.trim()); return hasText; });
      const isDeco = el => !!el.closest('.sticker,.tag,.pager,.pn,.help,.deco,.stamp');
      const ov = [];
      for (let a = 0; a < leaves.length; a++) for (let b = a + 1; b < leaves.length; b++) { const A = leaves[a], B = leaves[b]; if (A.contains(B) || B.contains(A)) continue; if (isDeco(A) || isDeco(B)) continue; const ra = rect(A), rb = rect(B); const ix = Math.min(ra.r, rb.r) - Math.max(ra.l, rb.l), iy = Math.min(ra.b, rb.b) - Math.max(ra.t, rb.t); if (ix > 4 && iy > 4) ov.push(desc(A) + ' × ' + desc(B) + ` (${Math.round(ix)}×${Math.round(iy)})`); }
      // 4 body bottom vs footer top
      const body = sl.querySelector('.body'); const bodyEls = body ? [...body.querySelectorAll('*')].filter(vis).filter(el => !clippedAway(el)).filter(el => !el.closest('svg') || el.tagName === 'svg') : [];
      const bodyBottom = bodyEls.length ? Math.max(...bodyEls.map(el => rect(el).b)) : (body ? rect(body).b : null);
      const bodyRight = bodyEls.length ? Math.max(...bodyEls.map(el => rect(el).r)) : null;
      const footer = [...sl.querySelectorAll('.lim,.qual,.src,.video-line')].filter(vis); const footerTop = footer.length ? Math.min(...footer.map(el => rect(el).t)) : null;
      const gap = bodyBottom != null && footerTop != null ? Math.round(footerTop - bodyBottom) : null;
      // 5 images
      const imgs = [...sl.querySelectorAll('img')].filter(vis); const missing = imgs.filter(im => !im.naturalWidth).map(im => im.getAttribute('src'));
      // 6 structure
      const h2 = sl.querySelector('.sh h2'); const h2r = h2 ? rect(h2) : null; const h2Lines = h2 ? Math.round((h2r.b - h2r.t) / (parseFloat(getComputedStyle(h2).lineHeight))) : null;
      const srcN = sl.querySelectorAll('.src').length, limN = sl.querySelectorAll('.lim').length, qualN = sl.querySelectorAll('.qual').length;
      const bodyR = body ? rect(body) : null;
      const st = window.DECK.stats ? window.DECK.stats(idx) : null; const label = st && st.appendix ? (st.label || 'A' + (st.page - (window.DECK.main || 0))) : String(idx + 1);
      return { idx: idx + 1, label, cls: sl.className.replace('slide', '').replace(/active|entering|under|leaving/g, '').trim(), oob, clipped, figSpill, ov, bodyBottom: bodyBottom && Math.round(bodyBottom), bodyRight: bodyRight && Math.round(bodyRight), footerTop: footerTop && Math.round(footerTop), gap, missing, h2Lines, h2Left: h2r && Math.round(h2r.l), h2Top: h2r && Math.round(h2r.t), bodyLeft: bodyR && Math.round(bodyR.l), bodyTop: bodyR && Math.round(bodyR.t), srcN, limN, qualN, tag: (sl.querySelector('.tag') || {}).textContent || '' };
    }, i);
    out.push(r);
  }
  require('fs').writeFileSync(process.argv[3] || 'audit.json', JSON.stringify({ n, main, pages: out }, null, 1));
  console.log(['page', 'gap', 'oob', 'clipped', 'spill', 'overlaps', 'missing imgs', 'h2 lines'].join('\t'));
  out.forEach(p => console.log([p.label, p.gap, p.oob.length, p.clipped.length, p.figSpill.length, p.ov.length, p.missing.length, p.h2Lines].join('\t')));
  out.filter(p => p.clipped.length).forEach(p => console.log('WARN page', p.label, 'clipped:', JSON.stringify(p.clipped)));
  const bad = out.filter(p => p.oob.length || (p.gap != null && p.gap < 0));
  bad.forEach(p => console.log('FAIL page', p.label, JSON.stringify({ oob: p.oob, gap: p.gap })));
  console.log('pages', n, 'main', main, 'flagged', bad.length);
  await browser.close(); process.exit(bad.length ? 2 : 0);
})().catch(e => { console.error(e); process.exit(1); });
