// Screenshot every page and run the word-count self-check (DECK.stats): node tools/shot.js [outDir] [query]  (env PAGES=1,2 NOSHOT=1 TEXT=1 CHROME=/path/to/chromium); exit 2 when a page fails
const { chromium } = require('playwright');
(async () => {
  const outDir = process.argv[2] || 'shots';
  const url = 'file://' + require('path').resolve(__dirname, '..', 'index.html') + (process.argv[3] || '?novideo');
  require('fs').mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.CHROME || undefined, args: ['--no-sandbox', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  const errs = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errs.push(m.type() + ': ' + m.text()); });
  page.on('pageerror', e => errs.push('pageerror: ' + e.message));
  page.on('requestfailed', r => errs.push('reqfail: ' + r.url()));
  await page.goto(url);
  await page.waitForTimeout(800);
  const n = await page.evaluate(() => window.DECK.count);
  const main = await page.evaluate(() => window.DECK.main || window.DECK.count);
  const stats = [];
  const only = process.env.PAGES ? new Set(process.env.PAGES.split(',').map(Number)) : null;
  for (let i = 0; i < n; i++) {
    if (only && !only.has(i + 1)) continue;
    await page.evaluate(i => window.DECK.go(i), i);
    await page.waitForTimeout(1300);
    await page.evaluate(() => { document.querySelectorAll('.slide.active .frag').forEach(f => f.classList.add('on')); document.querySelectorAll('.slide.active .cu').forEach(c => { c.textContent = (parseFloat(c.dataset.v) >= 10000 ? String(Math.round(c.dataset.v)) : parseFloat(c.dataset.v).toFixed(+c.dataset.d || 0)); c.dataset.done = 1; }); });
    await page.waitForTimeout(1500);
    if (!process.env.NOSHOT) await page.screenshot({ path: `${outDir}/s${String(i + 1).padStart(2, '0')}.png` });
    const st = await page.evaluate(i => window.DECK.stats(i), i); stats.push(st);
  }
  const head = ['page', 'words', 'limit', 'title words', 'bullet words', 'cjk', 'min body px', 'min table px', 'min src px', 'table', 'verdict'].join('\t');
  const rows = stats.map(st => [st.appendix ? (st.label || 'A' + (st.page - main)) : String(st.page), st.words, st.appendix ? '-' : st.limit, st.titleWords, st.bullets.length ? st.bullets.join('/') : '-', st.cjk, st.minFont ?? '-', st.minTable ?? '-', st.minSrc ?? '-', st.tableCols ? st.tableCols + 'x' + st.tableRows : '-', st.bad.length ? 'FAIL ' + st.bad.join('; ') : 'ok'].join('\t'));
  console.log(head); rows.forEach(r => console.log(r));
  require('fs').writeFileSync(`${outDir}/stats.tsv`, head + '\n' + rows.join('\n') + '\n');
  if (process.env.TEXT) stats.forEach(st => console.log(st.page, '|', st.text));
  console.log('slides', n, 'main', main, 'errors', errs.length); errs.forEach(e => console.log(e));
  await browser.close();
  process.exit(stats.some(st => st.bad.length) ? 2 : 0);
})().catch(e => { console.error(e); process.exit(1); });
