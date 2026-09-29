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
  const window_stats = true, stats = [];
  const only = process.env.PAGES ? new Set(process.env.PAGES.split(',').map(Number)) : null;
  for (let i = 0; i < n; i++) {
    if (only && !only.has(i + 1)) continue;
    await page.evaluate(i => window.DECK.go(i), i);
    await page.waitForTimeout(1300);
    await page.evaluate(() => { document.querySelectorAll('.slide.active .frag').forEach(f => f.classList.add('on')); document.querySelectorAll('.slide.active .cu').forEach(c => { c.textContent = (parseFloat(c.dataset.v) >= 10000 ? String(Math.round(c.dataset.v)) : parseFloat(c.dataset.v).toFixed(+c.dataset.d || 0)); c.dataset.done = 1; }); });
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `${outDir}/s${String(i + 1).padStart(2, '0')}.png` });
    if (window_stats) { const st = await page.evaluate(i => window.DECK.stats ? window.DECK.stats(i) : null, i); if (st) stats.push(st); }
  }
  if (stats.length) {
    const lim = (st) => (st.appendix ? 9e9 : (st.page === 1 || st.page === main) ? 60 : 120);
    const rows = stats.map(st => {
      const flags = [];
      if (!st.appendix) {
        if (st.chars > lim(st)) flags.push('字数>' + lim(st));
        if (st.title > 18) flags.push('标题>18');
        if (st.bullets.length > 3) flags.push('要点>3');
        if (st.bullets.some(b => b > 16)) flags.push('要点>16字');
        if (st.minFont !== null && st.minFont < 40) flags.push('正文<40px');
        if (st.minTable !== null && st.minTable > 36) flags.push('表>36px');
        if (st.tableCols > 4 || st.tableRows > 5) flags.push('表>4×5');
        if (st.minSrc !== null && st.minSrc < 28) flags.push('来源行<28px');
      }
      return [st.appendix ? 'A' + (st.page - main) : String(st.page), st.chars.toFixed(1), st.cjk + '+' + st.other, st.title, st.bullets.length ? st.bullets.map(b => b.toFixed(0)).join('/') : '-', st.minFont ?? '-', st.minTable ?? '-', st.minSrc ?? '-', st.tableCols ? st.tableCols + '×' + st.tableRows : '-', flags.join(' ') || 'ok'].join('\t');
    });
    const head = ['页', '字数(全角1/ASCII .5)', '中文+其他', '标题', '要点字数', '正文最小px', '表最小px', '来源行px', '表', '判定'].join('\t');
    console.log(head); rows.forEach(r => console.log(r));
    require('fs').writeFileSync(`${outDir}/stats.tsv`, head + '\n' + rows.join('\n') + '\n');
  }
  console.log('slides', n, 'errors', errs.length); errs.forEach(e => console.log(e));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
