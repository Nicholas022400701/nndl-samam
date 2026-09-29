const { chromium } = require('playwright');
(async () => {
  const outDir = process.argv[2] || require('path').resolve(__dirname, '../shots');
  const url = 'file://' + require('path').resolve(__dirname, '../index.html') + (process.argv[3] || '?novideo');
  require('fs').mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ args: ['--no-sandbox', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  const errs = [];
  page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') errs.push(m.type() + ': ' + m.text()); });
  page.on('pageerror', e => errs.push('pageerror: ' + e.message));
  page.on('requestfailed', r => errs.push('reqfail: ' + r.url()));
  await page.goto(url);
  await page.waitForTimeout(800);
  const n = await page.evaluate(() => window.DECK.count);
  for (let i = 0; i < n; i++) {
    await page.evaluate(i => window.DECK.go(i), i);
    await page.waitForTimeout(1300);
    await page.evaluate(() => { document.querySelectorAll('.slide.active .frag').forEach(f => f.classList.add('on')); document.querySelectorAll('.slide.active .cu').forEach(c => { c.textContent = (parseFloat(c.dataset.v) >= 10000 ? String(Math.round(c.dataset.v)) : parseFloat(c.dataset.v).toFixed(+c.dataset.d || 0)); c.dataset.done = 1; }); });
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `${outDir}/s${String(i + 1).padStart(2, '0')}.png` });
  }
  console.log('slides', n, 'errors', errs.length); errs.forEach(e => console.log(e));
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
