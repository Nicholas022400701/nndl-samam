/* Frame-sampling audit of a video slide: open the deck in a headless Chromium (Playwright), flip to the video slide
 * with the keyboard, screenshot every 200 ms for 3 s from the flip, again across the loop boundary (8.5–9.5 s), once
 * after leaving and once after re-entering; record currentTime / paused / geometry with every shot.
 *
 *   NODE_PATH=<dir with playwright> node audit.cjs --html <deck.html> --width 1920 --height 1080 --video-slide 1 \
 *        --out results/r3/slides_audit/1920x1080 [--avoid ".page-number,.frame-border,h1"] [--chromium /usr/local/bin/chromium]
 *
 * The video slide is located by its markup, not by its page number: --video-slide N takes the N-th (1-based) section
 * matching --video-selector (default ".slide-video"), so a deck that gains or loses pages needs no new arguments;
 * --target <0-based slide index> is kept as an explicit override for harnesses without the class.
 * Writes <out>/shot_*.png and <out>/audit.json (the contact sheet and the pixel checks are made by contact_sheet.py).
 */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

function arg(name, fallback) {
  const i = process.argv.indexOf('--' + name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

(async () => {
  const html = path.resolve(arg('html', 'harness.html'));
  const query = arg('query', '');                          // e.g. --query noevents (harness: class-only fallback)
  const width = parseInt(arg('width', '1920'), 10);
  const height = parseInt(arg('height', '1080'), 10);
  const targetOverride = arg('target', null);                 // explicit 0-based slide index (harness / fallback)
  const videoSlide = parseInt(arg('video-slide', '1'), 10);   // N-th video slide, 1-based, located by --video-selector
  const videoSelector = arg('video-selector', '.slide-video');
  const out = path.resolve(arg('out', `audit_${width}x${height}`));
  const avoid = arg('avoid', '.page-number,.frame-border,h1');
  const executablePath = arg('chromium', process.env.CHROMIUM || '/usr/local/bin/chromium');
  const settle = parseInt(arg('settle', '1000'), 10);
  fs.mkdirSync(out, { recursive: true });

  const browser = await chromium.launch({ executablePath, headless: true, args: ['--no-sandbox'] });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const consoleErrors = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => consoleErrors.push('pageerror: ' + e.message));
  const failedRequests = [];
  page.on('requestfailed', (r) => failedRequests.push(r.url().replace(/^file:\/\/.*?\/paper\/slides\//, '') + ' (' + ((r.failure() || {}).errorText || '') + ')'));
  await page.goto('file://' + html + (query ? '?' + query : ''));
  await page.waitForFunction(() => window.__deckVideo && window.__deckVideo.videos.length > 0, null, { timeout: 15000 });
  await sleep(settle);
  // resolve the target slide from the markup (page numbers change between deck versions; the class does not)
  const located = await page.evaluate(([selector, nth]) => {
    const slides = Array.from(document.querySelectorAll('.slide'));
    const videoSlides = slides.filter((s) => s.matches(selector));
    const section = videoSlides[nth - 1] || null;
    return { slideCount: slides.length, videoSlideCount: videoSlides.length, videoSlideIds: videoSlides.map((s) => s.id || null),
             index: section ? slides.indexOf(section) : -1, id: section ? section.id || null : null };
  }, [videoSelector, videoSlide]);
  let target;
  if (targetOverride !== null) target = parseInt(targetOverride, 10);
  else if (located.index >= 0) target = located.index;
  else { console.error(`no ${videoSelector} slide #${videoSlide} (found ${located.videoSlideCount})`); await browser.close(); process.exit(3); }
  const isLastSlide = target === located.slideCount - 1;      // leave backwards when there is no next slide
  const leaveKey = isLastSlide ? 'ArrowLeft' : 'ArrowRight';
  const returnKey = isLastSlide ? 'ArrowRight' : 'ArrowLeft';

  const probe = (index) => page.evaluate((i) => {
    const sections = document.querySelectorAll('.slide');
    const section = sections[i];
    const v = section && section.__video;
    if (!v) return { missing: true };
    const r = v.getBoundingClientRect();
    const frame = v.parentElement.getBoundingClientRect();
    return { currentTime: v.currentTime, paused: v.paused, readyState: v.readyState, ended: v.ended, muted: v.muted, loop: v.loop,
             controls: v.controls, hasControlsAttr: v.hasAttribute('controls'), autoplayAttr: v.hasAttribute('autoplay'),
             videoWidth: v.videoWidth, videoHeight: v.videoHeight, pointerEvents: getComputedStyle(v).pointerEvents,
             objectFit: getComputedStyle(v).objectFit, active: section.classList.contains('active'),
             blocked: section.classList.contains('video-blocked'), failed: section.classList.contains('video-failed'),
             rect: { x: r.x, y: r.y, w: r.width, h: r.height }, frame: { x: frame.x, y: frame.y, w: frame.width, h: frame.height },
             now: performance.now() };
  }, index);

  const shots = [];
  let counter = 0;
  async function shot(phase, t0) {
    const before = await probe(target);
    const file = `shot_${String(counter).padStart(2, '0')}_${phase}.png`;
    await page.screenshot({ path: path.join(out, file), fullPage: false });
    const after = await probe(target);
    counter += 1;
    shots.push({ file, phase, sinceFlipMs: t0 === null ? null : Math.round(before.now - t0), currentTimeBefore: before.currentTime,
                 currentTimeAfter: after.currentTime, paused: before.paused, readyState: before.readyState, active: before.active,
                 blocked: before.blocked, failed: before.failed, rect: before.rect });
    return before;
  }
  async function scheduleShots(phase, t0, startMs, endMs, stepMs) {
    for (let t = startMs; t <= endMs + 1; t += stepMs) {
      const due = t0 + t;
      const nowInPage = await page.evaluate(() => performance.now());
      if (due > nowInPage) await sleep(due - nowInPage);
      await shot(phase, t0);
    }
  }

  const initial = await probe(target);
  // arm a marker for the flip moment (performance.now() of the slidechange that lands on the target slide)
  await page.evaluate((i) => {
    window.__auditFlip = null;
    document.addEventListener('slidechange', (e) => { if (e.detail && e.detail.index === i && window.__auditFlip === null) window.__auditFlip = performance.now(); });
    // decks without the event: the flip is the moment the target gains "active" (class-only fallback of video.js)
    const section = document.querySelectorAll('.slide')[i];
    new MutationObserver(() => { if (window.__auditFlip === null && section.classList.contains('active') && !section.classList.contains('leaving')) window.__auditFlip = performance.now(); })
      .observe(section, { attributes: true, attributeFilter: ['class'] });
  }, target);
  // reach the slide before the target (DECK.go when the deck offers it, so long transitions do not queue), settle,
  // then flip with a real key press — the moment a presenter would.
  const hasDeck = await page.evaluate(() => !!(window.DECK && window.DECK.go));
  if (hasDeck && target > 0) {
    await page.evaluate((i) => window.DECK.go(i), target - 1);
    await sleep(2500);                                   // overlay transitions (tiles/blinds) take longer than 680 ms
    // reveal the previous slide's fragments first: a real presenter has clicked through them, and the deck's
    // ArrowRight handler reveals fragments before it changes slides.
    await page.evaluate((i) => { document.querySelectorAll('.slide')[i].querySelectorAll('.frag').forEach((f) => f.classList.add('on')); }, target - 1);
    await sleep(200);
    await page.keyboard.press('ArrowRight');
  } else {
    for (let k = 0; k < target; k++) { await page.keyboard.press('ArrowRight'); if (k < target - 1) await sleep(150); }
  }
  await sleep(30);
  let t0 = await page.evaluate(() => window.__auditFlip);
  for (let tries = 0; t0 === null && tries < 4; tries++) {   // a fragment still swallowed the key: press again
    await page.keyboard.press('ArrowRight'); await sleep(250);
    t0 = await page.evaluate(() => window.__auditFlip);
  }
  if (t0 === null) { console.error('the target slide never became active'); await browser.close(); process.exit(2); }
  await scheduleShots('enter', t0, 0, 3000, 200);            // 0 … 3 s
  await scheduleShots('loop', t0, 8500, 9500, 200);          // loop boundary (clip = 9.0 s)
  const beforeLeave = await probe(target);
  await page.keyboard.press(leaveKey);
  await sleep(400);
  const afterLeave = await shot('left', t0);            // 0.4 s after the key: the outgoing slide may still be animating
  await sleep(700);                                     // let the deck finish its transition (it ignores keys while busy)
  const afterLeaveSettled = await probe(target);
  await page.keyboard.press(returnKey);
  await sleep(1000);
  const afterReturn = await shot('return', t0);
  // geometry of the elements the video must not collide with (only visible ones on the active slide or outside slides);
  // we are back on the target slide and its transition has ended.
  const geometry = await page.evaluate((selectors) => {
    const rects = {};
    document.querySelectorAll(selectors).forEach((el, n) => {
      const r = el.getBoundingClientRect();
      const slide = el.closest('.slide');
      const style = getComputedStyle(el);
      const visible = r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
      if (visible && (slide === null || slide.classList.contains('active'))) {
        rects[(el.id ? '#' + el.id : el.className || el.tagName) + '#' + n] = { x: r.x, y: r.y, w: r.width, h: r.height,
          border: [style.borderTopWidth, style.borderRightWidth, style.borderBottomWidth, style.borderLeftWidth].map(parseFloat) };
      }
    });
    return { viewport: { w: innerWidth, h: innerHeight }, avoid: rects };
  }, avoid);
  const finalState = await probe(target);
  const log = await page.evaluate(() => window.__deckVideo.log);
  const summary = { html, viewport: { width, height }, target, located: { ...located, selector: videoSelector, nth: videoSlide, override: targetOverride !== null, leaveKey },
                    hasDeck, initial, flipAtMs: t0, shots, beforeLeave, afterLeave, afterLeaveSettled, afterReturn, finalState, geometry, log, consoleErrors, failedRequests,
                    chromium: await browser.version() };
  fs.writeFileSync(path.join(out, 'audit.json'), JSON.stringify(summary, null, 1));
  console.log(JSON.stringify({ out, target, sectionId: located.id, videoSlides: located.videoSlideCount, slides: located.slideCount, shots: shots.length, firstFrame: log.filter((e) => e.event === 'firstframe'), playing: log.filter((e) => e.event === 'playing'),
                               afterLeavePaused: afterLeave.paused, afterReturn: { paused: afterReturn.paused, currentTime: afterReturn.currentTimeBefore }, consoleErrors }));
  await browser.close();
  process.exit(0);
})().catch((error) => { console.error(error); process.exit(1); });
