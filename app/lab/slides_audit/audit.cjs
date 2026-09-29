/* Frame-sampling audit of one video-bearing slide: open the deck in a headless Chromium (Playwright), reach the slide the
 * way a presenter does (key press; the first page is audited from the deck's own load), screenshot every 200 ms for 3 s
 * from the flip, again across the clip's loop boundary (duration − 0.5 s … + 0.5 s, timed on currentTime), once after
 * leaving and once after re-entering; record currentTime / paused / geometry with every shot and every media event.
 *
 *   NODE_PATH=<dir with playwright> node audit.cjs --html <deck.html> --width 1920 --height 1080 --video-slide 1 \
 *        --out results/r3/slides_audit/1920x1080 [--avoid ".tag,.video-line,#hud"] [--chromium /usr/local/bin/chromium]
 *   node audit.cjs --html <deck.html> --list        (print the located video slides and exit)
 *
 * The slide is located by its markup, not by its page number: --video-slide N takes the N-th (1-based) .slide that
 * matches or contains --video-selector (default ".slide-video, .vid": video.js pages and the deck's own Remotion clip
 * boxes), so a deck that gains or loses pages needs no new arguments; --target <0-based index> is an explicit override.
 * Two kinds of video are understood: kind "slide-video" (video.js mounts <video> into .video-frame, section.__video) and
 * kind "vid" (the deck engine's <div class="vid"><video></div>, played by playVideos() when the page is active).
 * A recorder installed before any page script (window.__auditEv) logs every <video> media event, the first presented
 * frame after each 'playing' (requestVideoFrameCallback) plus ~3 s of per-frame mean luma (blank-frame detection), and
 * every slide's active / under (transition) class changes.
 * Writes <out>/shot_*.png and <out>/audit.json (the contact sheet and the pixel checks are made by contact_sheet.py).
 */
const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');

function arg(name, fallback) {
  const i = process.argv.indexOf('--' + name);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : fallback;
}
const flag = (name) => process.argv.includes('--' + name);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// runs in the page before any deck script: media-event + frame recorder
function recorder() {
  const ev = (window.__auditEv = []);
  const push = (o) => { o.t = performance.now(); ev.push(o); };
  const hooked = new WeakSet();
  const canvas = document.createElement('canvas'); canvas.width = 96; canvas.height = 54;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const srcOf = (v) => (v.currentSrc || v.src || '').split('/').pop();
  const slideOf = (v) => { const s = v.closest('.slide'); return s ? s.id || null : null; };
  function hook(v) {
    if (hooked.has(v)) return; hooked.add(v);
    ['loadstart', 'loadedmetadata', 'loadeddata', 'canplay', 'play', 'playing', 'pause', 'seeking', 'seeked', 'ended', 'error', 'stalled', 'waiting'].forEach((name) =>
      v.addEventListener(name, () => push({ ev: name, slide: slideOf(v), src: srcOf(v), ct: v.currentTime, rs: v.readyState })));
    v.addEventListener('playing', () => {
      if (!v.requestVideoFrameCallback) return;
      let n = 0; const startedAt = performance.now();
      const step = (now, meta) => {
        let luma = null;
        try { ctx.drawImage(v, 0, 0, 96, 54); const d = ctx.getImageData(0, 0, 96, 54).data; let s = 0; for (let i = 0; i < d.length; i += 4) s += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2]; luma = s / (d.length / 4); } catch (e) { luma = null; }
        push({ ev: n === 0 ? 'frame' : 'luma', slide: slideOf(v), src: srcOf(v), mediaTime: meta.mediaTime, presented: meta.presentedFrames, luma, ct: v.currentTime });
        n += 1;
        if (n < 120 && performance.now() - startedAt < 3500 && !v.paused) v.requestVideoFrameCallback(step);
      };
      v.requestVideoFrameCallback(step);
    });
  }
  const scan = (root) => { if (root.tagName === 'VIDEO') hook(root); if (root.querySelectorAll) root.querySelectorAll('video').forEach(hook); };
  new MutationObserver((muts) => {
    for (const m of muts) {
      if (m.type === 'childList') m.addedNodes.forEach((n) => { if (n.nodeType === 1) scan(n); });
      else if (m.type === 'attributes' && m.target.classList) {
        const was = (m.oldValue || '').split(/\s+/), cls = m.target.classList;
        if (cls.contains('slide')) {
          for (const c of ['active', 'under', 'leaving']) { const on = cls.contains(c), before = was.includes(c); if (on !== before) push({ ev: 'slide_' + c + (on ? '_on' : '_off'), slide: m.target.id || null }); }
        }
        if (cls.contains('vid') || was.includes('vid')) {
          const on = cls.contains('has'); if (on !== was.includes('has')) push({ ev: on ? 'vid_has_on' : 'vid_has_off', slide: (m.target.closest('.slide') || {}).id || null, src: m.target.dataset.video || null });
          const pend = cls.contains('pend'); if (pend !== was.includes('pend')) push({ ev: pend ? 'vid_pend_on' : 'vid_pend_off', slide: (m.target.closest('.slide') || {}).id || null, src: m.target.dataset.video || null }); // .pend = poster (frame 0) shown while the clip loads (deck >= 0e6feb3)
        }
      }
    }
  }).observe(document, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"], attributeOldValue: true });
  document.addEventListener('DOMContentLoaded', () => { push({ ev: 'DOMContentLoaded' }); scan(document); });
  window.addEventListener('load', () => push({ ev: 'load' }));
}

(async () => {
  const html = path.resolve(arg('html', 'harness.html'));
  const query = arg('query', '');                          // e.g. --query noevents (harness: class-only fallback)
  const width = parseInt(arg('width', '1920'), 10);
  const height = parseInt(arg('height', '1080'), 10);
  const targetOverride = arg('target', null);                 // explicit 0-based slide index (harness / fallback)
  const videoSlide = parseInt(arg('video-slide', '1'), 10);   // N-th video slide, 1-based, located by --video-selector
  const videoSelector = arg('video-selector', '.slide-video, .vid');
  const out = path.resolve(arg('out', `audit_${width}x${height}`));
  const avoid = arg('avoid', '.page-number,.frame-border,h1');
  const executablePath = arg('chromium', process.env.CHROMIUM || '/usr/local/bin/chromium');
  const settle = parseInt(arg('settle', '1000'), 10);
  const listOnly = flag('list');
  if (!listOnly) fs.mkdirSync(out, { recursive: true });

  const browser = await chromium.launch({ executablePath, headless: true, args: ['--no-sandbox', '--allow-file-access-from-files'] });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const consoleErrors = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => consoleErrors.push('pageerror: ' + e.message));
  const failedRequests = [];
  page.on('requestfailed', (r) => failedRequests.push(r.url().replace(/^file:\/\/.*?\/paper\/slides\//, '') + ' (' + ((r.failure() || {}).errorText || '') + ')'));
  await page.addInitScript(recorder);
  const loadedAt = Date.now();
  await page.goto('file://' + html + (query ? '?' + query : ''));
  // locate the target from the markup right away (the first page is audited from the load itself)
  const locate = () => page.evaluate(([selector, nth]) => {
    const slides = Array.from(document.querySelectorAll('.slide'));
    const videoSlides = slides.filter((s) => s.matches(selector) || s.querySelector(selector));
    const section = videoSlides[nth - 1] || null;
    const kindOf = (s) => (s.matches('.slide-video') ? 'slide-video' : s.querySelector('.vid') ? 'vid' : 'other');
    return { slideCount: slides.length, videoSlideCount: videoSlides.length, videoSlideIds: videoSlides.map((s) => s.id || null),
             videoSlideIndexes: videoSlides.map((s) => slides.indexOf(s)), videoSlideKinds: videoSlides.map(kindOf),
             videoSlideFiles: videoSlides.map((s) => s.dataset.video || (s.querySelector('.vid') || { dataset: {} }).dataset.video || null),
             index: section ? slides.indexOf(section) : -1, id: section ? section.id || null : null, kind: section ? kindOf(section) : null };
  }, [videoSelector, videoSlide]);
  let located = await locate();
  if (listOnly) { console.log(JSON.stringify(located)); await browser.close(); process.exit(0); }
  let target;
  if (targetOverride !== null) target = parseInt(targetOverride, 10);
  else if (located.index >= 0) target = located.index;
  else { console.error(`no ${videoSelector} slide #${videoSlide} (found ${located.videoSlideCount})`); await browser.close(); process.exit(3); }
  const fromLoad = target === 0;                         // the title page: entered by opening the deck, not by a key
  try { await page.waitForFunction(() => window.__deckVideo && window.__deckVideo.videos.length > 0, null, { timeout: fromLoad ? 3000 : 15000 }); } catch (e) { consoleErrors.push('audit: window.__deckVideo not found (video.js absent?)'); }
  if (!fromLoad) await sleep(settle);
  located = await locate();
  const isLastSlide = target === located.slideCount - 1;      // leave backwards when there is no next slide
  const leaveKey = isLastSlide ? 'ArrowLeft' : 'ArrowRight';
  const returnKey = isLastSlide ? 'ArrowRight' : 'ArrowLeft';

  const probe = (index) => page.evaluate((i) => {
    const sections = document.querySelectorAll('.slide');
    const section = sections[i];
    const v = section && (section.__video || section.querySelector('.vid video, video'));
    if (!v) return { missing: true, now: performance.now() };
    const r = v.getBoundingClientRect();
    const box = v.parentElement;
    const frame = box.getBoundingClientRect();
    const fb = box.querySelector('.fb');
    return { currentTime: v.currentTime, paused: v.paused, readyState: v.readyState, ended: v.ended, muted: v.muted, loop: v.loop,
             duration: v.duration, preload: v.preload, poster: v.getAttribute('poster'), src: (v.currentSrc || v.src || '').split('/').pop(),
             controls: v.controls, hasControlsAttr: v.hasAttribute('controls'), autoplayAttr: v.hasAttribute('autoplay'),
             playsinline: v.hasAttribute('playsinline'), videoWidth: v.videoWidth, videoHeight: v.videoHeight,
             pointerEvents: getComputedStyle(v).pointerEvents, display: getComputedStyle(v).display, objectPosition: getComputedStyle(v).objectPosition,
             objectFit: getComputedStyle(v).objectFit, active: section.classList.contains('active'), under: section.classList.contains('under'),
             boxHas: box.classList.contains('has'), fallbackVisible: fb ? getComputedStyle(fb).visibility !== 'hidden' : null,
             blocked: section.classList.contains('video-blocked'), failed: section.classList.contains('video-failed'),
             rect: { x: r.x, y: r.y, w: r.width, h: r.height }, frame: { x: frame.x, y: frame.y, w: frame.width, h: frame.height },
             now: performance.now() };
  }, index);
  const events = () => page.evaluate(() => window.__auditEv || []);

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
                 blocked: before.blocked, failed: before.failed, boxHas: before.boxHas, rect: before.rect });
    return before;
  }
  async function scheduleShots(phase, t0, startMs, endMs, stepMs) {
    for (let t = startMs; t <= endMs + 1; t += stepMs) {
      const due = t0 + t;
      const nowInPage = await page.evaluate(() => performance.now());
      if (due > nowInPage) await sleep(due - nowInPage);
      else if (nowInPage - due > stepMs / 2) { shots.push({ file: null, phase, sinceFlipMs: t, skipped: 'already past when the audit reached this point' }); continue; }
      await shot(phase, t0);
    }
  }
  // wait until the target's currentTime reaches `seconds` (loop-boundary shots are timed on the media clock)
  async function waitForCurrentTime(seconds, maxMs) {
    const started = Date.now();
    while (Date.now() - started < maxMs) {
      const p = await probe(target);
      if (p.missing) return false;
      if (p.currentTime >= seconds || p.paused) return p.currentTime >= seconds;
      await sleep(40);
    }
    return false;
  }

  let t0 = null;
  let initial = await probe(target);
  if (fromLoad) {
    // t0 = the moment the title page became active during the deck's own initialisation (recorded by the init script)
    for (let tries = 0; t0 === null && tries < 40; tries++) {
      const list = await events();
      const hit = list.find((e) => e.ev === 'slide_active_on' && (located.id === null || e.slide === located.id));
      if (hit) t0 = hit.t; else await sleep(50);
    }
    if (t0 === null) { console.error('the first slide never became active'); await browser.close(); process.exit(2); }
  } else {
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
    if (hasDeck) {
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
    t0 = await page.evaluate(() => window.__auditFlip);
    for (let tries = 0; t0 === null && tries < 4; tries++) {   // a fragment still swallowed the key: press again
      await page.keyboard.press('ArrowRight'); await sleep(250);
      t0 = await page.evaluate(() => window.__auditFlip);
    }
    if (t0 === null) { console.error('the target slide never became active'); await browser.close(); process.exit(2); }
  }
  const hasDeck = await page.evaluate(() => !!(window.DECK && window.DECK.go));
  await scheduleShots('enter', t0, 0, 3000, 200);            // 0 … 3 s
  const afterEnter = await probe(target);
  const duration = afterEnter.duration && isFinite(afterEnter.duration) ? afterEnter.duration : 9.0;
  const loopReached = await waitForCurrentTime(Math.max(0, duration - 0.5), Math.round(duration * 1000) + 5000);
  const loopT0 = await page.evaluate(() => performance.now());
  for (let k = 0; k < 6; k++) {                              // duration − 0.5 s … + 0.5 s, 200 ms apart
    const due = loopT0 + k * 200; const now = await page.evaluate(() => performance.now()); if (due > now) await sleep(due - now);
    await shot('loop', t0);
  }
  const beforeLeave = await probe(target);
  // a presenter has clicked through the slide's own fragments before moving on (the deck's ArrowRight reveals
  // fragments before it changes slides): reveal them, then press until the slide really starts leaving
  const fragCount = await page.evaluate((i) => { const s = document.querySelectorAll('.slide')[i]; if (!s) return 0; const fs = s.querySelectorAll('.frag'); fs.forEach((f) => f.classList.add('on')); return fs.length; }, target);
  if (fragCount) await sleep(200);
  const isOn = (i) => page.evaluate((j) => { const s = document.querySelectorAll('.slide')[j]; return !!s && s.classList.contains('active') && !s.classList.contains('leaving'); }, i);
  await page.keyboard.press(leaveKey);
  let leavePresses = 1, leftAt = await page.evaluate(() => performance.now());
  for (let tries = 0; tries < 4; tries++) {                   // still on the target: a fragment swallowed the key
    await sleep(120);
    if (!(await isOn(target))) break;
    await page.keyboard.press(leaveKey); leavePresses++; leftAt = await page.evaluate(() => performance.now());
  }
  { const now = await page.evaluate(() => performance.now()); if (leftAt + 400 > now) await sleep(leftAt + 400 - now); }
  const afterLeave = await shot('left', t0);            // 0.4 s after the key: the outgoing slide may still be animating
  await sleep(1100);                                    // let the deck finish its transition (it ignores keys while busy)
  const afterLeaveSettled = await probe(target);
  let returnAt = await page.evaluate(() => performance.now());
  await page.keyboard.press(returnKey);
  let returnPresses = 1;
  for (let tries = 0; tries < 4; tries++) {                   // the neighbour may have fragments of its own
    await sleep(120);
    if (await page.evaluate((j) => { const s = document.querySelectorAll('.slide')[j]; return !!s && s.classList.contains('active'); }, target)) break;
    await page.keyboard.press(returnKey); returnPresses++; returnAt = await page.evaluate(() => performance.now());
  }
  { const now = await page.evaluate(() => performance.now()); if (returnAt + 1000 > now) await sleep(returnAt + 1000 - now); }
  const afterReturn = await shot('return', t0);
  await sleep(600);
  const afterReturnSettled = await probe(target);
  // geometry of the elements the video must not collide with (only visible ones on the active slide or outside slides);
  // we are back on the target slide and its transition has ended.
  const geometry = await page.evaluate((selectors) => {
    const rects = {};
    document.querySelectorAll(selectors).forEach((el, n) => {
      const r = el.getBoundingClientRect();
      const slide = el.closest('.slide');
      const style = getComputedStyle(el);
      const visible = r.width > 0 && r.height > 0 && style.visibility !== 'hidden' && style.display !== 'none';
      if (visible && (slide === null || slide.classList.contains('active')) && !el.closest('.vid') && !el.matches('.vid video')) {
        rects[(el.id ? '#' + el.id : (typeof el.className === 'string' && el.className) || el.tagName) + '#' + n] = { x: r.x, y: r.y, w: r.width, h: r.height,
          border: [style.borderTopWidth, style.borderRightWidth, style.borderBottomWidth, style.borderLeftWidth].map(parseFloat) };
      }
    });
    return { viewport: { w: innerWidth, h: innerHeight }, avoid: rects };
  }, avoid);
  const finalState = await probe(target);
  const log = await page.evaluate(() => (window.__deckVideo && window.__deckVideo.log) || []);
  const allEvents = await events();
  const targetSrc = finalState.src || initial.src || null;
  const targetEvents = allEvents.filter((e) => e.ev.startsWith('slide_') ? e.slide === located.id : e.ev.startsWith('vid_') ? e.slide === located.id : (e.slide === located.id || (targetSrc && e.src === targetSrc)));
  const summary = { html, viewport: { width, height }, target, located: { ...located, selector: videoSelector, nth: videoSlide, override: targetOverride !== null, leaveKey, fromLoad, fragCount, leavePresses, returnPresses },
                    hasDeck, initial, flipAtMs: t0, returnAtMs: returnAt, duration, loopReached, shots, afterEnter, beforeLeave, afterLeave, afterLeaveSettled, afterReturn, afterReturnSettled, finalState, geometry, log,
                    events: targetEvents.filter((e) => e.ev !== 'luma'), lumaSamples: targetEvents.filter((e) => e.ev === 'luma' || e.ev === 'frame').map((e) => ({ t: Math.round(e.t - t0), mediaTime: e.mediaTime, luma: e.luma === null ? null : Math.round(e.luma * 10) / 10 })),
                    otherEvents: allEvents.filter((e) => e.ev !== 'luma' && !targetEvents.includes(e)).slice(0, 400), consoleErrors, failedRequests, chromium: await browser.version() };
  fs.writeFileSync(path.join(out, 'audit.json'), JSON.stringify(summary, null, 1));
  const firstPlaying = summary.events.find((e) => e.ev === 'playing' && e.t >= t0 - 1);
  const firstFrame = summary.events.find((e) => e.ev === 'frame' && e.t >= t0 - 1);
  console.log(JSON.stringify({ out, target, sectionId: located.id, kind: located.kind, src: targetSrc, videoSlides: located.videoSlideCount, slides: located.slideCount, shots: shots.filter((s) => s.file).length,
                               flipToPlayingMs: firstPlaying ? Math.round(firstPlaying.t - t0) : null, flipToFirstFrameMs: firstFrame ? Math.round(firstFrame.t - t0) : null,
                               firstFrame: log.filter((e) => e.event === 'firstframe'), afterLeavePaused: afterLeave.paused, afterLeaveSettledPaused: afterLeaveSettled.paused,
                               afterReturn: { paused: afterReturn.paused, currentTime: afterReturn.currentTimeBefore }, duration, loopReached, consoleErrors, failedRequests: failedRequests.length }));
  await browser.close();
  process.exit(0);
})().catch((error) => { console.error(error); process.exit(1); });
