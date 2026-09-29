/* video.js — playback logic of the video slides (loaded at the end of <body>, after video.css in <head>).
 *
 * Interface (defined by the deck):
 *   <section class="slide slide-video" data-video="media/x.mp4" data-poster="media/x.svg"></section>
 *   - the current slide carries the class "active" (added when the slide transition starts);
 *   - every page change dispatches a CustomEvent "slidechange" on document with detail {index, el, prevEl}.
 * Optional attributes: data-video-webm (second <source>), data-video-stage (CSS selector of the element inside the
 * section that should receive the <video>; default: a div.video-frame appended to the section).
 *
 * Behaviour:
 *   - every .slide-video gets a <video muted playsinline loop preload="auto" poster=...> without controls or autoplay;
 *   - entering a video slide: currentTime = 0 and play() as soon as the transition starts; leaving: pause();
 *   - a rejected play() (autoplay policy) leaves the poster visible and retries on the next keydown / pointer event;
 *   - the page being hidden pauses the active video, becoming visible resumes it;
 *   - a media error replaces the <video> with the poster image;
 *   - body.print (print view of the deck) pauses the videos and video.css shows the poster instead;
 *   - URL ?novideo (the deck's switch for all clips): only the poster image is mounted, no <video> at all;
 *   - prefers-reduced-motion: reduce: the video is mounted but never starts by itself — the poster and a hint stay
 *     until the presenter presses a key or clicks (that first key / click is consumed, it does not change the slide);
 *   - window.__deckVideo exposes the videos and a timing log (used by the frame-sampling audit).
 */
(function () {
  'use strict';

  var videos = [];
  var log = [];
  var pendingRetry = null;
  var eventsSeen = false;                                // becomes true after the first slidechange event
  var NO_VIDEO = /(^|[?&])novideo(=|&|$)/.test(window.location.search);
  var REDUCED_MOTION = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  function now() { return (window.performance && performance.now) ? performance.now() : Date.now(); }

  function record(entry) {
    entry.t = Math.round(now() * 10) / 10;
    log.push(entry);
    if (log.length > 400) { log.shift(); }
  }

  function stageFor(section) {
    var selector = section.getAttribute('data-video-stage');
    var stage = selector ? section.querySelector(selector) : null;
    if (!stage) {
      stage = section.querySelector('.video-frame');
    }
    if (!stage) {
      stage = document.createElement('div');
      stage.className = 'video-frame video-frame--auto';   // no mount point in the deck: video.css positions this one
      section.appendChild(stage);
    }
    var poster = section.getAttribute('data-poster');
    if (poster) { stage.style.setProperty('--poster', 'url("' + poster.replace(/"/g, '%22') + '")'); }  // print view shows it
    return stage;
  }

  function build(section, index) {
    var src = section.getAttribute('data-video');
    if (!src) { return null; }
    var video = document.createElement('video');
    video.muted = true;
    video.defaultMuted = true;
    video.loop = true;
    video.playsInline = true;
    video.setAttribute('muted', '');
    video.setAttribute('playsinline', '');
    video.setAttribute('loop', '');
    video.setAttribute('preload', 'auto');
    video.setAttribute('disablepictureinpicture', '');
    video.setAttribute('disableremoteplayback', '');
    video.controls = false;
    video.tabIndex = -1;
    var poster = section.getAttribute('data-poster');
    if (poster) { video.setAttribute('poster', poster); }
    var source = document.createElement('source');
    source.src = src;
    source.type = 'video/mp4';
    video.appendChild(source);
    var webm = section.getAttribute('data-video-webm');
    if (webm) {
      var alt = document.createElement('source');
      alt.src = webm;
      alt.type = 'video/webm';
      video.appendChild(alt);
    }
    video.addEventListener('error', function () { fail(section, video, poster); }, true);
    video.addEventListener('playing', function () {
      if (video.__enteredAt !== undefined && video.__firstPlayingAt === undefined) {
        video.__firstPlayingAt = now();
        record({ event: 'playing', slide: index, sinceEnterMs: Math.round(video.__firstPlayingAt - video.__enteredAt) });
      }
    });
    video.addEventListener('timeupdate', function () {
      if (video.__enteredAt !== undefined && video.__firstFrameAt === undefined && video.currentTime > 0) {
        video.__firstFrameAt = now();
        record({ event: 'firstframe', slide: index, sinceEnterMs: Math.round(video.__firstFrameAt - video.__enteredAt), currentTime: video.currentTime });
      }
    });
    stageFor(section).appendChild(video);
    section.__video = video;
    video.__slide = section;
    video.__index = index;
    videos.push(video);
    return video;
  }

  function posterOnly(section, index) {
    var poster = section.getAttribute('data-poster');
    if (!poster) { return; }
    var img = document.createElement('img');
    img.className = 'video-poster-fallback';
    img.alt = 'video poster';
    img.src = poster;
    stageFor(section).appendChild(img);
    section.classList.add('video-disabled');
    record({ event: 'poster-only', slide: index });
  }

  function fail(section, video, poster) {
    if (section.classList.contains('video-failed')) { return; }
    section.classList.add('video-failed');
    record({ event: 'error', slide: video.__index, code: video.error ? video.error.code : null });
    if (poster) {
      var img = document.createElement('img');
      img.className = 'video-poster-fallback';
      img.alt = 'video poster';
      img.src = poster;
      video.parentNode.replaceChild(img, video);
    }
  }

  function requestRetry(video) {
    if (pendingRetry) { return; }
    pendingRetry = function (event) {
      document.removeEventListener('keydown', pendingRetry, true);
      document.removeEventListener('pointerdown', pendingRetry, true);
      document.removeEventListener('click', pendingRetry, true);
      pendingRetry = null;
      if (video.__current && video.paused && !document.hidden && !printMode()) {
        record({ event: 'retry', slide: video.__index, via: event && event.type });
        if (event && event.stopPropagation) { event.stopPropagation(); event.preventDefault(); }   // this key starts the video, it does not turn the page
        attemptPlay(video);
      }
    };
    document.addEventListener('keydown', pendingRetry, true);
    document.addEventListener('pointerdown', pendingRetry, true);
    document.addEventListener('click', pendingRetry, true);
  }

  function attemptPlay(video) {
    var result;
    try { result = video.play(); } catch (error) { result = Promise.reject(error); }
    if (result && typeof result.then === 'function') {
      result.then(function () {
        video.__slide.classList.remove('video-blocked');
      }, function (error) {
        record({ event: 'play-rejected', slide: video.__index, name: error && error.name });
        video.__slide.classList.add('video-blocked');   // poster stays visible; retry after the next key / pointer event
        requestRetry(video);
      });
    }
  }

  function isCurrent(section) {
    // a slide that is on its way out keeps "active" until the transition ends, but also carries "leaving"
    return section.classList.contains('active') && !section.classList.contains('leaving');
  }

  function enter(video) {
    if (video.__current) { return; }                    // slidechange and the class observer both fired: handle once
    video.__current = true;
    video.__enteredAt = now();
    video.__firstPlayingAt = undefined;
    video.__firstFrameAt = undefined;
    record({ event: 'enter', slide: video.__index });
    try { video.currentTime = 0; } catch (error) { /* not seekable yet: play() starts at 0 anyway */ }
    if (document.hidden || printMode()) { return; }       // resumed by the visibility / print observers
    if (REDUCED_MOTION) {                                 // the deck runs without motion: poster + hint, play on request
      record({ event: 'reduced-motion-wait', slide: video.__index });
      video.__slide.classList.add('video-blocked');
      requestRetry(video);
      return;
    }
    attemptPlay(video);
  }

  function leave(video) {
    video.__current = false;
    if (!video.paused) { video.pause(); }
    record({ event: 'leave', slide: video.__index, currentTime: video.currentTime });
  }

  function onSlideChange(event) {
    eventsSeen = true;
    var detail = event.detail || {};
    var prev = detail.prevEl;
    var next = detail.el;
    if (prev && prev.__video && prev !== next) { leave(prev.__video); }
    if (next && next.__video) { enter(next.__video); }
  }

  function observeActiveClass() {
    if (!window.MutationObserver) { return; }
    var observer = new MutationObserver(function (mutations) {
      mutations.forEach(function (mutation) {
        var section = mutation.target;
        var video = section.__video;
        if (!video) { return; }
        // decks that dispatch slidechange drive enter() themselves; the observer only pauses a video whose slide
        // lost "active" (safety net) and drives enter() for decks that expose nothing but the class.
        if (!section.classList.contains('active')) { if (video.__current || !video.paused) { leave(video); } return; }
        if (!eventsSeen && isCurrent(section) && !video.__current) { enter(video); }
      });
    });
    videos.forEach(function (video) {
      observer.observe(video.__slide, { attributes: true, attributeFilter: ['class'] });
    });
  }

  function onVisibility() {
    videos.forEach(function (video) {
      if (document.hidden) {
        if (!video.paused) { video.pause(); record({ event: 'hidden-pause', slide: video.__index }); }
      } else if (video.__current && video.paused && !printMode() && !video.__slide.classList.contains('video-failed')) {
        record({ event: 'visible-resume', slide: video.__index });
        attemptPlay(video);
      }
    });
  }

  function printMode() { return document.body.classList.contains('print'); }

  function observePrintMode() {
    if (!window.MutationObserver) { return; }
    var wasPrint = printMode();
    new MutationObserver(function () {
      var isPrint = printMode();
      if (isPrint === wasPrint) { return; }
      wasPrint = isPrint;
      videos.forEach(function (video) {
        if (isPrint) {
          if (!video.paused) { video.pause(); }
          record({ event: 'print-pause', slide: video.__index });
        } else if (video.__current && video.paused && !document.hidden && !video.__slide.classList.contains('video-failed')) {
          record({ event: 'print-resume', slide: video.__index });
          attemptPlay(video);
        }
      });
    }).observe(document.body, { attributes: true, attributeFilter: ['class'] });
  }

  function init() {
    var sections = document.querySelectorAll('.slide-video');
    for (var i = 0; i < sections.length; i++) {
      if (NO_VIDEO) { posterOnly(sections[i], i); } else { build(sections[i], i); }
    }
    document.addEventListener('slidechange', onSlideChange);
    document.addEventListener('visibilitychange', onVisibility);
    observeActiveClass();
    observePrintMode();
    videos.forEach(function (video) {
      if (isCurrent(video.__slide)) { enter(video); }
    });
    window.__deckVideo = { videos: videos, log: log, version: '1.2', noVideo: NO_VIDEO, reducedMotion: REDUCED_MOTION };
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
}());
