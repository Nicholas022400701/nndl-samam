// Manifest of the Remotion clips (optional). mp4 files are never committed; the release zip ships media/.
// A missing file makes the page fall back to its CSS/SVG animation. enabled:false (or URL ?novideo) disables all clips;
// set a file to false to disable it alone. The DAVIS demo videos on pages 19/20 do not use this manifest: video.js
// handles <section class="slide-video" data-video data-poster>.
window.DECK_VIDEOS = {
  enabled: true,
  dir: 'media/',
  files: {
    '01_title.mp4': true,   // page 1  title sequence (composition Title)
    '03_scan.mp4': true,    // page 4  zigzag four-direction scan (composition Scan)
    '06_chain.mp4': true    // page 8  attribution chain, candidates struck out one by one (composition Chain)
  }
};
