// Remotion 片段清单（可选）。mp4 一律不进仓库，成品 zip 自带 media/；文件缺失时自动回退为 CSS/SVG 动画。
// enabled:false 可整体禁用（或 URL 加 ?novideo）；files 里设为 false 可单独禁用某个文件。
// 第 16/17 页的 DAVIS 演示视频不走此清单，由 video.js（C）按 <section class="slide-video" data-video data-poster> 处理。
window.DECK_VIDEOS = {
  enabled: true,
  dir: 'media/',
  files: {
    '01_title.mp4': true,   // 第 1 页 标题序列（motion/ 组合 Title）
    '03_scan.mp4': true,    // 第 3 页 zigzag 四方向扫描（组合 Scan）
    '06_chain.mp4': true    // 第 6 页 归因链逐层划除（组合 Chain）
  }
};
