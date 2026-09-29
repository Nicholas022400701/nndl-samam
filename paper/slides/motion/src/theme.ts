// 与 paper/slides/index.html 的 :root 变量一致：黑 / 纸白 / 唯一警示色荧光黄
export const INK = '#0a0a0a';
export const PAPER = '#f3f0e7';
export const ACC = '#ffe600';
export const SANS = 'DeckSans, "Noto Sans SC", "PingFang SC", "Microsoft YaHei", sans-serif';
export const MONO = 'DeckMono, "Liberation Mono", "Courier New", monospace';
export const W = 1920;
export const H = 1080;
export const FPS = 30;
export const TITLE_FRAMES = 240; // 8 s
export const SCAN_FRAMES = 300; // 10 s
export const CHAIN_FRAMES = 360; // 12 s

export const grid = (color: string, alpha: number, cell = 120): React.CSSProperties => ({
  backgroundImage:
    `linear-gradient(${color} 1px, transparent 1px), linear-gradient(90deg, ${color} 1px, transparent 1px)`,
  backgroundSize: `${cell}px ${cell}px`,
  opacity: 1,
  // alpha 由调用方用 rgba 给
});
