// Same palette as the :root variables of paper/slides/index.html: ink / paper / the single accent (fluorescent yellow)
export const INK = '#0a0a0a';
export const PAPER = '#f3f0e7';
export const ACC = '#ffe600';
// DeckSans = Noto Sans SC Black, Latin + symbol subset (OFL) · DeckMono = Liberation Mono Bold (OFL); both shipped in public/fonts (built by tools/subset_fonts.sh)
// DeckMono is the second entry of SANS so that any glyph missing from the subset falls back to it instead of a tofu box
export const SANS = 'DeckSans, DeckMono, "Noto Sans", "Liberation Sans", Arial, sans-serif';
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
  // alpha is given by the caller through rgba()
});
