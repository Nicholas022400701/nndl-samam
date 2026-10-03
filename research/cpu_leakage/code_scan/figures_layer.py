"""Figures for the layer / warm-start study. A: per case, 1:1 raw-output crops (left 100 px of the original, of roll4, of W4, of W123;
200-px band centred on column W//2 of the original and of roll4), JPEG-embedded SVG, three cases per file. B: pure-SVG column
profiles of mean |dRGB| vs the original for roll4 / W4 / W123 (peaks mark where the start of scan 4 went)."""
import base64, io, json, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
root = pathlib.Path('/data/cpu2'); out = root / 'out' / 'layer'; figs = root / 'repo_add' / 'research' / 'cpu_leakage' / 'figures_layer'; figs.mkdir(parents=True, exist_ok=True)
CASES = ['cows_f0_s00', 'rhino_f0_s00', 'horsejump-high_f0_s00', 'soccerball_f0_s00', 'lady-running_f0_s00', 'rhino_f0_s05', 'soccerball_f0_s05', 'horsejump-high_f0_s06', 'lady-running_f0_s06']
def jpg(im, q=88):
    b = io.BytesIO(); im.save(b, 'JPEG', quality=q, optimize=True); return base64.b64encode(b.getvalue()).decode()
def esc(s): return s.replace('&', '&amp;').replace('<', '&lt;')
def sheet(cases, name):
    panels = [('original', 'id', 'L'), ('roll4', 'roll4', 'L'), ('original · mid 200', 'id', 'M'), ('roll4 · mid 200', 'roll4', 'M'), ('W4', 'W4', 'L'), ('W123', 'W123', 'L')]
    widths = [100, 100, 200, 200, 100, 100]; gap = 10; rowH = 480 + 42; W = sum(widths) + gap * (len(widths) - 1) + 20
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{rowH * len(cases) + 10}" viewBox="0 0 {W} {rowH * len(cases) + 10}">', f'<rect width="{W}" height="{rowH * len(cases) + 10}" fill="#111"/>']
    for r, c in enumerate(cases):
        d = out / c; ims = {k: Image.open(d / (k + '_raw.png')).convert('RGB') for k in ['id', 'roll4', 'W4', 'W123']}
        w = ims['id'].width; m = w // 2; y0 = 10 + r * rowH
        parts.append(f'<text x="10" y="{y0 + 14}" fill="#f3f0e7" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold">{esc(c.replace("_f0_", " × "))}</text>')
        parts.append(f'<text x="130" y="{y0 + 14}" fill="#bbb" font-family="Helvetica, Arial, sans-serif" font-size="11">{esc("1:1 raw output · left panels: left 100 px · mid 200: around column W/2 (dashed), where scan 4 starts under roll4 · W4 / W123: warm starts")}</text>')
        x = 10
        for (label, key, kind), pw in zip(panels, widths):
            crop = ims[key].crop((0, 0, 100, 480)) if kind == 'L' else ims[key].crop((m - 100, 0, m + 100, 480))
            parts.append(f'<text x="{x}" y="{y0 + 32}" fill="#bbb" font-family="Helvetica, Arial, sans-serif" font-size="11">{esc(label)}</text>')
            parts.append(f'<image x="{x}" y="{y0 + 38}" width="{pw}" height="480" href="data:image/jpeg;base64,{jpg(crop)}"/>')
            if kind == 'M': parts.append(f'<line x1="{x + 100}" y1="{y0 + 38}" x2="{x + 100}" y2="{y0 + 518}" stroke="#ffd400" stroke-width="1" stroke-dasharray="4 3"/>')
            x += pw + gap
    parts.append('</svg>'); (figs / name).write_text('\n'.join(parts)); print(name, round((figs / name).stat().st_size / 1024), 'KB')
def profiles(cases, name):
    cols, rows = 3, (len(cases) + 2) // 3; pw, ph = 420, 150; W, H = cols * (pw + 20) + 20, rows * (ph + 50) + 30
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="#fff"/>',
             f'<text x="20" y="20" font-size="13" fill="#111">mean |ΔRGB| vs the original output per output column (rows averaged); yellow dashes: column W/2 = start of scan 4 under roll4</text>']
    colors = {'roll4': '#e4572e', 'W4': '#1f77b4', 'W123': '#777'}
    for i, c in enumerate(cases):
        d = out / c; base = np.load(d / 'id_raw.npy'); w = base.shape[2]; x0, y0 = 20 + (i % cols) * (pw + 20), 40 + (i // cols) * (ph + 50)
        series = {k: np.abs(np.load(d / (k + '_raw.npy')) - base).mean((0, 1)) for k in colors if (d / (k + '_raw.npy')).exists()}
        top = max(0.05, max(float(s.max()) for s in series.values()))
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/>')
        parts.append(f'<text x="{x0}" y="{y0 - 6}" font-size="12" fill="#111">{esc(c.replace("_f0_", " × "))}</text>')
        xm = x0 + pw * (w // 2) / w; parts.append(f'<line x1="{xm:.1f}" y1="{y0}" x2="{xm:.1f}" y2="{y0 + ph}" stroke="#e5b800" stroke-dasharray="4 3"/>')
        for k, s in series.items():
            pts = ' '.join(f'{x0 + pw * j / w:.1f},{y0 + ph - ph * min(1, v / top):.1f}' for j, v in enumerate(s))
            parts.append(f'<polyline points="{pts}" fill="none" stroke="{colors[k]}" stroke-width="1.4"/>')
        parts.append(f'<text x="{x0 + 4}" y="{y0 + 12}" font-size="10" fill="#555">y max {top:.2f}</text>')
        parts.append(f'<text x="{x0}" y="{y0 + ph + 14}" font-size="10" fill="#555">column 0 (left edge)</text><text x="{x0 + pw - 120}" y="{y0 + ph + 14}" font-size="10" fill="#555">column {w} (right edge)</text>')
    lx = 20; ly = H - 12
    for k, col in colors.items():
        parts.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 24}" y2="{ly - 4}" stroke="{col}" stroke-width="2"/><text x="{lx + 30}" y="{ly}" font-size="11" fill="#111">{ {"roll4": "roll4: start of scan 4 moved to column W/2", "W4": "W4: branch 4 warm-started at the original start", "W123": "W123: branches 1-3 warm-started"}[k] }</text>'); lx += 330
    parts.append('</svg>'); (figs / name).write_text('\n'.join(parts)); print(name, round((figs / name).stat().st_size / 1024), 'KB')
if __name__ == '__main__':
    done = [c for c in CASES if (out / c / 'W123_raw.png').exists()]
    for i in range(0, len(done), 3): sheet(done[i:i + 3], f'start_moves_{i // 3 + 1}.svg')
    profiles(done, 'column_profiles.svg')
