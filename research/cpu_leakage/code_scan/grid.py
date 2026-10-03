"""Summary grid: rows = cases, columns = keys; each tile is the left `bw` raw columns (full height) scaled by `scale`.
Pads: yellow line marks the 64-px pad. Raw coordinates throughout (nothing flipped back)."""
import sys, pathlib
from PIL import Image, ImageDraw, ImageFont
root = pathlib.Path('/data/cpu2'); font = ImageFont.truetype('/usr/share/fonts/msttcore/arial.ttf', 17)
labels = {'id': 'original', 'ch': 'content ←→', 'cv': 'content ↑↓', 'sh': 'style ←→', 'sv': 'style ↑↓', 'padL': 'pad L 64', 'padR': 'pad R 64', 'padT': 'pad T 64', 'padB': 'pad B 64', 'input': 'content'}
def tile(which, case, k, bw, scale):
    p = root / 'out' / which / case / ('input.png' if k == 'input' else k + '_raw.png')
    if not p.exists(): return None
    im = Image.open(p).convert('RGB').crop((0, 0, bw, 480)); im = im.resize((int(bw * scale), int(480 * scale)), Image.LANCZOS); dr = ImageDraw.Draw(im); q = int(64 * scale)
    if k == 'padL': dr.line([(q, 0), (q, im.height)], fill=(255, 230, 0), width=2)
    if k == 'padT': dr.line([(0, q), (im.width, q)], fill=(255, 230, 0), width=2)
    if k == 'padB': dr.line([(0, im.height - q), (im.width, im.height - q)], fill=(255, 230, 0), width=2)
    return im
def build(which, cases, keys, out, bw=160, scale=0.6):
    tw, th = int(bw * scale), int(480 * scale); gap = 6; lw = 170; top = 28
    W = lw + len(keys) * (tw + gap); H = top + len(cases) * (th + gap)
    sheet = Image.new('RGB', (W, H), (10, 10, 10)); dr = ImageDraw.Draw(sheet)
    for j, k in enumerate(keys): dr.text((lw + j * (tw + gap), 6), labels.get(k, k), fill=(243, 240, 231), font=font)
    for i, c in enumerate(cases):
        y = top + i * (th + gap); seq, sid = c.split('_f0_'); dr.text((8, y + 6), f'{seq}\n× {sid}', fill=(243, 240, 231), font=font)
        for j, k in enumerate(keys):
            t = tile(which, c, k, bw, scale)
            if t is not None: sheet.paste(t, (lw + j * (tw + gap), y))
    sheet.save(out, optimize=True); print(out, sheet.size)
if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(','), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 160, float(sys.argv[6]) if len(sys.argv) > 6 else 0.6)
