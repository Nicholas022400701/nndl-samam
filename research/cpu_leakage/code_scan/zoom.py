"""Left-band zoom strips: crop the first `bw` raw columns (full height) of each key's raw output, 1:1 pixels, tiled with labels.
Pads: the yellow line marks the 64-px pad; everything left of it is padding that is cropped away in the aligned output."""
import sys, pathlib
from PIL import Image, ImageDraw, ImageFont
root = pathlib.Path('/data/cpu2'); font = ImageFont.truetype('/usr/share/fonts/msttcore/arial.ttf', 18)
labels = {'id': 'original', 'ch': 'content ←→ (raw)', 'cv': 'content ↑↓ (raw)', 'sh': 'style ←→', 'sv': 'style ↑↓', 'padL': 'pad L 64 (raw)', 'padR': 'pad R 64 (raw)', 'padT': 'pad T 64 (raw)', 'padB': 'pad B 64 (raw)', 'input': 'content input'}
def build(which, case, keys, out, bw=200, scale=1):
    d = root / 'out' / which / case; tiles = []
    for k in keys:
        p = d / ('input.png' if k == 'input' else k + '_raw.png')
        if not p.exists(): continue
        im = Image.open(p).convert('RGB'); crop = im.crop((0, 0, min(bw, im.width), im.height))
        if scale != 1: crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        dr = ImageDraw.Draw(crop)
        if k == 'padL': dr.line([(64 * scale, 0), (64 * scale, crop.height)], fill=(255, 230, 0), width=2)
        if k == 'padT': dr.line([(0, 64 * scale), (crop.width, 64 * scale)], fill=(255, 230, 0), width=2)
        if k == 'padB': dr.line([(0, crop.height - 64 * scale), (crop.width, crop.height - 64 * scale)], fill=(255, 230, 0), width=2)
        tiles.append((labels.get(k, k), crop))
    gap = 8; th = 26; w = sum(t.width for _, t in tiles) + gap * (len(tiles) + 1); h = max(t.height for _, t in tiles) + th + gap
    sheet = Image.new('RGB', (w, h), (10, 10, 10)); dr = ImageDraw.Draw(sheet); x = gap
    for lab, t in tiles:
        dr.text((x, 4), lab, fill=(243, 240, 231), font=font); sheet.paste(t, (x, th)); x += t.width + gap
    sheet.save(out, optimize=True); print(out, sheet.size)
if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 200, int(sys.argv[6]) if len(sys.argv) > 6 else 1)
