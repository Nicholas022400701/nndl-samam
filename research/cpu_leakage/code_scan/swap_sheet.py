"""Scan-variant sheet: rows = cases; per case the left 200 and right 200 raw columns (1:1) for original, swap34, rev4, rev3."""
import sys, pathlib
from PIL import Image, ImageDraw, ImageFont
root = pathlib.Path('/data/cpu2'); font = ImageFont.truetype('/usr/share/fonts/msttcore/arial.ttf', 18)
def build(cases, variants, out, bw=200, scale=0.75):
    tw, th = int(bw * scale), int(480 * scale); gap = 6; pair = 2 * tw + gap; lw = 150; top = 30
    W = lw + len(variants) * (pair + 2 * gap); Hh = top + len(cases) * (th + gap)
    sheet = Image.new('RGB', (W, Hh), (10, 10, 10)); dr = ImageDraw.Draw(sheet)
    for j, v in enumerate(variants): dr.text((lw + j * (pair + 2 * gap), 6), f'{v}:  left {bw} | right {bw}', fill=(243, 240, 231), font=font)
    for i, c in enumerate(cases):
        y = top + i * (th + gap); dr.text((8, y + 6), c.replace('_f0_', '\n× '), fill=(243, 240, 231), font=font)
        for j, v in enumerate(variants):
            p = root / 'out' / 'samam' / c / 'id_raw.png' if v == 'original' else root / 'out' / 'swap' / c / (v + '_both_raw.png')
            if not p.exists(): continue
            im = Image.open(p).convert('RGB'); Wd = im.width; x = lw + j * (pair + 2 * gap)
            sheet.paste(im.crop((0, 0, bw, 480)).resize((tw, th), Image.LANCZOS), (x, y)); sheet.paste(im.crop((Wd - bw, 0, Wd, 480)).resize((tw, th), Image.LANCZOS), (x + tw + gap, y))
    sheet.save(out, optimize=True); print(out, sheet.size)
if __name__ == '__main__':
    build(sys.argv[1].split(','), sys.argv[2].split(','), sys.argv[3], scale=float(sys.argv[4]) if len(sys.argv) > 4 else 0.75)
