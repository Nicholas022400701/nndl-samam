"""Raw-coordinate panel galleries: one row per case, panels = the raw network outputs (not flipped back) so a boundary-locked
structure stays where the network put it. Pads: the dashed line marks the 64-px pad; the retained frame is to its right/left."""
import sys, pathlib, json
from PIL import Image, ImageDraw, ImageFont
root = pathlib.Path('/data/cpu2'); font = ImageFont.truetype('/usr/share/fonts/msttcore/arial.ttf', 20); small = ImageFont.truetype('/usr/share/fonts/msttcore/arial.ttf', 16)
def build(which, cases, keys, out, labels=None, pw=428):
    rows = []
    for c in cases:
        d = root / 'out' / which / c; row = []
        for k in keys:
            p = d / (k + '_raw.png') if k != 'style' else d / 'style.png'
            if not p.exists(): row.append(None); continue
            im = Image.open(p).convert('RGB'); s = pw / im.width; ph = int(round(im.height * s)); im = im.resize((pw, ph), Image.LANCZOS)
            dr = ImageDraw.Draw(im)
            if k in ('padL', 'padR', 'padT', 'padB'):
                q = int(round(64 * s))
                if k == 'padL': dr.line([(q, 0), (q, ph)], fill=(255, 230, 0), width=3)
                if k == 'padR': dr.line([(pw - q, 0), (pw - q, ph)], fill=(255, 230, 0), width=3)
                if k == 'padT': dr.line([(0, q), (pw, q)], fill=(255, 230, 0), width=3)
                if k == 'padB': dr.line([(0, ph - q), (pw, ph - q)], fill=(255, 230, 0), width=3)
            lab = (labels or {}).get(k, k); tw = dr.textlength(lab, font=small) + 12
            dr.rectangle((pw - tw, 0, pw, 24), fill=(10, 10, 10)); dr.text((pw - tw + 6, 3), lab, fill=(243, 240, 231), font=small)
            row.append(im)
        rows.append((c, row))
    ph = max(im.height for _, r in rows for im in r if im is not None); gap = 6; lw = 150
    W = lw + len(keys) * (pw + gap); H = len(rows) * (ph + gap)
    sheet = Image.new('RGB', (W, H), (10, 10, 10)); dr = ImageDraw.Draw(sheet)
    for i, (c, row) in enumerate(rows):
        y0 = i * (ph + gap); dr.text((8, y0 + 8), c.replace('_f0_', ' × '), fill=(243, 240, 231), font=font)
        for j, im in enumerate(row):
            if im is not None: sheet.paste(im, (lw + j * (pw + gap), y0))
    sheet.save(out, optimize=True); print(out, sheet.size)
if __name__ == '__main__':
    which = sys.argv[1]; cases = sys.argv[2].split(','); keys = sys.argv[3].split(','); out = sys.argv[4]
    build(which, cases, keys, out, labels={'id': 'original', 'ch': 'content flipped ←→ (raw)', 'cv': 'content flipped ↑↓ (raw)', 'sh': 'style flipped ←→', 'sv': 'style flipped ↑↓', 'padL': 'pad left 64 (raw)', 'padR': 'pad right 64 (raw)', 'padT': 'pad top 64 (raw)', 'padB': 'pad bottom 64 (raw)', 'style': 'style'})
