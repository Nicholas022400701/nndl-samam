"""Reading sheets for PROTOCOL_scan_repair.md: left_<k>.svg — three face cases per sheet, the left 160 columns of id | Wseg | Wall |
pad64 at full resolution (sharp left-edge face gone / faint / stays); grid_<k>.svg — four cases per sheet, the four full frames at half
resolution (new face anywhere, region faces); zoom_reading.svg — four enlarged spots that were unclear at sheet scale. SVG wrappers
with embedded JPEG (text files, pushable); PNG copies are written next to them for local viewing (not pushed)."""
import sys, io, base64, pathlib
sys.path.insert(0, '/data/cpu2/code')
from PIL import Image, ImageDraw
import repair_scan as R
root = pathlib.Path('/data/cpu2'); out = root / 'out' / 'repair'; fig = out / 'figures_repair'; fig.mkdir(exist_ok=True)
VARS = ['id', 'Wseg', 'Wall', 'pad64']
def load(case, v): return Image.open(out / case / (v + '_raw.png')).convert('RGB')
def label(im, txt, xy=(6, 4)):
    d = ImageDraw.Draw(im); d.rectangle([xy[0] - 4, xy[1] - 2, xy[0] + 7 * len(txt) + 4, xy[1] + 14], fill=(0, 0, 0)); d.text(xy, txt, fill=(255, 255, 255)); return im
def svgWrap(im, path, q=85):
    b = io.BytesIO(); im.save(b, 'JPEG', quality=q); data = base64.b64encode(b.getvalue()).decode()
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{im.width}" height="{im.height}" viewBox="0 0 {im.width} {im.height}"><image width="{im.width}" height="{im.height}" href="data:image/jpeg;base64,{data}"/></svg>')
    im.save(path.with_suffix('.png')); print(path.name, path.stat().st_size)
def sheetLeft(cases, k, cols=160):
    rows = []
    for case in cases:
        if not (out / case / 'pad64_raw.npy').exists(): continue
        row = Image.new('RGB', (len(VARS) * (cols + 8), 480), (20, 20, 20))
        for i, v in enumerate(VARS): row.paste(label(load(case, v).crop((0, 0, cols, 480)), f'{case} {v}'), (i * (cols + 8), 0))
        rows.append(row)
    if not rows: return
    sheet = Image.new('RGB', (rows[0].width, len(rows) * 488), (20, 20, 20))
    for j, r in enumerate(rows): sheet.paste(r, (0, j * 488))
    svgWrap(sheet, fig / f'left_{k}.svg')
def sheetFull(case):
    if not (out / case / 'pad64_raw.npy').exists(): return
    ims = [label(load(case, v), f'{case} {v}') for v in VARS]; w, h = ims[0].size; w2, h2 = w // 2, h // 2
    g = Image.new('RGB', (2 * w2 + 8, 2 * h2 + 8), (20, 20, 20))
    for i, im in enumerate(ims): g.paste(im.resize((w2, h2), Image.LANCZOS), ((i % 2) * (w2 + 8), (i // 2) * (h2 + 8)))
    svgWrap(g, fig / f'full_{case}.svg', q=80)
def sheetGrid(cases, name, q=75):
    rows = []
    for case in cases:
        ims = [label(load(case, v), f'{case} {v}') for v in VARS]; w, h = ims[0].size; w2, h2 = w // 2, h // 2
        row = Image.new('RGB', (4 * (w2 + 8), h2), (20, 20, 20))
        for i, im in enumerate(ims): row.paste(im.resize((w2, h2), Image.LANCZOS), (i * (w2 + 8), 0))
        rows.append(row)
    sheet = Image.new('RGB', (rows[0].width, len(rows) * (rows[0].height + 8)), (20, 20, 20))
    for j, r in enumerate(rows): sheet.paste(r, (0, j * (r.height + 8)))
    svgWrap(sheet, fig / f'grid_{name}.svg', q=q)
def zoomRow(case, box, scale):
    ims = [Image.open(out / case / (v + '_raw.png')).crop(box) for v in VARS]; w, h = ims[0].size; W, Hh = int(w * scale), int(h * scale)
    r = Image.new('RGB', (4 * (W + 6), Hh + 18), (20, 20, 20)); d = ImageDraw.Draw(r)
    for i, im in enumerate(ims): r.paste(im.resize((W, Hh), Image.LANCZOS), (i * (W + 6), 18)); d.text((i * (W + 6) + 4, 2), f'{case} {VARS[i]} {box}', fill=(255, 255, 255))
    return r
def sheetZoom():
    rows = [zoomRow('lady-running_f0_s00', (0, 0, 120, 240), 2.0), zoomRow('cows_f0_s00', (0, 0, 320, 180), 1.6), zoomRow('rhino_f0_s05', (0, 0, 200, 200), 1.6), zoomRow('horsejump-high_f0_s00', (656, 200, 856, 480), 1.3)]
    W = max(r.width for r in rows); H = sum(r.height + 6 for r in rows); sheet = Image.new('RGB', (W, H), (20, 20, 20)); y = 0
    for r in rows: sheet.paste(r, (0, y)); y += r.height + 6
    svgWrap(sheet, fig / 'zoom_reading.svg', q=80)
if __name__ == '__main__':
    faces = [f'{s}_f0_{t}' for s, t in R.FACES]; allCases = [f'{s}_f0_{t}' for s, t in R.CASES]
    for k in range(3): sheetLeft(faces[3 * k:3 * k + 3], k + 1)
    for k in range(0, 29, 4): sheetGrid(allCases[k:k + 4], f'{k // 4 + 1:02d}')
    sheetZoom()
