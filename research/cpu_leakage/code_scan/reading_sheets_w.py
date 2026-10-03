"""Sandbox-only reading sheet for W1 / W2 / W3: each branch's own start segment, original vs warmed (top 100 rows, bottom 100 rows, right 100 px)."""
import pathlib, sys
from PIL import Image, ImageDraw
out = pathlib.Path('/data/cpu2/out/layer'); case = sys.argv[1]; d = out / case
im = {k: Image.open(d / f'{k}_raw.png').convert('RGB') for k in ['id', 'W1', 'W2', 'W3']}
w, h = im['id'].size
tiles = [('id top', im['id'].crop((0, 0, w, 100))), ('W1 top', im['W1'].crop((0, 0, w, 100))), ('id bottom', im['id'].crop((0, h - 100, w, h))), ('W2 bottom', im['W2'].crop((0, h - 100, w, h)))]
sheet = Image.new('RGB', (w, 4 * 112 + 4), 'black'); dr = ImageDraw.Draw(sheet)
for i, (name, t) in enumerate(tiles):
    sheet.paste(t, (0, i * 112 + 12)); dr.text((2, i * 112), name, fill='white')
sheet.save(f'/tmp/readw_{case}_tb.png')
right = Image.new('RGB', (2 * 106, h + 12), 'black'); dr = ImageDraw.Draw(right)
for i, k in enumerate(['id', 'W3']):
    right.paste(im[k].crop((w - 100, 0, w, h)), (i * 106, 12)); dr.text((i * 106 + 2, 0), k + ' right', fill='white')
right.save(f'/tmp/readw_{case}_r.png'); print('ok', case)
