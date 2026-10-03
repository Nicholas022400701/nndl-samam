"""Reading sheets (sandbox only, not pushed): per case, the left 100 px of the raw output at 1.5x for id / roll4 / W4 / W4cyc / W123 /
Wall / E / G, plus the 200-px band around column W/2 for id and roll4, and the right 100 px for roll4 and rev4-scope variants."""
import pathlib, sys
from PIL import Image, ImageDraw
out = pathlib.Path('/data/cpu2/out/layer')
def sheet(case, keys, dst, scale=1.5):
    d = out / case; tiles = []
    for k in keys:
        name, kind = k.split(':') if ':' in k else (k, 'L')
        p = d / (name + '_raw.png')
        if not p.exists(): continue
        im = Image.open(p).convert('RGB'); w = im.width; m = w // 2
        crop = {'L': im.crop((0, 0, 100, 480)), 'R': im.crop((w - 100, 0, w, 480)), 'M': im.crop((m - 100, 0, m + 100, 480))}[kind]
        tiles.append((f'{name} {kind}', crop.resize((int(crop.width * scale), int(480 * scale)), Image.LANCZOS)))
    W = sum(t.width + 6 for _, t in tiles); H = int(480 * scale) + 22
    s = Image.new('RGB', (W, H), 'black'); dr = ImageDraw.Draw(s); x = 0
    for t, im in tiles: s.paste(im, (x, 22)); dr.text((x + 2, 5), t, fill='white'); x += im.width + 6
    s.save(dst); return s.size
if __name__ == '__main__':
    case = sys.argv[1]
    print(sheet(case, ['id', 'roll4', 'W4', 'W4cyc', 'W123', 'Wall', 'E', 'G'], f'/tmp/read_{case}_left.png'))
    print(sheet(case, ['id:M', 'roll4:M', 'id:R', 'roll4:R', 'E:R', 'G:R', 'E2', 'G1M1'], f'/tmp/read_{case}_mid.png'))
