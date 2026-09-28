"""修复早先经 GitHub MCP push_files 推上仓库的图片：MCP 的 content 只能是文本，PNG/JPG 当时被 base64 后当文本推了，
仓库里存的是 base64 ASCII（`file x.png` 显示 "ASCII text"），不是图片。已知受影响：results/r1/samples_teaser_r512.jpg、
results/r1/samples/grid_x8_r512_mamba.jpg、results/r1/official_samples_grid_x8_mamba.jpg、results/r1/official_samples_sel/*.jpg
（mech/figs/*.png 已删、改推 SVG）。在有 git 写权限的检出里运行：
  python3 common/fix_b64_images.py            # 只报告
  python3 common/fix_b64_images.py --apply    # 原地解码，然后 git add/commit/push
判定：扩展名是图片、文件头不是 PNG/JPEG 魔数、且全文只含 base64 字符。"""
import argparse, base64, glob, os, re, sys
MAGIC = (b'\x89PNG', b'\xff\xd8\xff')
def isB64Text(p):
    b = open(p, 'rb').read()
    if b[:4].startswith(MAGIC[0]) or b[:3] == MAGIC[1] or not b:
        return False
    return re.fullmatch(rb'[A-Za-z0-9+/=\s]+', b) is not None
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('paths', nargs='*', default=['results/r1', 'mech/figs'])
    a = ap.parse_args()
    hits = []
    for root in a.paths:
        for p in glob.glob(os.path.join(root, '**', '*'), recursive=True):
            if p.lower().endswith(('.png', '.jpg', '.jpeg')) and os.path.isfile(p) and isB64Text(p):
                hits.append(p)
    for p in hits:
        if a.apply:
            raw = base64.b64decode(open(p, 'rb').read())
            ok = raw[:4].startswith(MAGIC[0]) or raw[:3] == MAGIC[1]
            if ok:
                open(p, 'wb').write(raw)
            print(('fixed ' if ok else 'SKIP (decoded bytes are not an image) ') + p, len(raw))
        else:
            print('base64-text image:', p, os.path.getsize(p))
    if not hits:
        print('no base64-text images under', a.paths)
    return 0
if __name__ == '__main__':
    sys.exit(main())
