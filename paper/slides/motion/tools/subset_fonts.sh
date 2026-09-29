#!/usr/bin/env bash
# 生成随包字体子集（Actions 机器没有中文字体；两款均为 OFL 许可，可再分发）：
#   DeckSans.otf = Noto Sans SC Black 子集（只含 src/*.tsx 里出现的非 ASCII 字符 + 全部 ASCII）
#   DeckMono.ttf = Liberation Mono Bold（整字体，等宽数字）
# 依赖：fonttools（pyftsubset）。改了 TSX 文案后重跑一次。
set -euo pipefail
cd "$(dirname "$0")/.."
SANS_SRC=${SANS_SRC:-/usr/share/fonts/google-noto-cjk/NotoSansSC-Black.otf}
MONO_SRC=${MONO_SRC:-/usr/share/fonts/liberation-mono/LiberationMono-Bold.ttf}
mkdir -p public/fonts
python3 - <<'PY' > /tmp/deck_chars.txt
import glob,re
s=''.join(open(f,encoding='utf-8').read() for f in glob.glob('src/*.tsx'))
print(''.join(sorted({c for c in s if ord(c)>127})))
PY
pyftsubset "$SANS_SRC" --text-file=/tmp/deck_chars.txt --unicodes="U+0020-007E" \
  --layout-features='*' --output-file=public/fonts/DeckSans.otf
cp "$MONO_SRC" public/fonts/DeckMono.ttf
ls -la public/fonts
