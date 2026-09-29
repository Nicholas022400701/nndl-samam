#!/usr/bin/env bash
# Build the two fonts that travel with the source bundle (the render machines have no guaranteed fonts; both are OFL-licensed, redistributable):
#   DeckSans.otf = Noto Sans SC Black (weight 900), subset to U+0020–007E plus every non-ASCII character used in src/*.tsx
#                  (Latin + a few symbols only: ² → Δ × · ≠ −; no CJK glyphs are kept, the deck is English)
#   DeckMono.ttf = Liberation Mono Bold (whole font, monospaced digits)
# Requires fonttools (pyftsubset). Re-run after changing any on-screen text in the TSX files.
set -euo pipefail
cd "$(dirname "$0")/.."
SANS_SRC=${SANS_SRC:-/usr/share/fonts/google-noto-cjk/NotoSansSC-Black.otf}
MONO_SRC=${MONO_SRC:-/usr/share/fonts/liberation-mono/LiberationMono-Bold.ttf}
mkdir -p public/fonts
python3 - <<'PY' > /tmp/deck_chars.txt
import glob
s = ''.join(open(f, encoding='utf-8').read() for f in glob.glob('src/*.tsx'))
print(''.join(sorted({c for c in s if ord(c) > 127})))
PY
echo "non-ASCII characters used: $(cat /tmp/deck_chars.txt)"
pyftsubset "$SANS_SRC" --text-file=/tmp/deck_chars.txt --unicodes="U+0020-007E" \
  --layout-features='*' --output-file=public/fonts/DeckSans.otf
cp "$MONO_SRC" public/fonts/DeckMono.ttf
# every on-screen non-ASCII character must have a glyph in the font that draws it (SANS text falls back to DeckMono per glyph)
python3 - <<'PY'
from fontTools.ttLib import TTFont
chars = open('/tmp/deck_chars.txt', encoding='utf-8').read().strip()
sans = TTFont('public/fonts/DeckSans.otf').getBestCmap()
mono = TTFont('public/fonts/DeckMono.ttf').getBestCmap()
print('DeckSans weight', TTFont('public/fonts/DeckSans.otf')['OS/2'].usWeightClass, 'glyphs', len(sans))
print('missing in DeckSans:', [c for c in chars if ord(c) not in sans] or 'none')
print('missing in DeckMono:', [c for c in chars if ord(c) not in mono] or 'none')
assert not [c for c in chars if ord(c) not in sans and ord(c) not in mono], 'a character has no glyph in either font'
PY
ls -la public/fonts
