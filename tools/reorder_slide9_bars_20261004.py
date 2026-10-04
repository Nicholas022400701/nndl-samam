"""2026-10-04 (区梓灏 "这个图排序都不对"): slide 9 (src/m09.html) listed the two bar groups as AdaIN / SaMam x8 / StyTR², which is
neither the spoken order of script §09 ("0.468 against 0.534 for StyTR-squared and 0.615 for AdaIN", revealed by [click ×3]) nor the
column order of the comparison grid on the same page (SaMam x8, StyTR², AdaIN). Both groups now read SaMam x8 / StyTR² / AdaIN; bar
widths, values and src comments are untouched. Usage: python3 tools/reorder_slide9_bars_20261004.py && cd paper/slides && python3 tools/build.py"""
import pathlib, re
p = pathlib.Path('paper/slides/src/m09.html'); t = p.read_text(encoding='utf-8')
lines = t.split('\n'); out = []; i = 0; groups = 0
while i < len(lines):
    ln = lines[i]
    if ln.strip().startswith('<div class="h">') and i + 3 < len(lines) and all('class="row frag' in lines[i + k] for k in (1, 2, 3)):
        rows = lines[i + 1:i + 4]
        byLab = {re.search(r'<span class="lab">([^<]+)</span>', r).group(1): r for r in rows}
        assert set(byLab) == {'AdaIN', 'SaMam x8', 'StyTR²'}, set(byLab)
        out.append(ln); out += [byLab['SaMam x8'], byLab['StyTR²'], byLab['AdaIN']]; i += 4; groups += 1; continue
    out.append(ln); i += 1
assert groups == 2, groups
p.write_text('\n'.join(out), encoding='utf-8'); print('reordered', groups, 'bar groups in', p)
