# -*- coding: utf-8 -*-
"""Compact single-column layout for paper/progress/main.tex and paper/final/main.tex (coordinator 05:2xZ):
10pt, 2 cm margins, small captions, footnotesize tables, footnotesize references with tight \bibsep, tighter float
skips. The course text prescribes only the 9-12 page range, no font size or margins."""
import sys
from condense_lib import Doc
for path in sys.argv[1:]:
    d = Doc(path)
    d.replace_exact(r"\documentclass[11pt,a4paper]{article}", r"\documentclass[10pt,a4paper]{article}")
    d.replace_exact(r"\usepackage[margin=1in]{geometry}", r"\usepackage[margin=2cm]{geometry}")
    d.replace_exact(r"\usepackage{caption}", r"\usepackage[font=small,skip=4pt]{caption}")
    d.replace_exact(r"\setlist{nosep}", "\n".join([
        r"\setlist{nosep}",
        r"% compact layout (2026-09-29, coordinator): the course prescribes only 9--12 pages, no font size or margins.",
        r"\providecommand{\bibfont}{}\renewcommand{\bibfont}{\footnotesize}\setlength{\bibsep}{1.5pt}",
        r"\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}\setlength{\floatsep}{6pt plus 1pt minus 1pt}\setlength{\intextsep}{6pt plus 1pt minus 1pt}"]))
    n = d.text().count(r"\centering\small")
    d.replace_exact(r"\centering\small", r"\centering\footnotesize", count=n)
    d.save(); print(path, 'tables ->footnotesize:', n)
