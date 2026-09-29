# -*- coding: utf-8 -*-
"""Second compact-layout step for both tex files: tighter heading spacing via titlesec (section / subsection /
run-in paragraph), on top of tools/layout_compact.py."""
import sys
from condense_lib import Doc
for path in sys.argv[1:]:
    d = Doc(path)
    d.replace_exact(r"\providecommand{\bibfont}{}\renewcommand{\bibfont}{\footnotesize}\setlength{\bibsep}{1.5pt}",
        "\n".join([r"\providecommand{\bibfont}{}\renewcommand{\bibfont}{\footnotesize}\setlength{\bibsep}{1.5pt}",
                   r"\usepackage{titlesec}",
                   r"\titlespacing*{\section}{0pt}{2.2ex plus 0.6ex minus 0.2ex}{1.1ex plus 0.2ex}",
                   r"\titlespacing*{\subsection}{0pt}{1.8ex plus 0.5ex minus 0.2ex}{0.7ex plus 0.2ex}",
                   r"\titlespacing*{\paragraph}{0pt}{1.1ex plus 0.4ex minus 0.2ex}{1em}"]))
    d.save(); print(path, 'ok')
