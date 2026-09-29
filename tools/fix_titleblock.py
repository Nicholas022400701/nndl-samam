# -*- coding: utf-8 -*-
"""Move the two red \todo lines out of the last \author cell (an unbreakable tabular cell -> 464 pt Overfull box)
into \date as a wrapped \parbox; same wording, shortened; details stay in the % TODO comment below."""
import sys
from condense_lib import Doc
for path in sys.argv[1:]:
    d = Doc(path)
    d.replace_exact(r"""Wang Sihao (王思皓)\\[4pt]
\normalsize \todo{student IDs and affiliation --- not supplied yet, 区梓灏 to fill (do not guess)}\\
\normalsize \todo{Latin spelling and name order of all five authors (Ou Zihao / Zihao Ou; Pang Yinuo, Yao Yanshui, Chen Zihan, Wang Sihao) --- proposed by the coordinator, 区梓灏 to confirm}}""",
        r"""Wang Sihao (王思皓)}""")
    week = '9' if 'progress' in path else '14'
    d.replace_exact(r"\date{\todo{submission date, Week %s}}" % week,
        r"\date{\todo{submission date, Week %s}\\[3pt]\normalsize\parbox{0.9\textwidth}{\centering\todo{student IDs and affiliation --- not supplied yet, 区梓灏 to fill (do not guess); Latin spelling and name order of the five authors (Ou Zihao / Zihao Ou; Pang Yinuo, Yao Yanshui, Chen Zihan, Wang Sihao) proposed by the coordinator, 区梓灏 to confirm}}}" % week)
    d.save(); print(path, 'ok')
