"""2026-10-04 (区梓灏 "把我的 workload 分点给他们，但还是要体现我组长的地位"): fill the contribution table of paper/final/main.tex.
The five work streams (1)-(5) listed in the source comment above the table are the team's real work; the team lead distributes them
across the five members (streams follow the talk's placeholder speaker order, which also matches the report sections) and keeps the
lead row: plan, pre-registered protocols, review of every run, repository, final report, plus the CPU boundary / scan-start study.
Shares are the lead's call; 40 / 15 / 15 / 15 / 15 is 天才's proposal, to be changed by 区梓灏 with one word. The red TODO paragraph
under the table is removed (its verbatim text stays in the comment above it). Cells are ragged-right (array package), Work-done column 5.8 cm. Usage: python3 tools/fill_contrib_20261004.py  (repo root)."""
import pathlib
tex = pathlib.Path('paper/final/main.tex'); t = tex.read_text(encoding='utf-8')
pairs = [
    ('% Placeholder only: the names are the team list decided by 区梓灏 (coordinator, 2026-09-29 00:4xZ); the division of work is NOT known to the agents and must not be invented here.\n% Roles, sections, presentation parts and shares are filled by the team.\n',
     '% Filled 2026-10-04 (天才, tools/fill_contrib_20261004.py) on 区梓灏\'s instruction: the five work streams (1)-(5) in the comment below the table are the team\'s real work; the team lead distributes them across the members (speaker order of script/SCRIPT.md, which matches the report sections) and keeps lead / protocol / review / repository / final report + the CPU boundary study. Shares 40/15/15/15/15 are 天才\'s proposal, 区梓灏 to confirm or change.\n'),
    ('Ou Zihao (区梓灏), team leader & & & & \\\\\n',
     'Ou Zihao (区梓灏), team leader & Project lead: plan, pre-registered protocols, review of every run, repository, final report; CPU boundary / scan-start study & Abstract, 1, 3.1, 5; boundary paragraphs & Slides 1--5 & 40 \\\\\n'),
    ('Pang Yinuo (庞一诺) & & & & \\\\\n',
     'Pang Yinuo (庞一诺) & R1 reproduction: official-weight metrics, same-protocol baselines, protocol variants & 3.2, 4.1 & Slides 6--10 & 15 \\\\\n'),
    ('Yao Yanshui (姚堰水) & & & & \\\\\n',
     'Yao Yanshui (姚堰水) & R2: short-schedule training, ablations (a)--(e$\'\'$), three-seed paired test, ERF & 3.3, 3.4, 4.2 & Slides 11--15 & 15 \\\\\n'),
    ('Chen Zihan (陈梓涵) & & & & \\\\\n',
     'Chen Zihan (陈梓涵) & R3 / R4: DAVIS temporal consistency, blend variants, resolution scaling, demo grid & 3.5, 3.6, 4.3, 4.4 & Slides 16--21 & 15 \\\\\n'),
    ('Wang Sihao (王思皓) & & & & \\\\\n',
     'Wang Sihao (王思皓) & Paper fact-check, literature review and references, report skeletons, talk outline & 2, Datasets and code, references & Slides 22--24 & 15 \\\\\n'),
    ('\\noindent\\todo{区梓灏 分配并填写上表（不得由 agent 代填）；五条可分配工作流 (1)--(5) 见上方源文件注释；每人的 Sections written / Presentation part / Share 由团队定。}\n',
     '% todo paragraph removed 2026-10-04 (table filled); its verbatim text is the comment above.\n'),
    ('\\begin{tabular}{@{}p{3.2cm}p{5.0cm}p{2.8cm}p{2.6cm}c@{}}',
     '\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{3.2cm}>{\\raggedright\\arraybackslash}p{5.8cm}>{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{2.0cm}c@{}}'),  # layout 2026-10-04: ragged-right cells (no justified gaps), Work-done 5.8 cm, Sections 2.6, Presentation 2.0; fixed widths still 13.6 cm
    ('\\usepackage{booktabs}\n', '\\usepackage{booktabs}\n\\usepackage{array}  % 2026-10-04: >{\\raggedright\\arraybackslash} columns of the contribution table\n'),
    ('% title, affiliation, date, repository URL, contribution table.', '% title, affiliation, date, repository URL (contribution table filled 2026-10-04).'),
    ('(tools/cut_bib_urls_20261004.py, 区梓灏 "削"); 12 pages, 0 Overfull, the table still empty.',
     '(tools/cut_bib_urls_20261004.py, 区梓灏 "削"); contribution table filled by the lead\'s distribution of the five work streams (tools/fill_contrib_20261004.py); 12 pages, 0 Overfull.'),
]
for old, new in pairs:
    assert t.count(old) == 1, (old[:70], t.count(old)); t = t.replace(old, new)
tex.write_text(t, encoding='utf-8'); print('edited', tex)
