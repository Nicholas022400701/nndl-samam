# nndl-samam · all-in-one archive — part 1 (code · slides · paper), commit {{SHA7}}

AI3003 NNDL course project — SaMam: reproduction · attribution · ablation · video / efficiency.
Team: 区梓灏 (lead, corresponding: u430034051@mail.bnbu.edu.cn), 庞一诺, 姚堰水, 陈梓涵, 王思皓.

Built from commit `{{SHA}}` on {{DATE}}. Verify everything: `sha256sum -c MANIFEST.sha256` (lists every file in this zip).

| folder / file | contents |
|---|---|
| `nndl-samam/` | working tree of the repository at the commit above: `train/` `app/` `tools/` `mech/` `results/r1 r2 r3` `paper/` (LaTeX of both reports, slides source, speaker script; compiled PDFs in `paper/build/`). `paper/slides/media/` holds the five mp4 clips the deck needs (three Remotion clips + two DAVIS demo grids, taken from release `{{VIDEOTAG}}`), so `paper/slides/index.html` opens complete from disk |
| `slides_single/{{HTML}}` | the whole deck as ONE html file (css, js, figures and the five clips embedded; the clips play from blob: URLs). Copy this single file to the presentation PC and open it in Chrome or Edge; the `.sha256` and `.manifest.json` beside it list what was embedded |
| `reports/` | `final_report_{{BUILDSHA}}.pdf`, `progress_report_{{BUILDSHA}}.pdf` (compiled by the paper workflow from commit {{BUILDSHA}}; same bytes as `nndl-samam/paper/build/`), `SaMam_speaker_script_bilingual_{{SCRIPTSHA}}.docx` (EN/ZH speaker script rendered from `paper/slides/script/SCRIPT.md`, last changed in commit {{SCRIPTSHA}}) |
| `demo_video/` | DAVIS demo: the two grid clips (typical · dog × Naive Art Primitivism, exception · cows × Rococo), their SVG posters and `README.md` (sha256, warping errors, reproduction steps). The two `*_flicker.mp4` renders are not in this zip; they are in `demo_video/` of release `allinone-39120e5`, part 1 |

Beside this zip on the same release: `nndl-samam-{{SHA7}}.bundle` — full git history, `git clone nndl-samam-{{SHA7}}.bundle nndl-samam`.
Parts 2–4 (weights, data512) have not changed since 2026-09-30 and stay on release `allinone-39120e5`.

Slides: open `nndl-samam/paper/slides/index.html` or the single file in a browser (→ / Space to advance, N speaker cues, P print view; `?novideo` disables the clips).
Speaker script: `nndl-samam/paper/slides/script/SCRIPT.md` (source) and `reports/*.docx` (formatted EN/ZH).
Reports: LaTeX in `nndl-samam/paper/{progress,final}/main.tex` + `paper/refs.bib`; compiled PDFs in `reports/`.
Not included: per-run checkpoints of the ablation runs (they stayed in the T4 job outputs); ask if needed.
