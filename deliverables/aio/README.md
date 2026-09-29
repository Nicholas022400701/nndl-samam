# nndl-samam · all-in-one archive

AI3003 NNDL course project — SaMam: reproduction · attribution · ablation · video / efficiency.
Team: 区梓灏 (lead, corresponding: u430034051@mail.bnbu.edu.cn), 庞一诺, 姚堰水, 陈梓涵, 王思皓.

The archive is split into parts (each under 2 GB) attached to one GitHub release of the private repository.
Every part has a `MANIFEST.sha256` at its root (`sha256sum -c MANIFEST.sha256` to verify); the release notes carry the sha256 of every part.

| part | contents |
|---|---|
| `nndl-samam-<sha>.bundle` | full git history (`git clone nndl-samam-<sha>.bundle nndl-samam`) |
| part1 `code-slides-paper` | `nndl-samam/` — working tree at the release commit: `train/` `app/` `tools/` `mech/` `results/r1 r2 r3` `paper/` (LaTeX of both reports, slides source, speaker script); `nndl-samam/paper/slides/media/` — the five mp4 clips the deck needs (three Remotion clips + two DAVIS demo grids), so `paper/slides/index.html` opens complete from disk; `reports/` — `final_report_837edf4.pdf`, `progress_report_6532548.pdf`, `SaMam_speaker_script_bilingual_9a1f2d8.docx` (EN/ZH speaker script); `demo_video/` — the DAVIS demo clips (grid + flicker, typical + exception) with their SVG posters and README |
| part2 `weights` | `weights/lab-weights/` — official SaMam checkpoints (`SaMam_patchsize_x4.ckpt`, `SaMam_patchsize_x8.ckpt`), `art_inception.pth` (ArtFID), `vgg_normalised.pth`; `weights/lab-refnets/` — baseline nets: AdaIN decoder, StyTR² (embedding / transformer / decoder, iter 160000), RAFT (`raft_large_C_T_SKHT_V2`), `vgg_normalised.pth`; `weights/lab-ckpt-a/` — two checkpoints saved by our own training run (model weights only; see `train/` and `results/r2`) |
| part3 `data512-content` | `data512/content/` — the 10,000 content images (512², seed 2026 subset) |
| part4 `data512-style` | `data512/style/` — the 10,000 style paintings (512², same subset) |

Slides: open `nndl-samam/paper/slides/index.html` in a browser (→ / Space to advance, N speaker cues, P print view; `?novideo` disables the clips).
Speaker script: `nndl-samam/paper/slides/script/SCRIPT.md` (source) and `reports/*.docx` (formatted EN/ZH).
Reports: LaTeX in `nndl-samam/paper/{progress,final}/main.tex` + `paper/refs.bib`; compiled PDFs in `reports/`.
Not included: per-run checkpoints of the ablation runs (they stayed in the T4 job outputs); ask if needed.
