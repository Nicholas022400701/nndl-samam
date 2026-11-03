from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile
p=Path('/data/analysis/cpu-study')
e=json.loads((p/'evidence.json').read_text())
sec=json.loads((p/'privacy-audit.json').read_text())
assert e['temporal']['sequenceCount']==5 and e['fullImageModelForwardCounts']['total']==413
s={(x['subset'],x['method']):x for x in e['summary']}
t={x['method']:x for x in e['temporal']['summary']}
cost={x['subset']:x for x in e['costSummary']}
labels={'id':'Original','mean4':'Four-view mean','median4':'Four-view median','reflect64':'Whole-image reflect-64','local64':'Locked local repair','flowBlend':'Original + flow blend','local64Flow':'Local repair + flow blend'}
groups={'newContentSameStyle':'Development style, four unseen contents','newContentNewStyle':'Twelve unseen styles, two unseen contents each'}
qualityTable=['| Held-out subset | Method | Cases | VGG style change, mean | VGG style change, median | Content VGG change, mean | SSIM change, mean |',
              '|---|---|---:|---:|---:|---:|---:|']
for g in groups:
    for m in ['mean4','median4','reflect64','local64']:
        r=s[g,m]
        qualityTable.append(f"| {groups[g]} | {labels[m]} | {r['cases']} | {r['styleDeltaPctMean']:+.2f}% | {r['styleDeltaPctMedian']:+.2f}% | {r['contentDeltaPctMean']:+.2f}% | {r['ssimDeltaMean']:+.5f} |")
temporalTable=['| Method | Mean warping error | Mean paired change vs. original | Mean VGG style distance | Mean content VGG distance | Mean SSIM |',
               '|---|---:|---:|---:|---:|---:|']
for m in ['id','mean4','median4','reflect64','local64','flowBlend','local64Flow']:
    r=t[m]
    temporalTable.append(f"| {labels[m]} | {r['warpMean']:.8f} | {r['pairedWarpDeltaPctMean']:+.2f}% | {r['styleVggMean']:.5f} | {r['contentVggMean']:.5f} | {r['ssimToContentMean']:.5f} |")
bySeq=e['temporal']['sequenceResults']
seqTable=['| Sequence | Original | Local repair | Original + flow blend | Local repair + flow blend | Local paired change |',
          '|---|---:|---:|---:|---:|---:|']
for seq in sorted({r['sequence'] for r in bySeq}):
    vals={r['method']:r for r in bySeq if r['sequence']==seq}
    seqTable.append('| '+seq+' | '+' | '.join(f"{vals[m]['warpMean']:.8f}" for m in ['id','local64','flowBlend','local64Flow'])+f" | {vals['local64']['warpDeltaPct']:+.2f}% |")
refs={'locked':'60f8c714e08c19db2a796b7ba89020447914b592','heldout':'20adaf581bfa8d707b4013ca10ef3d6649a5d8da',
      'evaluation':'d5924002597d390586c8e26688e95c521c6fabfd','temporal':'014073b226b7586942b96f05a9bdb1966d4bcfd2',
      'public':'797faff52fb38887f84bda67e0d46a60ed152a53'}
same=s['newContentSameStyle','local64'];new=s['newContentNewStyle','local64'];pad=s['newContentNewStyle','reflect64'];nc=cost['newContentNewStyle']
worst=max([r for r in e['localPairedChanges'] if r['subset']=='newContentNewStyle'],key=lambda r:r['styleDeltaPct'])
parity=e['cpuReferenceCheck']
report=f"""# Boundary-context sensitivity and the limits of inference-only repair

CPU-only experimental addendum to the SaMam course project. Completed 2026-09-30. This is a private research record, not a claim of a new architecture or state of the art. The existing final/progress reports, slides and scheduling workflow were not changed.

## Result in brief

- The original fixed-2D-coordinate hypothesis was too strong. In the development example, a horizontal content flip keeps the face fragment on the raw output's left edge, while a vertical flip changes its vertical location. The supported observation is boundary sensitivity, not a proven SSM mechanism.
- Reflect-padding the content moves the visible fragment into the extra border in the inspected development example; cropping removes it from the retained image. Whole-image padding has a measurable VGG-style-distance cost. A locality-constrained candidate was fixed before any held-out outputs were accessed.
- On the four unseen contents with the development style, local repair visually reduces the obvious edge faces, but its mean paired VGG style-distance increase is {same['styleDeltaPctMean']:.2f}%. On the 24 new-style cases it is {new['styleDeltaPctMean']:.2f}% (median {new['styleDeltaPctMedian']:.2f}%), against {pad['styleDeltaPctMean']:.2f}% for whole-image padding. This is not zero-cost repair: {new['styleDistanceHigherCases']}/{new['cases']} new-style cases have a higher style distance, and clear face-fragment failures remain in s05 and s06.
- All 28 held-out interiors at least 64 pixels from the edge are bitwise unchanged. The new-style median edited area is {nc['changedAreaPctMedian']:.2f}%, but the generation cost is {nc['fivePassOverOriginalMedian']:.2f} times original inference because the candidate needs five model forwards.
- On five eight-frame clips with the development style only, local repair reduces mean paired warping error by {-t['local64']['pairedWarpDeltaPctMean']:.2f}%. Ordinary flow blending reduces it much more ({-t['flowBlend']['pairedWarpDeltaPctMean']:.2f}%) while an obvious edge face remains in the inspected cows frame. Low temporal error is not evidence that semantic artifacts have gone.

## 1. Question and numerical validity

The study asks whether the already observed portrait-like intrusion follows the content or the image boundary, and whether a fixed local intervention transfers without hidden appearance or temporal costs. Only the released x8 checkpoint is studied. No training and no GPU computation were used.

Upstream SaMam is pinned to `b0911ac655c208e8bcedff8d5a5c4e335c0f6577`. The official x8 checkpoint loads with zero missing/unexpected keys and step counter 200000. PyTorch is `2.10.0+cpu`; the runner asserts that CUDA is unavailable. The model input is the original video preprocessing, with height 480 and width rounded to a multiple of eight; style is resized and centre-cropped to 512 square.

The memory-bounded sequential CPU scan was compared with the unmodified upstream CPU implementation on deterministic short sequences and the full development image. Maximum RGB error was {parity['maxAbs']:.12g}, mean {parity['meanAbs']:.12g}, below the predetermined maximum-error tolerance {parity['preregisteredMaxAbsLimit']}. This is CPU-to-CPU agreement, not a new CPU/CUDA parity test.

There are {e['fullImageModelForwardCounts']['total']} recorded full-image SaMam forwards: {e['fullImageModelForwardCounts']['probe']} probe, {e['fullImageModelForwardCounts']['development']} development, {e['fullImageModelForwardCounts']['heldout']} held-out and {e['fullImageModelForwardCounts']['temporal']} short-video forwards. These are compute records, not independent experimental samples.

## 2. Development, locking and held-out design

Eight development cases were evaluated under the four content orientations; six also received the padding comparisons. The padding sweep used reflect 32/64/128, replicate 64 and constant 64. Reflect 64 was the primary exploratory setting, not chosen from the held-out results. Original, aligned four-view mean and aligned four-view median are retained as controls.

Before inspecting new outputs, twelve styles and four DAVIS sequences were selected deterministically by SHA256 ranking of filenames. The twelve styles each use two assigned new contents, giving 24 cases; the original problematic style s00 uses all four new contents, giving another four. All are frame zero. The new sequences are `rhino`, `horsejump-high`, `soccerball` and `lady-running`. These are descriptive tests, not a random prevalence sample. The two cases within each style and the repeated contents are correlated.

The filename-selected “general” style group is not a ground-truth face-free control: visual inspection finds people in s09 and a portrait in s10. No face-detection accuracy or artifact prevalence is computed from those provisional categories.

The local rule was locked at `{refs['locked']}`, before held-out generation at `{refs['heldout']}`. No threshold was changed after looking at held-out output. The five short temporal jobs first failed at an import, before producing temporal inference results; an entry-module import fix and explicit inference mode were committed at `{refs['temporal']}`. No repair threshold or clip assignment changed in that retry.

## 3. Locked local candidate

Generate the original output, three flipped-content outputs mapped back to the original orientation, and the cropped reflect-64 output. Smooth these outputs with Gaussian sigma 4. Within the outer 64 pixels, allow replacement only where the original differs from the padded candidate by mean absolute RGB greater than 0.04 and at least two of the other three aligned views lie within 0.6 times that distance of the padded candidate. Keep connected regions of at least 64 pixels, dilate by 5 by 5, feather with sigma 3, and fade the final eight pixels of the boundary band. Blend only there.

This is an exploratory disagreement heuristic, not a semantic detector. It can miss an unwanted object, retain a fragment, or modify an intentional edge texture. Four-view mean/median and padding are existing operations; this study does not claim their invention. Geometric test-time self-ensemble was already used in [EDSR, section 4.3](https://doi.org/10.1109/CVPRW.2017.151). No exhaustive novelty search has established that this particular heuristic is globally new.

## 4. Appearance and content trade-offs

Style distance is the sum of mean and unbiased-standard-deviation MSE at relu1_1 through relu5_1 of the released VGG-19 encoder, epsilon 1e-5. Content distance uses instance-normalized relu4_1 and relu5_1 MSE. RGB SSIM uses an 11-pixel Gaussian window, sigma 1.5. These are objective-family proxies, not a human quality verdict or an artifact detector; no LPIPS or FID is inferred. An increased style distance can coexist with removal of an unwanted recognizable object.

Percent changes below are computed against each case's original output before averaging. They are not percentage-point changes, nor changes in a pooled absolute loss. SSIM changes are in native SSIM units. Lower VGG distance and higher SSIM follow their usual proxy directions.

{chr(10).join(qualityTable)}

Local repair leaves all held-out interiors exactly unchanged, verified from saved float arrays. New-style edited-area median/range: {nc['changedAreaPctMedian']:.2f}% / {nc['changedAreaPctMin']:.2f}–{nc['changedAreaPctMax']:.2f}%. “Edited” here means blend alpha greater than 0.001, not a semantic artifact area. Original model-forward time has median {nc['originalSecondsMedian']:.2f} s; the five required forwards have median {nc['fivePassSecondsMedian']:.2f} s. The paired cost ratio has median {nc['fivePassOverOriginalMedian']:.2f} times and range {nc['fivePassOverOriginalMin']:.2f}–{nc['fivePassOverOriginalMax']:.2f} times. This excludes style encoding and local postprocessing, so it is not an end-to-end speed claim.

These are medians across cases, with one timed forward per transform, not a repeated warm-up-controlled speed benchmark. Absolute time varies with the hosted CPU.

The largest new-style local VGG-style increase is {worst['styleDeltaPct']:.2f}% on {worst['sequence']}/{worst['style']}; a recognizable face remains there. A small edited area is therefore not proof of a small perceptual or VGG effect. Full paired values, including negative changes and unchanged cases, are in `local-paired-changes.csv`; per-style means are in `new-style-means.csv`.

## 5. Short temporal check

Use frames 0–7 of cows and the four new sequences, all with s00: five sequence units, 40 frames and 35 adjacent transitions. CPU RAFT-Large C_T_SKHT_V2 uses 12 updates and the original flow/occlusion code. Every method shares the same input-derived flow and mask. Flow blending uses alpha 0.5. VGG/SSIM are evaluated only on frames 0, 3 and 7, so their sampling differs from the seven-transition warping metric.

The table first averages within each sequence and then gives equal weight to the five sequences. Relative changes are paired within sequence. No confidence interval or independent-frame hypothesis test is claimed.

{chr(10).join(temporalTable)}

All five sequence means have lower warping error for local repair than for original inference. The individual results are retained rather than treating 35 transitions as 35 independent confirmations.

{chr(10).join(seqTable)}

The field named `inputFloor` in the original code is the unstylized-input reference, not a mathematical lower bound. Smoothing and flow blending can fall below it. In the inspected cows frame 7, ordinary flow blending retains the obvious left-edge face despite a large warping-error reduction; local-plus-flow removes that obvious face in this frame but retains some edge coloration. This is a qualitative spot check, not a blinded video score. All 40 local-only temporal interiors are bitwise unchanged; that guarantee does not extend to the whole-image flow-blending operation.

These eight-frame, one-development-style clips do not replace the original five-sequence/three-style/30-frame benchmark. Their absolute values must not be compared with that benchmark as a new state of the art.

## 6. What is a defensible course contribution?

The contribution is a controlled boundary-context diagnosis, a prospectively fixed local candidate, and a complete transfer/trade-off study that retains failures. It extends a visual observation into an experimentally checked limitation of this checkpoint.

It is not a new model architecture, proof of an SSM cause, proof that SaMam alone has this behaviour, a universal leak detector, a universally better repair, or a guaranteed novelty grade. Other architectures were not newly tested here. The most defensible claim is that restricting edits preserves the interior and reduces the average new-style proxy cost relative to whole-image padding, but does not solve all unseen-style artifacts and costs five passes.

## 7. Privacy and reproducibility

- Private experiment branch: `research/cpu-leakage-20260930`; raw input/result releases remain private.
- Public changes are limited to the generic CPU runner/workflow. Inference executes in a network-disabled namespace with an empty credential environment. Fetch/publish steps use the existing Actions secret; no PAT was extracted or supplied in chat.
- Public artifacts contain AES-256-GCM ciphertext with RSA-3072-OAEP-SHA256-wrapped keys. The private key is not in either repository. No plaintext private cache or artifact is used.
- Synthetic round-trip, randomized-encryption, tamper-rejection, credential-redaction and source-exclusion tests passed. All {sum(x['encryptedParts'] for x in sec['publicArtifactHeaders'])} parts in {len(sec['publicArtifactHeaders'])} locally retrieved public archives have the expected encrypted envelope.
- One complete successful public job log ({sec['sampledLog']['lines']} lines) was inspected: no tested private-content marker or credential-shaped string was found; the PAT field is masked. This is not an audit of every historical log or repository file. An all-job log archive download returned HTTP 403. Public account identity, workflow timing, source commit hashes and artifact sizes remain visible.
- A numerical independent path reproduced the paired headline values from the raw JSON, and every metric self-test returned content/style zero and SSIM one.

Input release: `cpu-leakage-inputs-20260930-v1`; common input ZIP SHA256 `1ab270583eefaf79b512289510d9923e8a58bb99fdd6a5235bca95bc161c4309`; input manifest SHA256 `f6e551850ed3b3f9012660e05733cfbd4586e14df8114780dd86be61573c285e`.

Private result release: [cpu-leakage-results-20260930-v1](https://github.com/Nicholas022400701/nndl-samam/releases/tag/cpu-leakage-results-20260930-v1). Exact asset names and hashes are in `result-assets.csv`. Raw arrays and images are retained there; the compact review bundle includes tables, raw measurement JSON, code and complete held-out contact sheets, but no keys or raw credential logs.

| Stage | Private source commit | Public run |
|---|---|---|
| Input preparation / CPU reference | `8701f34e77bc631e84f0fe012b9aa3e896833fce` | 36716512637 / 36716844207 |
| Development | `789c4868fde14821ebf80f6536b12adf0a9d4124` | 36717493668 |
| Initial metrics | `05a671eb0549d7d179c1670a678cca03dbe69c5d` | 36718021756 |
| Local rule locked | `{refs['locked']}` | before held-out access |
| Held-out inference | `{refs['heldout']}` | 36718456914 |
| Final image metrics | `{refs['evaluation']}` | 36719530489 |
| Temporal retry, successful | `{refs['temporal']}` | 36721195777 |

The public runner revision is `{refs['public']}`. Its maximum matrix parallelism is 12, not unlimited. Model and data sources are pinned in the private protocol and input manifest.
"""
(p/'REPORT.md').write_text(report)
paper=f"""# Draft report addition: Boundary-context sensitivity and local repair

We extended the observed style-object intrusion into a CPU-only boundary-context experiment using the released SaMam x8 checkpoint. A horizontal content flip kept the portrait fragment on the raw output's left edge, whereas a vertical flip changed its vertical position. Reflect-padding by 64 pixels left the fragment in the added border in the inspected development case; cropping back to the content extent removed it from view. These interventions support a boundary-sensitive failure mode, not a fixed two-dimensional coordinate or a proven SSM cause. A memory-bounded CPU implementation matched the upstream CPU output to maximum absolute RGB error {parity['maxAbs']:.3g}, below a predetermined 0.001 tolerance; no GPU parity claim is made.

Before accessing held-out outputs, we fixed a local rule that combines four inverse-aligned content orientations with a reflect-64 candidate. Replacement is restricted to the outer 64 pixels and requires blurred original-to-candidate disagreement and support from at least two other views; connected-component and feathering parameters are fixed in the supplementary protocol. All 28 held-out interiors were bitwise unchanged. The method is a five-pass heuristic, not a semantic detector.

The held-out set comprises four new contents with the development style and 24 cases from twelve new styles, each paired with two new contents. On the latter subset, the local candidate's mean paired VGG style-distance change was {new['styleDeltaPctMean']:+.2f}% (median {new['styleDeltaPctMedian']:+.2f}%), compared with {pad['styleDeltaPctMean']:+.2f}% for whole-image padding, with median edited area {nc['changedAreaPctMedian']:.2f}%. Its forward-generation cost was a median {nc['fivePassOverOriginalMedian']:.2f} times original inference. The development-style/new-content subset still incurred {same['styleDeltaPctMean']:+.2f}% mean VGG style-distance change, and recognizable face fragments remained for unseen styles including s05 and s06. Thus local preservation is not universal artifact removal or proof of unchanged perceptual style.

On five eight-frame clips with the development style only, the local candidate reduced mean paired warping error by {-t['local64']['pairedWarpDeltaPctMean']:.2f}%. Original flow blending reduced it by {-t['flowBlend']['pairedWarpDeltaPctMean']:.2f}% while retaining the obvious face in an inspected cows frame, demonstrating that low temporal error alone does not establish semantic correctness. The unstylized-input error is a reference, not a theoretical lower bound. These short clips are not a replacement for the main video benchmark. The contribution is the controlled diagnosis and explicitly bounded transfer study, not a claim of a new architecture or state-of-the-art repair.
"""
(p/'PAPER_ADDITION.md').write_text(paper)
readme="""# CPU study review bundle

Read `REPORT.md` for the result and `PAPER_ADDITION.md` for a separately supplied English draft. Neither was inserted into the original report or slides.

## Included evidence
- `metrics.csv`: 308 method/case rows; composite key is subset/sequence/frame/style/method.
- `local-paired-changes.csv`: every held-out local result; no favourable-case filtering.
- `new-style-means.csv`: average over the two contents per new style.
- `case-costs.csv`, `repair-scope.csv`: measured model-forward cost and edited-area definition.
- `temporal-by-sequence.csv`: five sequences by seven methods. `temporal-transitions.csv` contains repeated methods on the same 35 transitions, not independent samples.
- `temporal-quality-frames.csv`: quality proxies on frames 0/3/7 only.
- `evidence.json`: the reconciled computation, independent checks, comparison plan and scopes.
- `privacy-audit.json`: bounded audit scope, tests and known public metadata.
- `figures/`: all 24 new-style cases, a transfer/failure illustration, flip diagnostics and short-video spot checks. The supplied HTML chart is built using the canonical inline-chart builder.
- `raw-json/`: immutable measured JSON copied for inspection; no raw credential logs.
- `code/`: exact CPU inference, metric, repair and analysis scripts; no key.

## Reproduction

The private branch already contains `.ci/cpu_entry.py`, `cpu_metrics.py`, `cpu_local.py` and `cpu_temporal.py`. `PROTOCOL.md` records the hypothesis changes and lock timing. `result-assets.csv` lists private Release filenames and hashes; the common input bundle and all full arrays/images remain in the private Releases named in the report.

For full independent array checks, retrieve the listed result assets from the private repository with your existing authenticated GitHub access. Preserve the recorded run/slot directory layout under `/data/raw`. Run `code/cpu_study.py`; it regenerates the numeric tables and evidence under `/data/analysis/cpu-study`. The script deliberately fails if arrays needed for bitwise preservation checks are missing. Inspect the small raw JSON and CSV files in this bundle for a lighter audit; that does not rerun the model.

The public `cpu.yml` runner accepts exact private source SHAs, phase and numeric slot lists, and a recipient public key. Use the recorded revisions and slots rather than the latest branch HEAD. It requires the pre-existing repository secret for private reads/writes. Never add a PAT or private decryption key to code, logs, Notion reports or either repository. Public artifacts expire after seven days; the private Release copies are the durable source and do not require the RSA key to read.

The local analysis uses Python, numpy, pandas and Pillow; model jobs pin torch 2.10.0+cpu / torchvision 0.25.0. The public source pins the other CPU dependencies. Model-forward cost excludes local mask computation and style encoding. No training, GPU notebook, original report rebuild or allinone replacement occurred in this experiment.
"""
(p/'README.md').write_text(readme)
assetRows=[]
for folder,phase,ref,runId in [('probe-36716844207','probe','8701f34e77bc631e84f0fe012b9aa3e896833fce',36716844207),
    ('development-36717493668','infer','789c4868fde14821ebf80f6536b12adf0a9d4124',36717493668),
    ('heldout-36718456914','infer',refs['heldout'],36718456914),
    ('evaluation-36719530489','infer',refs['evaluation'],36719530489),
    ('temporal-36721195777','infer',refs['temporal'],36721195777)]:
    for q in sorted((Path('/data/raw')/folder).rglob('published.json')):
        d=json.loads(q.read_text());assert d['private'] is True
        slot=int(q.parts[-3].split('-')[2])
        assetRows.append({'run':runId,'slot':slot,'asset':f'{phase}-{slot}-{ref[:7]}-{runId}-1.zip','sha256':d['sha256'],'tag':d['tag']})
with (p/'result-assets.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(assetRows[0]));w.writeheader();w.writerows(assetRows)
shutil.copy2('/data/cpu-research/PROTOCOL.md',p/'PROTOCOL.md')
print('Report, paper addition, reproduction notes and',len(assetRows),'private result references written.')