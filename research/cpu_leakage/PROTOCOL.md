# CPU-only coordinate-leakage study

## Scope
- No GPU runtime, CUDA build, GPU notebook, training run, or existing scheduler change.
- The existing report and slides are not changed by experimental results.
- Code and dataset manifests remain in this private branch. Public Actions contain only a generic runner; outputs and logs are AES-256-GCM encrypted with an RSA-OAEP-SHA256-wrapped random key before any public upload.
- Inference runs inside a network-disabled namespace with an empty credential environment. No plaintext private cache or artifact is published.

## Questions fixed before new inference
1. Does the already observed portrait fragment remain near the same output coordinates when the content is horizontally/vertically flipped while style is held constant?
2. Is the behaviour reproducible with the exact preprocessing and released x8 weights, rather than a save/crop/padding or CPU implementation error?
3. Only if the diagnostic supports the hypothesis: can local outlier replacement reduce leakage without merely diluting the style?

## Numerical checks
- Use the upstream pinned commit b0911ac655c208e8bcedff8d5a5c4e335c0f6577 and the archived official checkpoint.
- Pure PyTorch CPU inference only. Keep the upstream sequential scan as a reference and test the memory-bounded recurrence on deterministic synthetic inputs and the full original-resolution development example.
- Compare the two CPU implementations; this is not a new CUDA parity measurement. Do not claim CPU/CUDA bit equality without original reference outputs.
- Accept the memory-bounded implementation for the image experiments only if the original-resolution output differs from the unmodified CPU implementation by at most 0.001 in absolute RGB value on the development reference; otherwise retain the upstream implementation.
- Preserve 480x856 content preprocessing and 512-square style preprocessing used by the recorded video experiment.

## Development and held-out data
- Development styles: the recorded Rococo portrait, Cubism still life and Naive Art wedding scene.
- Development contents: recorded DAVIS sequences and explicitly selected frame indices, recorded in the immutable input manifest.
- Before any new output is inspected, select six other portrait-named styles and six general styles by SHA256 ranking of filenames, plus four previously unused DAVIS sequences by the same deterministic ranking.
- Portrait status is a provisional filename category, not ground truth. Inspect input images before assigning human semantic labels.
- Do not tune on held-out style or content outputs. Report all selected cases, failures and normal-case degradation.
- Frames from one style/sequence are correlated; do not treat them as independent experimental subjects.

## Conditional method comparison
- Original inference; existing flow blend; equal-view mean; equal-view median; local outlier replacement.
- All multi-view variants use identical generated views. Compare latency and CPU cost explicitly.
- Normal brushstroke changes under flips are not automatically leakage. Region selection must not just erase these changes.
- Evaluate recognisable spurious objects separately from style similarity, content fidelity, temporal stability and cost.
- No FID claims from a tiny pilot. The previously used style-image NCC was non-discriminative and is not accepted as a universal leakage score.
- If the coordinate hypothesis fails, or a proposed repair only weakens stylisation, report that outcome rather than labelling it a successful new method.

## Amendment after the first development probe
The original fixed-two-dimensional-coordinate hypothesis was too strong: on cows frame 0 with s00, horizontal content flipping leaves the portrait fragment on the raw output's left edge, whereas vertical flipping changes its vertical position. This supports testing edge attachment, not claiming a fixed point or a proven cause. The four-view aligned outputs also show two contaminated views near each side, so a one-outlier-of-four repair assumption is not established.

The two CPU implementations passed the predetermined full-image tolerance: maximum RGB difference 0.00000113249, below 0.001. This is CPU-to-CPU parity only.

Before inspecting other development or held-out outputs, add a boundary-context experiment: reflect-pad the content by 64 pixels on all four sides, stylise with the unchanged style embedding and weights, then crop back to the original content size. 64 is the primary exploratory setting; 32 and 128 are sensitivity checks, not a licence to select whichever held-out result looks best. Compare replicate/constant padding at 64, original inference, and the previously planned equal-view mean/median. Save the entire padded output as well as the central crop to distinguish moving a boundary artifact outside the crop from merely weakening style. This is an exploratory amendment, not a pre-registered successful method or a novelty claim. Keep all failures.

## Held-out evaluation locked before its outputs
Use the four new sequences in their previously selected SHA256 order. The original problematic style s00 is evaluated on frame 0 of all four. Each of the twelve held-out styles s03–s14 is assigned to two of those sequences, indices `(styleIndex-3) mod 4` and `(styleIndex-3+2) mod 4`, frame 0. This gives 28 cases: four new-content cases with the development style and 24 new-style/new-content cases. Neither subset is a prevalence estimate; report their results separately.

Generate identity, horizontal, vertical, double-flipped and reflect-64 outputs for every case; compute the equal-view mean and median from the same four unpadded views. Do not change padding or assignment after inspecting held-out outputs. Report all VGG style/content distances, RGB SSIM, original-output change, failures and per-case CPU inference costs. These VGG distances are not a perceptual ground truth or an automatic leakage detector. Identity self-tests must give content/style distance zero and SSIM one. Visual observations remain observations, not blinded human scores.

## Local-repair candidate fixed before accessing held-out outputs
Development VGG results showed that whole-image reflect-64 raises style distance in all six development cases (including the two non-portrait-named development styles); it must not be presented as a cost-free fix. The first padded raw output still contains the face in its extra border, while its central crop does not show the same face. This is evidence about a boundary-conditioned artifact, not proof that a particular SSM component caused it.

Add a local candidate derived from cows frame 0 only, before accessing any held-out outputs. Gaussian-smooth the four aligned views and reflect-64 candidate with sigma 4. Within the outer 64 pixels, replace only regions where the original differs from reflect-64 by mean absolute RGB greater than 0.04 and at least two of the other three views lie within 0.6 times that distance of reflect-64. Retain connected regions of at least 64 pixels, dilate by 5x5, feather with sigma 3 and fade the final eight pixels of the boundary band. Blend the original and reflect-64 there; leave the interior exactly unchanged. No threshold is changed on held-out cases. This is a heuristic, not a semantic leakage detector. Its total generation cost is five model passes, which must be reported.

## Short temporal check fixed before its outputs
Use frames 0–7 of cows and the four previously selected new sequences, with s00 fixed: five sequence units, 40 frames and 35 adjacent transitions. Retrieve the same DAVIS archive and verify its original SHA256 plus byte equality of overlapping frames. Use the original optical-flow implementation at the pinned source revision, CPU RAFT-Large C_T_SKHT_V2 and 12 updates; flow blend remains alpha 0.5. Compare original, mean/median of four views, reflect-64, local-64, original flow blend and local-64 plus flow blend. Measure warping error on all seven transitions per sequence and VGG/SSIM on frames 0,3,7. Aggregate by sequence, not 35 supposedly independent frames. This is an exploratory check on short clips with one development style, not a replacement for the original five-sequence/three-style/30-frame benchmark.