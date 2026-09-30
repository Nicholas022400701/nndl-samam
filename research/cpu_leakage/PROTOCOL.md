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