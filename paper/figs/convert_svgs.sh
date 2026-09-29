#!/usr/bin/env bash
# Convert the SVG figures stored in the repository into the PDF files that
# paper/progress/main.tex and paper/final/main.tex \includegraphics (via \figfile).
# The repository holds SVG only (GitHub MCP pushes text); PDFs are git-ignored.
# Usage: bash paper/figs/convert_svgs.sh      (run from the repository root)
# Converter preference: rsvg-convert (vector) > inkscape (vector) > ImageMagick (raster, 300 dpi).
# Tested 2026-09-28 on the shared machine with ImageMagick only (no rsvg/inkscape there).
set -euo pipefail
cd "$(dirname "$0")/../.."          # repository root
OUT=paper/figs
declare -A MAP=(
  [r1_erf.pdf]=mech/figs/erf_r512.svg
  [r1_erf_r256.pdf]=mech/figs/erf_r256.svg
  [r1_erf_cdf.pdf]=mech/figs/erf_cdf.svg
  [r2_pilot_curves.pdf]=results/r2/train01_losses.svg
  [r2_seed_pair_curves.pdf]=results/r2/seed_pair_curves.svg
  [r2_abl_e2_curves.pdf]=results/r2/abl_e2_curves.svg
  [r2_abl_e3_curves.pdf]=results/r2/abl_e3_curves.svg
  [r2_seed_pair3_curves.pdf]=results/r2/seed_pair3_curves.svg
  [r2_abl_b_curves.pdf]=results/r2/abl_b_train_curves.svg
  [r2_loss_curves.pdf]=results/r2/abl_overview.svg
  [method_overview.pdf]=mech/figs/method_overview.svg
  [r2_abl_c_curves.pdf]=results/r2/abl_c_curves.svg
  [r2_abl_d_curves.pdf]=results/r2/abl_d_curves.svg
  [r2_abl_e_curves.pdf]=results/r2/abl_e_curves.svg
  [r3_efficiency.pdf]=results/r3/fig_bench_scaling.svg
  [r3_video_stability.pdf]=results/r3/fig_video_stability.svg
  [r3_video_quality.pdf]=results/r3/fig_lab_video_quality.svg
  [r3_speed.pdf]=results/r3/fig_lab_speed.svg
)
convert_one() {  # $1 = svg, $2 = pdf
  if command -v rsvg-convert >/dev/null 2>&1; then rsvg-convert -f pdf -o "$2" "$1"
  elif command -v inkscape >/dev/null 2>&1; then inkscape "$1" --export-type=pdf --export-filename="$2" >/dev/null 2>&1
  elif command -v magick >/dev/null 2>&1; then magick -density 300 "$1" "$2"
  elif command -v convert >/dev/null 2>&1; then convert -density 300 "$1" "$2"
  else echo "no SVG converter found (install librsvg2-bin, inkscape or ImageMagick)" >&2; exit 1; fi
}
for pdf in "${!MAP[@]}"; do
  svg=${MAP[$pdf]}
  if [ -f "$svg" ]; then convert_one "$svg" "$OUT/$pdf"; echo "$svg -> $OUT/$pdf"
  else echo "missing $svg (skipped)"; fi
done
# Raster demo grid used by final/main.tex (fig:qual): copied as is.
GRID=results/r3/raw/lab-tern-02/artifacts/grids/overview_512.jpg
if [ -f "$GRID" ]; then cp "$GRID" "$OUT/r3_demo_grid.jpg"; echo "$GRID -> $OUT/r3_demo_grid.jpg"; else echo "missing $GRID (skipped)"; fi
# Pending sources (figure list sent 2026-09-29): mech/figs/method_overview.svg (A, method figure),
# results/r2/abl_overview.svg (B, ablation overview after lab-maple-03/04). Dropped: r1_qualitative.pdf,
# r3_video_frames.pdf, r3_highres.pdf (bitmaps that exist only in Kaggle outputs; final/main.tex now uses
# r3_video_quality.pdf and r3_speed.pdf instead).
