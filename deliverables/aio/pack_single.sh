#!/usr/bin/env bash
# One merged all-in-one zip. It is encrypted to a caller-supplied one-off RSA public key and parked, in <2 GB pieces,
# on a transfer release of the scheduler repo, to be picked up, decrypted and deleted. Public log: no account names, no key material.
# env in: SRC_DIR OUT_DIR DL_DIR KAGGLE_API_TOKEN KAGGLE_USER PUBKEY_B64 XFER_TOKEN XFER_REPO XFER_TAG
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
srcDir=${SRC_DIR:-$PWD/src}; outDir=${OUT_DIR:-$PWD/out}; dlDir=${DL_DIR:-$PWD/dl}; stage=$outDir/allinone
aioDir=$srcDir/deliverables/aio
headSha=$(git -C "$srcDir" rev-parse HEAD); shortSha=${headSha:0:7}
name=nndl-samam-allinone-$shortSha
say(){ printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
mask(){ sed -e "s#${KAGGLE_USER}#***#g"; }
fetchDs(){ # label slug dest
  local log; log=$(mktemp)
  if ! kaggle datasets download -d "$KAGGLE_USER/$2" -p "$3" --unzip -q >"$log" 2>&1; then say "download failed: $1"; mask <"$log" | tail -n 20; rm -f "$log"; return 1; fi
  rm -f "$log"; say "fetched $1: $(find "$3" -type f | wc -l) files, $(du -sh "$3" | cut -f1)"
}
[ -n "${PUBKEY_B64:-}" ] || { say "PUBKEY_B64 missing"; exit 1; }
mkdir -p "$outDir" "$dlDir" "$stage/reports" "$stage/demo_video" "$stage/weights" "$stage/data512"
printf '%s' "$PUBKEY_B64" | base64 -d >"$outDir/pub.pem"; openssl pkey -pubin -in "$outDir/pub.pem" -noout
say "source $headSha"
git -C "$srcDir" bundle create "$stage/nndl-samam-$shortSha.bundle" --all >/dev/null 2>&1
git -C "$srcDir" archive --format=tar --prefix=nndl-samam/ HEAD | tar -x -C "$stage"
for f in "$aioDir"/b64/*.b64.part00; do base=$(basename "$f" .b64.part00); cat "$aioDir/b64/$base".b64.part* | base64 -d >"$stage/reports/$base"; done
(cd "$stage/reports" && sha256sum -c --quiet "$aioDir/MANIFEST.sha256") && say "decoded deliverables verified: $(ls "$stage/reports" | wc -l) files"
for f in 01_title.mp4 03_scan.mp4 06_chain.mp4; do mv "$stage/reports/$f" "$stage/nndl-samam/paper/slides/media/$f"; done
fetchDs ds1 lab-demo-video "$dlDir/lab-demo-video"
cp -a "$dlDir/lab-demo-video/." "$stage/demo_video/"
for f in typical_dog_naive_art_primitivism_grid.mp4 exception_cows_rococo_grid.mp4; do cp "$dlDir/lab-demo-video/$f" "$stage/nndl-samam/paper/slides/media/$f"; done
say "slides media: $(ls "$stage/nndl-samam/paper/slides/media" | wc -l) files"
i=2; for ds in lab-weights lab-refnets lab-ckpt-a; do fetchDs "ds$i" "$ds" "$stage/weights/$ds"; i=$((i+1)); done
fetchDs ds5 lab-subset "$dlDir/lab-subset"
mv "$dlDir/lab-subset/data512/content" "$dlDir/lab-subset/data512/style" "$stage/data512/"
rm -rf "$dlDir"
cp "$aioDir/README_single.md" "$stage/README.md"
(cd "$stage" && find . -type f ! -name MANIFEST.sha256 -print0 | sort -z | xargs -0 sha256sum >MANIFEST.sha256)
say "staged: $(find "$stage" -type f | wc -l) files, $(du -sh "$stage" | cut -f1)"
(cd "$stage" && zip -qr -n .jpg:.jpeg:.png:.pth:.pt:.ckpt:.mp4:.bundle "$outDir/$name.zip" .)
rm -rf "$stage"
(cd "$outDir" && sha256sum "$name.zip" | tee "$name.zip.sha256") && say "zip: $(stat -c %s "$outDir/$name.zip") bytes, $(unzip -Z1 "$outDir/$name.zip" | wc -l) entries"
unzip -tq "$outDir/$name.zip" | tail -n 1
keyHex=$(openssl rand -hex 32)
printf '%s' "$keyHex" | openssl pkeyutl -encrypt -pubin -inkey "$outDir/pub.pem" -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 -out "$outDir/$name.key.bin"
KEYHEX=$keyHex openssl enc -aes-256-cbc -pbkdf2 -iter 100000 -pass env:KEYHEX -in "$outDir/$name.zip" | split -b 1900000000 -d -a 1 - "$outDir/$name.zip.enc."
rm -f "$outDir/$name.zip" "$outDir/pub.pem"
(cd "$outDir" && sha256sum "$name".zip.enc.* "$name.key.bin" >"$name.transfer.sha256" && ls -l)
export GH_TOKEN=$XFER_TOKEN
gh release view "$XFER_TAG" --repo "$XFER_REPO" >/dev/null 2>&1 || gh release create "$XFER_TAG" --repo "$XFER_REPO" --title "$XFER_TAG" --notes "Encrypted transfer (AES-256-CBC; key wrapped to a one-off RSA-4096 public key). Deleted after pickup." >/dev/null
for f in "$outDir/$name".zip.enc.* "$outDir/$name.key.bin" "$outDir/$name.transfer.sha256" "$outDir/$name.zip.sha256"; do for try in 1 2 3; do if gh release upload "$XFER_TAG" "$f" --repo "$XFER_REPO" --clobber >/dev/null; then say "uploaded $(basename "$f")"; break; fi; say "upload retry $try: $(basename "$f")"; sleep 30; done; done
gh release view "$XFER_TAG" --repo "$XFER_REPO" --json url,assets --jq '.url, (.assets[] | "\(.name) \(.size)")'
