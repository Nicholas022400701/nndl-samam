#!/usr/bin/env python3
"""Wrap a JPEG (or any raster) into a text SVG with the image embedded as a data URI.

The deck (paper/slides/index.html) references result images that live outside the repository, and the GitHub MCP
can only push text files. This script re-encodes the image (JPEG, 4:2:0, optimised) with the long edge capped and
embeds it in an SVG, lowering the JPEG quality in steps of 5 until the SVG fits the byte budget.

Usage:
  python3 app/lab/jpg_to_svg.py --in artifacts/comparison_grid.jpg --out paper/slides/assets/q04_comparison_grid.svg \
      --source "lab-quartz-04 · artifacts/comparison_grid.jpg" [--quality 80] [--max-edge 1600] [--max-bytes 716800]
Prints one JSON line (file, width, height, jpeg_quality, jpeg_bytes, svg_bytes, sha256).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

MIN_QUALITY = 50


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert(src: Path, dst: Path, source: str, quality: int, max_edge: int, max_bytes: int) -> dict:
    image = Image.open(src).convert("RGB")
    original = image.size
    if max(image.size) > max_edge:
        scale = max_edge / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    width, height = image.size
    title = dst.stem
    while True:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True, subsampling="4:2:0")
        jpeg = buffer.getvalue()
        desc = (f"Source: {source}. Original {original[0]}x{original[1]}, embedded {width}x{height}, JPEG quality {quality}, "
                f"data URI (text file so it can live in the repository).")
        svg = ('<?xml version="1.0" encoding="UTF-8"?>\n'
               f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
               f'  <title>{escape(title)}</title>\n  <desc>{escape(desc)}</desc>\n'
               f'  <image x="0" y="0" width="{width}" height="{height}" href="data:image/jpeg;base64,'
               f'{base64.b64encode(jpeg).decode("ascii")}"/>\n</svg>\n')
        if len(svg.encode()) <= max_bytes or quality <= MIN_QUALITY:
            break
        quality -= 5
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(svg)
    return {"file": str(dst), "source": source, "original": list(original), "width": width, "height": height,
            "jpeg_quality": quality, "jpeg_bytes": len(jpeg), "svg_bytes": dst.stat().st_size, "sha256": sha256_of(dst)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="src", required=True, type=Path)
    parser.add_argument("--out", dest="dst", required=True, type=Path)
    parser.add_argument("--source", default="", help="provenance text written into <desc> (no accounts / names)")
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--max-edge", type=int, default=1600)
    parser.add_argument("--max-bytes", type=int, default=700 * 1024)
    args = parser.parse_args()
    print(json.dumps(convert(args.src, args.dst, args.source or args.src.name, args.quality, args.max_edge, args.max_bytes)))


if __name__ == "__main__":
    main()
