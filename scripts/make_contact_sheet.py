#!/usr/bin/env python3
"""Builds PNG montages (original | result) from the PGM outputs, for proof-of-execution images.

usage: python3 scripts/make_contact_sheet.py data/faces output/edges blur-sobel output/edges_montage.png [count]
"""
import sys
from pathlib import Path
from PIL import Image

src_dir, out_dir, tag, dest = map(Path, sys.argv[1:5]) if len(sys.argv) >= 5 else (None,) * 4
if src_dir is None:
    sys.exit(__doc__)
tag = str(tag)
count = int(sys.argv[5]) if len(sys.argv) > 5 else 8

pairs = []
for res in sorted(out_dir.glob(f"*_{tag}.pgm"))[:count]:
    orig = src_dir / (res.name[: -len(f"_{tag}.pgm")] + ".pgm")
    if orig.exists():
        pairs.append((Image.open(orig), Image.open(res)))
if not pairs:
    sys.exit("no matching image pairs found")

w, h = pairs[0][0].size
sheet = Image.new("L", (w * 2, h * len(pairs)))
for row, (a, b) in enumerate(pairs):
    sheet.paste(a, (0, row * h))
    sheet.paste(b, (w, row * h))
sheet.save(dest)
print(f"wrote {dest} ({len(pairs)} rows: original | {tag})")
