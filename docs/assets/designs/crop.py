#!/usr/bin/env python3
"""Assemble the Pale Circuit four-box hero banner and crop portrait art.

The four per-skill Pale Circuit boxes (``pale-circuit-<skill>.png``) are the
canonical source assets for the Vintage Software Packaging design system and
are stitched side-by-side into ``pale-circuit-boxes.png``. The 2x2 portrait
sheet crops into ``portrait-<skill>.png``.
"""
from __future__ import annotations

import pathlib
import shutil

from PIL import Image, ImageFilter

SRC = pathlib.Path("/home/svnbjrn/Downloads/designs")  # optional external source art
DST = pathlib.Path(__file__).resolve().parent
DST.mkdir(parents=True, exist_ok=True)

ORIGINALS = {
    "tsk_511b6040ec85cb6dc2edeff6d258d996.png": "four-portraits.png",
    "Gemini_Generated_Image_6pe8se6pe8se6pe8.jpeg": "zaum-modern-boxes.jpg",
    "Gemini_Generated_Image_i1rd2vi1rd2vi1rd.jpeg": "dos-boxes.jpg",
    "Generated Image December 07, 2026 - 10_09PM.jpg": "vendor-boxes.jpg",
}

SKILLS = ["volition", "rhetoric", "inland-empire", "encyclopedia"]

# Four portraits: a 2x2 grid.
PORTRAITS = {
    "volition": (0.075, 0.045, 0.480, 0.480),
    "rhetoric": (0.515, 0.045, 0.920, 0.480),
    "inland-empire": (0.075, 0.505, 0.480, 0.940),
    "encyclopedia": (0.515, 0.505, 0.920, 0.940),
}


def stitch_pale_circuit_hero() -> None:
    """Stitch the four per-skill Pale Circuit boxes into pale-circuit-boxes.png."""
    paths = [DST / f"pale-circuit-{skill}.png" for skill in SKILLS]
    if not all(p.exists() for p in paths):
        missing = [p.name for p in paths if not p.exists()]
        print(f"SKIP stitch (missing {missing})")
        return

    box_w, box_h = 460, 690
    pad_x, pad_y, gap = 28, 28, 22
    canvas_w = pad_x * 2 + box_w * len(paths) + gap * (len(paths) - 1)
    canvas_h = pad_y * 2 + box_h
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (36, 32, 28, 255))

    for idx, p in enumerate(paths):
        scaled = Image.open(p).convert("RGBA").resize((box_w, box_h), Image.Resampling.LANCZOS)
        x = pad_x + idx * (box_w + gap)
        y = pad_y
        shadow = Image.new("RGBA", (box_w + 16, box_h + 16), (0, 0, 0, 0))
        shadow.paste(Image.new("RGBA", (box_w, box_h), (10, 8, 6, 130)), (8, 8))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=6))
        canvas.alpha_composite(shadow, (x - 4, y - 2))
        canvas.paste(scaled, (x, y))

    out = DST / "pale-circuit-boxes.png"
    canvas.convert("RGB").save(out, optimize=True)
    print(f"stitched {out.name}  {canvas.size}")


def main() -> None:
    for src_name, dst_name in ORIGINALS.items():
        src = SRC / src_name
        if not src.exists():
            continue
        shutil.copy2(src, DST / dst_name)
        print(f"copied {dst_name}  {Image.open(src).size}")

    stitch_pale_circuit_hero()

    # Portraits.
    portraits_path = DST / "four-portraits.png"
    if portraits_path.exists():
        im = Image.open(portraits_path)
        w, h = im.size
        for skill, (x0, y0, x1, y1) in PORTRAITS.items():
            box = im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
            out = DST / f"portrait-{skill}.png"
            box.save(out)
            print(f"cropped {out.name}  {box.size}")


if __name__ == "__main__":
    main()
