#!/usr/bin/env python3
"""Copy the design assets into the repo and crop per-skill box art.

The two designs laid out on a clean grid (four boxes across; four portraits in
a 2x2) crop cleanly. The three photographic box sets are angled and overlap,
so they ship whole.
"""
from __future__ import annotations

import pathlib
import shutil

from PIL import Image

SRC = pathlib.Path("/home/svnbjrn/Downloads/designs")  # source art lives outside the repo
DST = pathlib.Path(__file__).resolve().parent
DST.mkdir(parents=True, exist_ok=True)

ORIGINALS = {
    "2f8f3dbe-a126-4586-9f16-38cb56048963.png": "pale-circuit-boxes.png",
    "tsk_511b6040ec85cb6dc2edeff6d258d996.png": "four-portraits.png",
    "Gemini_Generated_Image_6pe8se6pe8se6pe8.jpeg": "zaum-modern-boxes.jpg",
    "Gemini_Generated_Image_i1rd2vi1rd2vi1rd.jpeg": "dos-boxes.jpg",
    "Generated Image December 07, 2026 - 10_09PM.jpg": "vendor-boxes.jpg",
}

SKILLS = ["volition", "rhetoric", "inland-empire", "encyclopedia"]

# Pale Circuit: four boxes across, full height. Fractions of the source width.
PALE = {
    "volition": (0.008, 0.248),
    "rhetoric": (0.255, 0.495),
    "inland-empire": (0.503, 0.743),
    "encyclopedia": (0.750, 0.992),
}

# Four portraits: a 2x2 grid.
PORTRAITS = {
    "volition": (0.075, 0.045, 0.480, 0.480),
    "rhetoric": (0.515, 0.045, 0.920, 0.480),
    "inland-empire": (0.075, 0.505, 0.480, 0.940),
    "encyclopedia": (0.515, 0.505, 0.920, 0.940),
}


def main() -> None:
    for src_name, dst_name in ORIGINALS.items():
        src = SRC / src_name
        if not src.exists():
            print(f"MISSING {src}")
            continue
        shutil.copy2(src, DST / dst_name)
        print(f"copied {dst_name}  {Image.open(src).size}")

    # Pale Circuit boxes.
    im = Image.open(DST / "pale-circuit-boxes.png")
    w, h = im.size
    for skill, (x0, x1) in PALE.items():
        box = im.crop((int(w * x0), 0, int(w * x1), h))
        out = DST / f"pale-circuit-{skill}.png"
        box.save(out)
        print(f"cropped {out.name}  {box.size}")

    # Portraits.
    im = Image.open(DST / "four-portraits.png")
    w, h = im.size
    for skill, (x0, y0, x1, y1) in PORTRAITS.items():
        box = im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
        out = DST / f"portrait-{skill}.png"
        box.save(out)
        print(f"cropped {out.name}  {box.size}")


if __name__ == "__main__":
    main()
