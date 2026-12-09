# Design assets

Source files for the visual directions documented in [`../../designs.md`](../../designs.md).

| File | What it is |
|---|---|
| `pale-circuit-boxes.png` | Four vintage DOS-era cardboard boxes stitched side-by-side (`#F5F0E6` / `#1A1A1A` / `#FF6B00` / `#2A6F8F`) — the primary direction |
| `pale-circuit-volition.png` · `-rhetoric.png` · `-inland-empire.png` · `-encyclopedia.png` | Per-skill vintage packaging box art (`680×1020`, shown in each `SKILL.md`) |
| `four-portraits.png` | Four oil-painted portraits, one per skill |
| `portrait-volition.png` · `-rhetoric.png` · `-inland-empire.png` · `-encyclopedia.png` | Per-skill crops of the above |
| `zaum-modern-boxes.jpg` | ZA/UM Mindware — retail cartons, invented vendors |
| `vendor-boxes.jpg` | The four houses — library bindings on a desk |
| `dos-boxes.jpg` | ZA/UM DOS — late-MS-DOS shelf boxes with painted covers |

The two designs on a clean grid crop cleanly; the three photographic sets are
angled and overlap, so they ship whole.

Each skill's `SKILL.md` shows its own box art. Re-stitch `pale-circuit-boxes.png`
from the four `pale-circuit-<skill>.png` covers (or re-crop the portraits from
`~/Downloads/designs`) with `python3 crop.py` (needs Pillow).
