# Design assets

Source files for the visual directions documented in [`../../designs.md`](../../designs.md).

| File | What it is |
|---|---|
| `pale-circuit-boxes.png` | Four DOS-era boxes, one per skill — the primary direction |
| `pale-circuit-volition.png` · `-rhetoric.png` · `-inland-empire.png` · `-encyclopedia.png` | Per-skill crops of the above |
| `four-portraits.png` | Four oil-painted portraits, one per skill |
| `portrait-volition.png` · `-rhetoric.png` · `-inland-empire.png` · `-encyclopedia.png` | Per-skill crops of the above |
| `zaum-modern-boxes.jpg` | ZA/UM Mindware — retail cartons, invented vendors |
| `vendor-boxes.jpg` | The four houses — library bindings on a desk |
| `dos-boxes.jpg` | ZA/UM DOS — late-MS-DOS shelf boxes with painted covers |

The two designs on a clean grid crop cleanly; the three photographic sets are
angled and overlap, so they ship whole.

Each skill's `SKILL.md` shows its own box art. Regenerate the crops with
`python3 crop.py` (needs Pillow and the source art at
`~/Downloads/designs`) if the source art changes — the crop fractions live in
that script.
