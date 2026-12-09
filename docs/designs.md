# Design directions

Five visual directions for the four skills, all of them packaging concepts for
the same product: **four cognitive skills that run on your own machine**. Every
one treats the product as *software you buy in a box* rather than a service —
which is the honest reading of what this repo now is: a zero-key, zero-network,
stdlib-only local core.

The designs live in [`assets/designs/`](assets/designs/). The per-skill crops
(`pale-circuit-<skill>.png`, `portrait-<skill>.png`) are what the individual
`SKILL.md` files show.

---

## 1. Pale Circuit Software — the primary direction

![Pale Circuit Software box set](assets/designs/pale-circuit-boxes.png)

Four separate 1990s DOS / early-Windows cardboard boxes, one per skill, unified
under a strict flat-print vintage packaging system: aged cream cardboard
(`#F5F0E6`), near-black heavy condensed all-caps display titles (`#1A1A1A`),
thin saturated orange rules and corner icons (`#FF6B00`), and **two stacked
vintage UI screenshot panels** per box framed by muted teal-blue title bars
(`#2A6F8F`) over dark navy terminals with green and amber monospaced output,
finished with DOS system requirements and a UPC barcode.

| Skill | Promise | Stacked UI panels on the box | Corner icons |
|---|---|---|---|
| Volition | *Keep your own counsel.* | `PREFLIGHT` (capability / commitments / info flow) + `AST DIFF PREVIEW` (`locate_only`, `applied: false`) | Plumb bob |
| Rhetoric | *Put your case together.* | `TOULMIN PASS` (claim / warrant / qualifier) + `DUNG GROUNDED` (attack / defended / extension) | Balanced scales + crossed quills |
| Inland Empire | *Follow the feeling.* | `SURFACE` (associative hits + local Model2Vec) + `GRAPH LEDGER` (nodes / edges / FTS5 BM25 / offline voice) | Moth + keyhole |
| Encyclopedia | *Look it up before you forget.* | `FTS5 INDEX` (BM25 scores + `local_corpus`) + `RRF PIPELINE` (local vs optional adapters + semantic cache) | Contour mountain |

**Why it is the primary direction.** Every detail on the box is *true of the
actual product*:

- The system requirements (`386 PC`, `DOS 5.0`, `4 MB RAM`, `0 API KEYS`) make
  the zero-key, zero-subprocess, stdlib-only local core concrete — the
  packaging cannot be contradicted.
- Both stacked UI panels on every box reflect real shipped runtime surfaces:
  Volition's preflight passes & `locate_only` AST diff; Rhetoric's 4-pass
  Toulmin & Pass-2 Dung grounded extension; Inland Empire's `surface` & FTS5
  graph ledger; Encyclopedia's `local_corpus` BM25 index & RRF fusion.
- The unified flat-print cardboard palette (`#F5F0E6` / `#1A1A1A` / `#FF6B00` /
  `#2A6F8F`, zero gloss or gradients) reads as *deliberately local* rather than
  ornamental nostalgia.
**Per-skill art:** [Volition](assets/designs/pale-circuit-volition.png) ·
[Rhetoric](assets/designs/pale-circuit-rhetoric.png) ·
[Inland Empire](assets/designs/pale-circuit-inland-empire.png) ·
[Encyclopedia](assets/designs/pale-circuit-encyclopedia.png)

---

## 2. The four portraits

![Four portraits](assets/designs/four-portraits.png)

A gallery wall of four oil-painted portraits, one per skill, hung on a dark
wall in heavy frames. No text but the name.

| Skill | Image | Reading |
|---|---|---|
| Volition | a still, pale face inside a frozen halo | resolve under pressure |
| Rhetoric | two screaming profiles in fire | argument as collision |
| Inland Empire | a dreaming figure dissolving into a violet nebula | the unconscious as weather |
| Encylo Emopedia | a bespectacled scholar buried in loose paper | knowledge as sediment |

**Why it works.** It treats the four skills as *facets of one mind* rather than
four utilities, and it gives the project a gravity the utility framing cannot:
Encylo Emopedia and the others are the names a person would give to parts of
themselves. The lack of UI is the point — this direction sells the *idea*, and
it would pair well with the Pale Circuit boxes as a campaign (portraits for the
wall, boxes for the shelf).

**Per-skill art:** [Volition](assets/designs/portrait-volition.png) ·
[Rhetoric](assets/designs/portrait-rhetoric.png) ·
[Inland Empire](assets/designs/portrait-inland-empire.png) ·
[Encylo Emopedia](assets/designs/portrait-encyclopedia.png)

---

## 3. ZA/UM Mindware

![ZA/UM box set](assets/designs/zaum-modern-boxes.jpg)

White retail cartons on a desk, each with a fictional corporate identity:

- **Volition 1.2** — *Revachol Psychometrics / ZA/UM Mindware* · Mental Integrity, Ego Preservation & Moral Fortitude System
- **Rhetoric 3.0** — *Coalition Discourse Systems* · Dialectical Discourse & Political Argumentation Processor
- **Inland Empire 1.0** — *Insulindian Oneiric Labs* · Intuitive Subconscious Diagnostics & Esoteric Imagination Engine
- **Encyclopedia 1.0** — *Revachol Archival Sciences* · Comprehensive Historical Fact Engine & Cultural Knowledge Base

**Why it works.** The invented-vendor conceit turns each skill into a product
from a *company* — with a headquarters, a support line and a warning label
("INLAND EMPIRE — LISTEN TO INANIMATE OBJECTS · DECODE PREMONITIONS · ACCESS THE
PALE"). It is the most plausible of the five for a marketplace listing, because
a plugin does read like a product from a vendor.

**Against it.** "Revachol" and "ZA/UM" are Transhumanist-flavored fiction. That
is a strong flavour to impose on a tool that people actually install, and the
inscriptions are decorative rather than informative.

---

## 4. The four houses

![Four houses box set](assets/designs/vendor-boxes.jpg)

Soft-cover library bindings standing on a desk — the product as *books on a
shelf* rather than software in a box:

- **Volition v3.1** — *Revachol Psychometrics* · Mental Resilience, Willpower & Motivation
- **Rhetoric** — *The Dialectic Group* · discourse & argumentation engine · *Master the Art of Debate, Persuasion & Sophistry*
- **Inland Empire** — *Subconscious Soft* · Active Imagination & Surreal Intuition System · *3.5" DISKS ENCLOSED*
- **Encyclopedia** — *Reference Historical Society* · The Complete Trivia & Historical Archive · *A Monumental Database of Facts & Lore*

**Why it works.** The bookshelf metaphor is the most honest of the three
photographic sets: this product *is* a reference work. The "3.5" DISKS ENCLOSED"
sticker and the spiral-bound 1995 aesthetic make the zero-dependency claim
concrete.

---

## 5. ZA/UM DOS

![ZA/UM DOS box set](assets/designs/dos-boxes.jpg)

Late-MS-DOS shelf boxes with painted cover art, a `ZA/UM` logo, diskette and
CD-ROM badges, and a sticker reading **OVER 100,000 WORLD FACTS!**:

- **Volition v3.0** — *The Morale & Self-Control Companion* — a crowned philosopher
- **Rhetoric v2.5** — *The Persuasion, Perspective & Discourse* — a golden automaton head
- **Inland Empire v1.0** — *The Dreams, Hunches & Imagination* — a figure dissolving into the void
- **Encyclopedia '95** — *The World Knowledge & Historical Database* — a head full of books

**Why it works.** The "OVER 100,000 WORLD FACTS!" badge is the most direct
statement of the product's promise, and the painted covers carry more character
than the geometric ZA/UM set. The `'95` on Encyclopedia is a good joke: it dates
the knowledge base before the model knew anything.

**Against it.** It is the closest of the five to the Pale Circuit direction and
therefore the most redundant with it — same era, same conceit, less craft.

---

## Recommendation

**Ship Pale Circuit as the identity; keep the portraits as campaign art.**

Pale Circuit is the only direction whose every detail is verifiable against the
product, and "386 PC / DOS 5.0 / 4 MB RAM / 0 API KEYS" is a claim the local
core can actually back up. The portraits cost nothing to adopt alongside it and
carry the idea where packaging cannot.

The three photographic directions are worth keeping as art direction references
rather than shipping states — the invented vendors are a strong flavour that
would have to be earned by the product's tone, and the repo's tone is currently
utilitarian.
