# Ottoman Bibliography Pipeline — Version 2

End-to-end pipeline for extracting structured bibliographic metadata from
Ottoman Turkish catalogue scans. Each volume is processed independently and
results are stored in per-volume CSVs; a separate merged-entries CSV will house
cross-entry records once data cleaning is complete.

---

## Table of contents

1. [Architecture overview](#1-architecture-overview)
2. [Directory structure](#2-directory-structure)
3. [Pipeline stages](#3-pipeline-stages)
4. [The GUI review tool](#4-the-gui-review-tool)
5. [Corrected CSV schema](#5-corrected-csv-schema)
6. [Addendum entries](#6-addendum-entries)
7. [Multi-volume mode](#7-multi-volume-mode)
8. [Correction system](#8-correction-system)
9. [Running the pipeline](#9-running-the-pipeline)
10. [Recovery and reproducibility](#10-recovery-and-reproducibility)

---

## 1. Architecture overview

```
Scanned spreads (PDF)
        │
        ▼  01_segment/
  Page images  →  Column images  →  Entry crop PNGs
        │
        ▼  02_ocr/
  ocr_vol{N}.csv   (segmentation metadata, y-coordinates, col_stems)
        │
        ▼  03_parse/
  parsed_vision_vol{N}.csv   (VLM-extracted bibliographic metadata)
        │
        ▼  tools/review_parsed.py  (GUI)
  parsed_corrected_vol{N}.csv  (human-reviewed, corrected)
        │
        ▼  (future)
  merged_entries.csv   (addendum + primary combined records)
```

Two families of CSV are maintained **per volume**:

| File | Owner | Never modified by |
|------|-------|-------------------|
| `ocr_vol{N}.csv` | Stage 02 | GUI tools |
| `parsed_vision_vol{N}.csv` | Stage 03 | GUI tools |
| `parsed_corrected_vol{N}.csv` | GUI / human | Stages 01–03 |

`parsed_vision_vol{N}.csv` is the immutable source of truth.
`parsed_corrected_vol{N}.csv` is initialised from it on first launch and then
updated by every GUI action thereafter. Stages 01–03 are never re-run on
corrected data.

---

## 2. Directory structure

```
pipeline_v2/
├── 01_segment/          YOLO segmentation (spread → page → column → entry)
├── 02_ocr/              Tesseract column OCR + entry boundary detection
├── 03_parse/
│   └── parse_arc.py     VLM parsing via KCL ARC API
├── lib/
│   └── pipeline_runner.py  Cascade correction runner
├── tools/
│   ├── review_parsed.py    Launch script for the GUI
│   ├── parse_pane.py       Parse-review pane (tkinter)
│   ├── seg_pane.py         Segmentation-review pane (tkinter)
│   ├── cascade_ops.py      Shared operations (split/merge/stitch/reparse)
│   └── repair_parsed_csv.py  CLI utility to remove ghost rows
├── data/
│   ├── corrections.db       Segmentation correction store
│   └── parse_corrections.db Parse correction store
└── output/
    ├── {vol}/
    │   ├── spreads/     S{n:03d}.png
    │   ├── pages/       V_P{n:03d}_{side}.png
    │   ├── columns/     V_P{n:03d}_{side}_{col}.png
    │   └── entries/     V_P{n:03d}_{side}_{col}_E_{n:05d}.png
    ├── ocr_vol{N}.csv
    ├── parsed_vision_vol{N}.csv
    └── parsed_corrected_vol{N}.csv
```

**Filename convention** for entry images:

```
V_P{page:03d}_{page_side}_{col_side}_E_{entry:05d}.png
     │          │            │
     │          L or R       L or R (left/right column on the page)
     page number (spread number used as page proxy)
```

Page numbers restart at 1 for each volume, so the same filename can appear in
multiple volumes. Volume is always tracked explicitly alongside the filename.

---

## 3. Pipeline stages

### Stage 01 — Segmentation (`01_segment/`)

Three YOLO detectors run in sequence:

| Level | Input | Output |
|-------|-------|--------|
| Page detector | Spread PNG | Page PNGs |
| Column detector | Page PNG | Column PNGs |
| Entry detector | Column PNG | Entry crop PNGs |

The entry detector also writes `ocr_vol{N}.csv` with one row per entry crop,
recording `col_stem`, `page_num`, `page_side`, `column`, `y1`, `y2`, and
`entry_num`. These y-coordinates are **column-relative** (pixels from the top
of the column image, not the page).

### Stage 02 — OCR entry segmentation (`02_ocr/`)

Tesseract (`tur` language) is run on column images to detect entry boundaries
from structural cues (ALL-CAPS title lines, right-aligned catalogue numbers).
This stage does **not** attempt to read Ottoman Arabic script — it only uses
Latin-transliterated structure markers.

Output: refined `ocr_vol{N}.csv` with corrected y-boundaries.

### Stage 03 — VLM parsing (`03_parse/parse_arc.py`)

Each entry crop PNG is sent as a base64-encoded image to the KCL ARC API
(model `arc:nexus`, Qwen3.6-35B, or `arc:lite` / `arc:nano` for lighter work).
The model simultaneously transcribes the Ottoman text and extracts structured
bibliographic fields. No Tesseract output is passed to the model.

Output: `parsed_vision_vol{N}.csv` — one row per publication within an entry
(entries with multiple editions/printings have `publication_index` 0, 1, 2 …).

```bash
export ARC_AI_API_KEY="sk-..."
python 03_parse/parse_arc.py --volumes 1 2 3 4 5 --vision
```

---

## 4. The GUI review tool

```bash
python tools/review_parsed.py --vol 1
# or start on a specific volume:
python tools/review_parsed.py --vol 3 --model arc:nexus
```

The application has two tabs sharing a top bar:

```
Volume: ○1 ○2 ○3 ○4 ○5  ○All    Model: [arc:nexus ▾]    Max tokens: [8192]
╔══════════════════╦════════════════════════════════════════════════════╗
║  Segmentation    ║  Parse Review                                      ║
╚══════════════════╩════════════════════════════════════════════════════╝
```

### Parse Review pane layout

```
┌────────────────┬──────────────────────┬─────────────────────┬─────────────────┐
│ Entry list     │ Column context       │ Entry image         │ Parsed fields   │
│ (filterable)   │ (page strip with     │ (zoomable/pannable) │ (editable form) │
│                │  entry boxes)        │                     │                 │
└────────────────┴──────────────────────┴─────────────────────┴─────────────────┘
│ ◄ Prev  Next ►    [status bar]         Model  MaxTokens  [action buttons]      │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### Entry list

Each row shows: `[CAT S]!sus  filename  title/cat-id`

| Tag | Meaning |
|-----|---------|
| `FAI` | parse_confidence = failed |
| `LOW` | parse_confidence = low |
| `ADD` | Addendum not yet linked to its primary entry (purple) |
| `MIS` | catalogue_id missing |
| `MED` | parse_confidence = medium |
| ` ok ` | Clean entry |
| `S` suffix | Entry is stitched (spans two column segments) |
| `!gap`, `!ord`, `!dup` | Suspicious catalogue-number gap / out-of-order / duplicate |

**Filters:** Issues only toggle · Category radio buttons · Free-text search
(filename or title) · Suspicious-only toggle · Sort by filename or catalogue
number.

**Click on a box** in the column context pane to jump directly to that entry's
record.

### Action buttons

| Button | What it does |
|--------|-------------|
| **Re-parse** | Re-sends the entry image to the VLM at 100 %, 75 %, 50 % scale (stops at first success) |
| **Re-parse (add.)** | Addendum workflow — see §6 |
| **Split** | Drag a horizontal line on the entry image to split into two entries |
| **Merge ↓** | Merge with the next entry in the same column |
| **Stitch →** | Combine this entry with a continuation segment in another column |
| **Unstitch** | Reverse a stitch — splits the combined image back into two |
| **✓ Accept** | Mark as reviewed (sets parse_confidence = accepted) |
| **⊘ Skip** | Mark as blank/separator (sets parse_confidence = skip) |
| **✕ Delete** | Remove the entry from both CSVs and disk |
| **+ Insert** | Drag in the column context to insert a new entry boundary |
| **✎ Bounds** | Drag handles in column context to adjust an entry's y-boundaries |
| **⟳ Reparse All Failed** | Batch re-parse every entry flagged as failed (progress dialog) |

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `←` / `→` | Prev / Next entry |
| `Ctrl+wheel` | Zoom column context |
| `wheel` | Scroll column context |

---

## 5. Corrected CSV schema

`parsed_corrected_vol{N}.csv` — one row per publication index per entry.

### Identity / segmentation

| Column | Description |
|--------|-------------|
| `volume` | Volume number (1–5) |
| `entry_img` | PNG filename (e.g. `V_P005_L_L_E_00001.png`) |
| `col_stem` | Column identifier without entry suffix |
| `entry_type` | `normal` \| `addendum` |
| `publication_index` | 0-based; entries with multiple editions have >1 row |

### Stitch

| Column | Description |
|--------|-------------|
| `is_stitched` | Boolean — entry spans two column segments |
| `stitch_confidence` | Confidence note from stitching |

### Bibliographic

| Column | Description |
|--------|-------------|
| `catalogue_id` | Catalogue number (e.g. `1234` or `1234A`) |
| `raw_ocr` | Full VLM transcription of the entry image |
| `title_raw` | Title as transcribed |
| `subtitle_raw` | Subtitle |
| `author_raw` | Author(s) |
| `translator_raw` | Translator(s) |
| `editor_raw` | Editor(s) |
| `other_contributors_raw` | Any other contributors |
| `notes_raw` | Cataloguer's notes |
| `is_cross_reference` | Boolean — BAK. / see-also entry |
| `referenced_title_raw` | Target title of cross-reference |
| `referenced_catalogue_id` | Target catalogue ID of cross-reference |

### Publication (one set per publication_index row)

| Column | Description |
|--------|-------------|
| `place_of_publication` | Place |
| `publisher_raw` | Publisher |
| `date_raw` | Date as transcribed (Rumi / Hijri) |
| `date_gregorian` | Converted Gregorian year (if determinable) |
| `edition_raw` | Edition statement |
| `physical_description` | Collation, dimensions, etc. |
| `language` | Language of the work |
| `script` | Script (Ottoman, Latin, etc.) |
| `is_periodical` | Boolean |
| `periodical_type` | Type of periodical if applicable |
| `frequency_raw` | Publication frequency |
| `series_title_raw` | Series |
| `series_number_raw` | Number within series |

### Addendum linking

| Column | Description |
|--------|-------------|
| `is_addendum` | Boolean — this entry is an addendum |
| `addendum_for_id` | catalogue_id of the primary entry this supplements |
| `addendum_entry_img` | (on primary rows) the addendum's entry_img filename |
| `merge_status` | `""` \| `"linked"` \| `"link_failed"` |

### Parse metadata

| Column | Description |
|--------|-------------|
| `parse_confidence` | `high` \| `medium` \| `low` \| `failed` \| `accepted` \| `skip` |
| `parse_notes` | Free-text notes from the VLM or reviewer |

---

## 6. Addendum entries

Volume 5 contains **addendum** entries (*zeyl / ek*) — supplementary records
that belong to an earlier primary catalogue entry (which may be in an earlier
volume). Each addendum image ends with the primary entry's catalogue number,
printed **right-justified, in bold, in a slightly smaller font** than the main
body text.

### Workflow

**1. Click "Re-parse (add.)"** on an entry identified as an addendum.

An optional hint dialog appears — you can pre-fill the expected catalogue number
if you already know it; leave blank to let the VLM find it.

**2. VLM parse (Stage A — Identify)**

The entry image is sent to the VLM with the standard bibliographic prompt plus
an addendum note. The model:
- Transcribes the full entry text into `raw_ocr`
- Extracts title, author, edition, publication details etc. as normal
- Sets `is_addendum = true`
- Reads the catalogue number at the bottom-right and puts it in `addendum_for_id`

The result is saved to the addendum's volume corrected CSV.

**3. Link step (Stage B — Link)**

The application searches all volume corrected CSVs for a row whose
`catalogue_id` matches `addendum_for_id`:

- **Success:** Both CSVs are updated atomically:
  - Addendum row → `merge_status = "linked"`
  - Primary row → `addendum_entry_img = <addendum filename>`, `merge_status = "linked"`
  
- **Failure:** Addendum row → `merge_status = "link_failed"`. The entry appears
  in the GUI list tagged **ADD** (purple) under the "Unlinked addendum" filter
  category. Common causes: the VLM misread the reference number, or the primary
  entry hasn't been parsed yet. Correct `addendum_for_id` manually in the form
  and re-run "Re-parse (add.)" to retry the link.

### Merged entries (future)

Once data cleaning is complete, a separate `merged_entries.csv` will be created
by sending both the primary and addendum images to the VLM simultaneously.
The merged record will list all publications (original + addendum) under a
single catalogue ID with consecutive `publication_index` rows. Both source rows
in their respective volume CSVs will be flagged `merge_status = "merged"` so
they can be identified as components of a merged record.

The merged CSV is intentionally separate so that if the merge prompt is revised,
the source rows can be re-merged without touching the per-volume data.

---

## 7. Multi-volume mode

Click **All** in the volume selector (top bar) to load all five volumes
simultaneously. This is useful for cross-volume catalogue-number review and
locating addendum link targets.

In multi-volume mode:
- All five `parsed_corrected_vol{N}.csv` files are merged into a single entry
  list for display.
- Entries are displayed with a `v{N}:` prefix in the list (e.g. `v3:P045_L_R_…`)
  so identically-named files from different volumes are visually distinct.
- **Every write still goes to the correct individual per-volume CSV.** The
  `_active_corrected_csv` property resolves the target file from the current
  entry's `volume` field.
- Column context and entry images are loaded from the correct volume's
  `output/{vol}/` subdirectory.

Switching back to a numbered volume radio button exits multi-volume mode and
reloads a single volume.

---

## 8. Correction system

### Segmentation corrections (`data/corrections.db`)

Stored and applied by `lib/pipeline_runner.py`. Each correction records which
spread/column was changed and what was done. Applying a correction re-runs only
the affected pipeline steps downstream of the change.

### Parse corrections (`data/parse_corrections.db`)

Every GUI action records a correction:

| Type | Trigger |
|------|---------|
| `parse_reparse` | Re-parse button |
| `parse_reparse_addendum` | Re-parse (add.) button |
| `parse_split` | Split action |
| `parse_merge` | Merge ↓ action |
| `parse_stitch` | Stitch → action |
| `parse_unstitch` | Unstitch action |
| `parse_delete` | Delete action |
| `parse_accept` | ✓ Accept action |
| `parse_skip` | ⊘ Skip action |
| `parse_recrop` | ✎ Bounds adjustment |
| `parse_manual_edit` | Direct form field edit |

Corrections are marked `applied` immediately after the corrected CSV is written.
They are stored for audit purposes; no replay mechanism is needed because the
corrected CSV is always the authoritative state.

### Repair utility

If ghost rows appear in the corrected CSV (rows referencing PNGs that no longer
exist on disk — e.g. after a segmentation correction deleted and recreated
entries), run:

```bash
# Dry-run audit only
python tools/repair_parsed_csv.py --vol 1 --report-only

# Remove ghost rows (writes backup first)
python tools/repair_parsed_csv.py --vol 1

# Remove all rows for columns that have any ghost (more aggressive)
python tools/repair_parsed_csv.py --vol 1 --mode full-column
```

---

## 9. Running the pipeline

### Prerequisites

```bash
pip install ultralytics opencv-python pillow pandas pytesseract openai
```

Set the API key for the KCL ARC endpoint:

```bash
export ARC_AI_API_KEY="sk-..."
```

Or create `~/.ottoman_pipeline` as a symlink to the `pipeline_v2/` root to
allow the tools to locate `output/` regardless of working directory.

### Full pipeline run (new volume)

```bash
# Segment
python 01_segment/segment.py --level pages   --vol 5
python 01_segment/segment.py --level columns --vol 5
python 01_segment/segment.py --level entries --vol 5

# OCR-based entry segmentation refinement
python 02_ocr/ocr_columns.py    --vol 5
python 02_ocr/segment_entries.py --vol 5

# VLM parse
python 03_parse/parse_arc.py --volumes 5 --vision
```

### GUI review

```bash
python tools/review_parsed.py --vol 1
```

### Typical per-volume review order

1. Filter to **Failed** entries → Reparse All Failed (batch button)
2. Filter to **Low confidence** → review and re-parse individually
3. Filter to **Unlinked addendum** → use Re-parse (add.) on each
4. Filter to **Missing ID** → manually fill `catalogue_id` in the form
5. Filter to **Suspicious** → check gaps and out-of-order runs
6. Switch to catalogue-number sort → scroll for duplicates

---

## 10. Recovery and reproducibility

**Safe to delete and rebuild:**
- `parsed_corrected_vol{N}.csv` — re-initialise from `parsed_vision_vol{N}.csv`
  (loses all manual corrections)
- Entry PNGs in `output/{vol}/entries/` — rebuild by re-running Stage 02

**Never auto-modified by tools:**
- `output/{vol}/columns/*.png`
- `parsed_vision_vol{N}.csv`

**To roll back a specific entry** to its original parsed state:

```python
import shutil, pandas as pd
# Re-copy the source row into the corrected CSV
src = pd.read_csv("output/parsed_vision_vol1.csv", dtype=str)
cor = pd.read_csv("output/parsed_corrected_vol1.csv", dtype=str)
entry = "V_P005_L_L_E_00001.png"
cor = cor[cor["entry_img"] != entry]
cor = pd.concat([cor, src[src["entry_img"] == entry]], ignore_index=True)
cor.to_csv("output/parsed_corrected_vol1.csv", index=False, encoding="utf-8-sig")
```

See **[RECOVERY.md](RECOVERY.md)** for the full rollback guide.
