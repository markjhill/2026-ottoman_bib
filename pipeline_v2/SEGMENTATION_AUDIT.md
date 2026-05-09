# Segmentation Audit — Pipeline v2

How the pipeline transforms PDF pages into OCR'd, catalogued entry records;
what coordinate and metadata artefacts exist at each level; and how a
correction GUI could surgically re-run only the affected downstream steps.

---

## 1. Pipeline overview

```
PDF
 └─ extract_spreads.py ──────────────────────── output/{vol}/spreads/S{n:03d}.png
      │
      └─ segment.py --level pages ─────────────── output/{vol}/pages/V_P{n}_{L|R}.png
           │
           └─ segment.py --level columns ────────── output/{vol}/columns/V_P{n}_{side}_{L|R}.png
                │
                └─ ocr_columns.py ─────────────────── data/ocr_columns/{vol}/{col_stem}.json
                     │
                     └─ segment_entries.py ────────────── output/{vol}/entries/{col_stem}_E_{n:05d}.png
                                                           output/{vol}/entries/{col_stem}_E_{n:05d}.json  ← sidecar
                                                           output/ocr_vol{vol}.csv
                                                                │
                                                                └─ parse.py ────── output/parsed_vol{vol}.csv
```

---

## 2. Stage-by-stage: what is stored and what is lost

### Stage 01a — PDF → Spreads (`extract_spreads.py`)

Each PDF page is a two-page spread. Pages are rendered at 300 DPI to PNG with no
further processing.

| Stored | Path |
|---|---|
| Spread PNG | `output/{vol}/spreads/S{spread:03d}.png` |

**Lost:** nothing at this stage. The spread number maps directly to the PDF page
number (1-indexed). The DPI setting is in `config/pipeline_config.yaml`.

---

### Stage 01b — Spreads → Pages (`segment.py --level pages`)

YOLO detects the left and right page within each spread. Pages are sorted by x1
and labelled L / R. A 5 px padding is added. The output filename encodes full
provenance.

| Stored | Path |
|---|---|
| Page PNG | `output/{vol}/pages/V_P{spread}_{L\|R}.png` |

**Lost:** the raw YOLO bounding box `(x1, y1, x2, y2)` for each page detection
is **not persisted**. Only the cropped image survives. If the crop is wrong
(e.g. a page is clipped on one side), fixing it requires re-running YOLO with
different confidence/IoU settings or adjusting the page image manually.

---

### Stage 01c — Pages → Columns (`segment.py --level columns`)

YOLO detects the left and right column within each page. Because text sometimes
does not fill the full column height (e.g. end-of-chapter pages), `full_height=True`
is set: YOLO provides **only the x-position** of each column, and the crop always
runs the full page height (y = 0 → page height). An overlap-correction heuristic
reflects one column to produce the other when YOLO fires twice on the same column.

| Stored | Path |
|---|---|
| Column PNG | `output/{vol}/columns/V_P{spread}_{side}_{L\|R}.png` |

**Lost:** the YOLO x-extents (`x1`, `x2`) for each column detection are not saved.
Correcting a column boundary (e.g. a column that is horizontally clipped) requires
re-running the page-level segmentation.

---

### Stage 02a — Columns → OCR JSON (`ocr_columns.py`)

Tesseract runs on each column image in two passes:

| Pass | Config | Purpose |
|---|---|---|
| 1 | `--psm 6` (uniform block) | Dense body text — the bulk of each column |
| 2 | `--psm 11` (sparse) | Isolated catalogue numbers in a larger font below gaps |

Pass-2 lines are only kept if they do not overlap any Pass-1 line and match the
catalogue-number pattern (short, digits-first, no dimension/page-count markers).

Output is one JSON per column:

```jsonc
// data/ocr_columns/{vol}/{col_stem}.json
{
  "stem": "V_P005_L_L",
  "width": 1059,
  "height": 2392,
  "lines": [
    {
      "bbox": [56, 61, 385, 93],        // [x1, y1, x2, y2] in column-image pixels
      "text": "AB-I NEVBAHAR",
      "words": [
        {"text": "AB-I",      "bbox": [56, 61, 162, 93],  "conf": 86},
        {"text": "NEVBAHAR",  "bbox": [170, 61, 385, 93], "conf": 92}
      ]
    },
    ...
  ]
}
```

**Stored:** per-line bounding boxes (column-pixel space), full word-level detail
with per-word Tesseract confidence scores.

**Lost:** nothing significant. This JSON is the richest data artefact in the
pipeline. Every line and word from Tesseract survives, and it is never modified
downstream — entries are segmented *from* this data, not written back to it.

---

### Stage 02b — OCR JSON → Entries (`segment_entries.py`)

This is the most complex step. Three signals identify entry boundaries:

1. **ALL CAPS title line** — primary start marker (≥ 2 words, > 85% uppercase)
2. **Catalogue number line** — marks end of the previous entry (bare 1–5 digit
   number, optionally with a letter suffix like `101A`)
3. *(Whitespace gap was considered but removed as unreliable — only signals 1 and 2
   are active)*

Entries are then classified:

| Type | Condition |
|---|---|
| `normal` | ALL CAPS title + catalogue number found |
| `cross_ref` | BAK[.:] found anywhere in the entry |
| `fragment` | No catalogue number found — likely continues in next column |
| `stitched` | Fragment from column N joined to continuation in column N+1 |

Confidence is degraded to `medium` if: the title line is not clearly ALL CAPS, or if
the entry was stitched. A sequence check flags `duplicate`, `out_of_order`, and
`large_gap` (> 20 IDs) but never auto-corrects.

**Two artefacts are written per entry:**

#### Entry PNG
`output/{vol}/entries/{col_stem}_E_{n:05d}.png`

For normal entries: a y-crop of the column image from `entry.y1 − 5px` to
`entry.y2 + 5px`, full column width.

For stitched entries: the fragment from column N is stacked on top of the
continuation from column N+1, padded to a common width.

#### Entry sidecar JSON
`output/{vol}/entries/{col_stem}_E_{n:05d}.json`

```jsonc
{
  "col_stem":    "V_P005_L_L",
  "col_stem_2":  "",              // non-empty for stitched entries
  "entry_type":  "normal",
  "catalogue_id": "1",
  "lines": [
    {"bbox": [56, 61, 385, 93],   "text": "AB-I NEVBAHAR"},
    {"bbox": [55, 100, 744, 135], "text": "İvan Tourgu&niev den Abdullah Zühdü"},
    {"bbox": [54, 146, 711, 181], "text": "Istanbul İkdam Matbaası 1321 (1903)"},
    {"bbox": [2, 191, 665, 226],  "text": ".. 370.S. 16x11 11x65 . , e"},
    {"bbox": [54, 249, 72, 278],  "text": "1"}
  ],
  "lines_2": []                   // continuation lines for stitched entries
}
```

Bounding boxes are in **column-image pixel space**.

#### OCR CSV
`output/ocr_vol{vol}.csv` — one row per entry, with:

| Column | Meaning |
|---|---|
| `filename` | Entry PNG filename |
| `volume` | Volume number |
| `page_num` | Spread number (= PDF page number) |
| `page_side` | `L` or `R` (left or right page of the spread) |
| `column` | `L` or `R` (left or right column of the page) |
| `col_stem` | Primary column stem, e.g. `V_P005_L_L` |
| `entry_num` | Entry's position within its source column (1-indexed) |
| `y1`, `y2` | Entry's pixel extent in the primary column image |
| `col_stem_2` | Second column stem (stitched entries only) |
| `y1_2`, `y2_2` | Pixel extent in the second column (stitched entries only) |
| `ocr_text` | Concatenated line text from the sidecar |
| `ocr_length` | Character count |
| `line_count` | Total lines across both columns |
| `catalogue_id` | Extracted catalogue number string (e.g. `101` or `101A`) |
| `entry_type` | `normal` / `cross_ref` / `stitched` / `fragment` |
| `confidence` | `high` / `medium` / `low` |
| `sequence_flag` | `duplicate` / `out_of_order` / `large_gap` / `""` |
| `is_stitched` | Boolean |
| `is_cross_reference` | Boolean |

---

## 3. Provenance chain

A single entry row can be traced back to its origin at every level:

```
parsed_vol{N}.csv
  entry_img = "V_P005_L_L_E_00001.png"
       │
       ├─ col_stem = "V_P005_L_L"
       │      │
       │      ├─ column image:  output/{vol}/columns/V_P005_L_L.png
       │      ├─ column OCR:    data/ocr_columns/{vol}/V_P005_L_L.json
       │      └─ page image:    output/{vol}/pages/V_P005_L.png
       │                                │
       │                                └─ spread image: output/{vol}/spreads/S005.png
       │                                                         │
       │                                                         └─ PDF page 5
       │
       ├─ y1 / y2: pixel bounds within V_P005_L_L.png
       │
       └─ entry sidecar: output/{vol}/entries/V_P005_L_L_E_00001.json
              (lines with individual bboxes and text)
```

The entire provenance chain is reconstructable from `col_stem` + `entry_num`
alone, since every filename is deterministically derived.

---

## 4. What is missing / what to add for correction support

### Currently missing

**Stage 01 (YOLO) bounding boxes are not persisted.**
The x1/x2 crop coordinates for columns, and the x1/y1/x2/y2 coordinates for
pages, are applied and immediately discarded. This means:

- You cannot programmatically adjust a page crop or a column crop without
  re-running YOLO or manually editing the image.
- If a column is clipped, there is no stored "intended x1" to compare against.

**Recommendation:** Add a `segmentation_boxes.json` sidecar at the column level:

```jsonc
// output/{vol}/columns/V_P005_L_L.json  (new file)
{
  "source_page": "V_P005_L",
  "source_spread": "S005",
  "yolo_box": [x1, y1, x2, y2],    // in page-image pixel space
  "full_height": true,
  "padding": 5
}
```

This would make column-boundary corrections auditable and scriptable without
re-running the model.

### Already present but not yet surfaced in a GUI

The entry sidecar JSONs contain everything needed to:
1. Visualise each entry as lines-with-bboxes overlaid on the column image
2. Reassign lines between adjacent entries (merge over-splits, split merges)
3. Re-crop the entry PNG directly from the column image
4. Correct the `catalogue_id` field

---

## 5. Correction workflows for a GUI

There are two distinct levels at which corrections are needed, with very different
costs. The distinction matters for GUI design.

### Two correction modes

**Mode A — Entry boundary correction** (wrong split or merge within an already
correct column image)

The column OCR JSON already has the right content; only the assignment of OCR
lines to entries is wrong. No Tesseract re-run is needed.

**Mode B — Column boundary correction** (the column image itself is misaligned:
clipped on one side, skewed, or the left/right column border is in the wrong place)

The column image is wrong, so the OCR on it is wrong too. Tesseract must re-run on
the corrected column crop before entries can be re-segmented. All entries in that
column are affected.

These two modes look superficially similar in a GUI (both involve dragging a
boundary) but have completely different downstream costs.

---

### Correction cost by level

| Correction type | Re-run required | Affected scope |
|---|---|---|
| Fix `catalogue_id` only | Edit sidecar + CSV; re-run `parse.py` for that entry | 1 entry |
| Fix entry split / merge | Re-crop entry PNG(s); re-run `parse.py` for affected entries | 2–3 entries |
| Fix column boundary (nudge left/right/up/down) | Re-crop column PNG; re-run `ocr_columns.py` for that column; re-run `segment_entries.py` for that column; re-run `parse.py` for all entries in column | All entries in 1 column (~10–25) |
| Fix page crop (spread split wrong) | Re-run `segment.py --level pages` for that spread; then full column + OCR + segment + parse for both pages | All entries in 2 pages |

---

### Mode A flow — entry boundary correction

_Use when: an entry is split too early / too late, or two entries are merged.
The column image is correct._

```
GUI: user drags split line between entries, or merges/splits
           │
           ▼
 Update entry sidecar JSON(s)
 — reassign lines between "lines" arrays
 — recalculate y1/y2 from updated line sets
 — update catalogue_id if needed
           │
           ▼
 Re-crop affected entry PNG(s)
 — read column image (unchanged)
 — slice y1:y2 with padding per entry
           │
           ▼
 Update ocr_vol{N}.csv rows
 — ocr_text, y1, y2, catalogue_id, line_count, confidence
           │
           ▼
 Re-run parse.py for affected entries only
 — delete their rows from parsed_vol{N}.csv
 — re-run with --resume (skip logic handles the rest)
```

---

### Mode B flow — column boundary correction

_Use when: the column image is clipped, the gutter cuts into the text, the scan
angle means one side is missing lines, or the left/right split between columns
is in the wrong place._

```
GUI: user nudges column boundary (x1, x2, or skew)
           │
           ▼
 Update column sidecar JSON (proposed addition — see §4)
 — store new [x1, y1, x2, y2] in page-image pixel space
           │
           ▼
 Re-crop column PNG
 — read page image: output/{vol}/pages/{page_stem}.png
 — apply new x-extents (full height, as before)
 — write new output/{vol}/columns/{col_stem}.png
           │
           ▼
 Re-run ocr_columns.py for that column only
 — delete data/ocr_columns/{vol}/{col_stem}.json
 — re-run ocr_columns.py --volumes N (resume skips all other columns)
           │
           ▼
 Delete all entry sidecars for that column
 — output/{vol}/entries/{col_stem}_E_*.json and *.png
           │
           ▼
 Re-run segment_entries.py for that column only
 — produces new entry sidecars, PNGs, and updated CSV rows
           │
           ▼
 Re-run parse.py for all entries in that column
 — delete their rows from parsed_vol{N}.csv
 — re-run with --resume
```

---

### What the GUI needs to display

**Column view** (primary working surface):
- The column image as background (`output/{vol}/columns/{col_stem}.png`)
- Line bounding boxes from the column OCR JSON overlaid, colour-coded by entry
  assignment
- Draggable horizontal dividers at each entry boundary (y-position)
- The catalogue_id and entry_type label for each entry block

**Page view** (for column boundary corrections):
- The full page image (`output/{vol}/pages/{page_stem}.png`)
- Draggable vertical handles at the left and right edge of each column crop
- Indicator showing the current YOLO-derived column x-extents (once the
  column sidecar JSON from §4 is added)

**Entry detail panel**:
- The entry crop PNG
- The concatenated OCR text
- Editable `catalogue_id`, `entry_type`, `confidence` fields
- For stitched entries: both column panels side by side with their line boxes

### Interaction model

| Action | Mode | Stored change |
|---|---|---|
| Drag horizontal split between entries | A | Reassigns lines in both sidecars; recalculates y1/y2 |
| Merge with next entry | A | Absorbs lines from entry N+1 into N; deletes N+1 sidecar |
| Split entry at line | A | Divides lines; creates new sidecar; renumbers downstream entries |
| Edit catalogue ID | A | Updates sidecar + CSV |
| Mark as cross-reference | A | Sets `entry_type` in sidecar + CSV |
| Nudge column left/right border | B | Updates column sidecar box; triggers column re-OCR + re-segment |
| Adjust column top/bottom margin | B | Same as above |

---

## 6. Data model for correction records

Rather than mutating sidecar JSONs in place, a non-destructive correction layer
would be easier to audit and diff:

```jsonc
// output/corrections/vol1_corrections.jsonl
// One JSON object per line (JSON Lines format)
{
  "entry_img": "V_P005_L_L_E_00001.png",
  "corrected_by": "mark",
  "corrected_at": "2026-05-08T10:00:00",
  "changes": {
    "y1": 55,
    "y2": 285,
    "catalogue_id": "1",
    "entry_type": "normal",
    "lines": [...]   // full replacement line list with bboxes
  }
}
```

A `apply_corrections.py` script could then replay these against the sidecars and
CSV, making the correction history reproducible and reversible.

---

## 7. Known fragilities to flag in a GUI

These entry types are most likely to benefit from manual review:

| Flag | Source | Count (vol 1) |
|---|---|---|
| `entry_type == "stitched"` | OCR CSV | Review cards already saved to `output/review/stitched/` |
| `confidence == "medium"` | OCR CSV | Includes entries without ALL CAPS title |
| `sequence_flag != ""` | OCR CSV | `duplicate`, `out_of_order`, `large_gap` |
| `catalogue_id == ""` | OCR CSV | Fragments that couldn't be matched |
| Multiple entries with same `catalogue_id` | OCR CSV | True duplicates vs. Stage 02 ID extraction errors |

The review cards for stitched entries (`output/review/stitched/{vol}/*.png`) are
three-panel images (Fragment 1 | Fragment 2 / Stitched result) and already exist
— a GUI could simply display them as a review queue.
