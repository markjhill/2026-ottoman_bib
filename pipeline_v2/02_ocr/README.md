# Stage 02: OCR & Entry Segmentation

Runs Tesseract OCR on column images and uses the resulting text — not YOLO —
to locate individual bibliographic entries.  Cross-column fragments are
detected and stitched within the same pass.

> **Why not YOLO for entries?**  Inter-entry whitespace is only marginally
> larger than intra-entry line spacing and varies with column density.  The
> document's own formatting conventions are more reliable: every entry opens
> with an ALL CAPS title line and closes with a catalogue number
> (`\d{1,5}[A-Z]?`), and BAK cross-references are identified by a `BAK.`
> marker on the second line.  OCR text exploits all of these directly.

---

## Scripts

| Script | Input | Output |
|--------|-------|--------|
| `ocr_columns.py` | `output/{vol}/columns/*.png` | `data/ocr_columns/{vol}/{stem}.json` |
| `segment_entries.py` | JSON files + column images | `output/{vol}/entries/*.png` + `output/ocr_vol{vol}.csv` + `output/review/stitched/` |
| `check_column_clips.py` | `data/ocr_columns/{vol}/*.json` | `data/clip_report.csv` + `data/clip_worklist.txt` |
| `recrop_columns.py` | `clip_worklist.txt` + `output/{vol}/pages/*.png` | replacement `output/{vol}/columns/*.png` |
| `recrop_flagged.py` | `clip_worklist_recroped.txt` | re-runs OCR + segmentation for affected volumes |

> `ocr.py` and `reconstruct.py` are superseded by the scripts above and
> kept only for reference.

---

## Workflow

```bash
# 1. OCR all column images (slow, resumable — skips already-done columns)
python 02_ocr/ocr_columns.py --volumes 1 2 3 4 5

# 2. Dry-run: check entry counts before writing anything
python 02_ocr/segment_entries.py --volumes 1 --dry-run

# 3. Segment entries, write crops and CSV
python 02_ocr/segment_entries.py --volumes 1 2 3 4 5
#    Re-run this (and only this step) any time you change segment_entries.py
#    or after completing the stitch review GUI (Stage 03 pre-step).
#    OCR does NOT need to be re-run — segment_entries reads existing JSON files.

# 4. Detect poorly-cropped columns (text clipped at image edge)
python 02_ocr/check_column_clips.py --volumes 1 2 3 4 5
#    → data/clip_report.csv      (all columns with clip scores — review in Excel)
#    → data/clip_worklist.txt    (flagged stems, one "vol:stem" per line)

# 5. Clear any leftover session file, then fix crops interactively
del data\clip_worklist.session.json          # skip if it doesn't exist
python 02_ocr/recrop_columns.py
#
#    Left panel:  current (bad) column crop
#    Right panel: source page (draw box) or spread (two-step fix)
#
#    Two fix modes per item:
#      "Confirm column crop"  — column was cropped from the page with wrong
#                               boundaries. Draw a new box on the source page.
#      "Fix page from spread" — the page itself was poorly cropped (affects both
#                               columns on that page). Two-step fix:
#                                 Step 1: draw a box on the spread → new page PNG
#                                 Step 2: drag a split line on the new page
#                                         → new L and R column PNGs
#                               Both sibling columns are auto-marked done.
#
#    Skip / ← Back available; progress auto-saved to clip_worklist.session.json
#    → writes data/clip_worklist_recroped.txt on exit (vol:stem format)

# 6. Re-OCR and re-segment only the affected columns/volumes
python 02_ocr/recrop_flagged.py --worklist data/clip_worklist_recroped.txt

# 7. Re-check — count should drop. Repeat steps 5-6 until stable.
python 02_ocr/check_column_clips.py --volumes 1 2 3 4 5
#    If still flagged: delete session file, re-run recrop_columns.py, re-run recrop_flagged.py
#    If 0 flagged (or remainder are acceptable false positives): proceed

# 8. Review stitched entries (output/review/stitched/{vol}/)
#    before proceeding to Stage 03
```

> **Worklist format:** `clip_worklist.txt` uses `vol:stem` entries (e.g. `5:V_P155_R_L`)
> so volume is always unambiguous — the same spread number exists in every volume.
> Never edit the worklist to remove the `vol:` prefix.

> **Tuning clip detection:** the default threshold (4 % of high-confidence words
> touching the edge) works well for typical YOLO crops.  If too many false
> positives appear (dense text legitimately reaching the column margin), raise it:
> `python 02_ocr/check_column_clips.py --threshold 0.07`

---

## Entry detection signals

Signals are applied in order within each column to locate entry boundaries.

### Split signals (trigger a new entry)

| Signal | Description |
|--------|-------------|
| **ALL CAPS title line** | Multi-word line with >85% uppercase letters — strong entry START marker |
| **Catalogue ID at line end** | `\d{1,5}\s*[A-Z]?` at the end of a line — strong entry END marker |
| **Relative whitespace** | Gap > `entry_split_ratio × median_line_gap` — supporting signal |

### Classification signals (applied after splitting)

| Signal | Classifies as |
|--------|--------------|
| `BAK[.:]` on any line in the entry | `cross_ref` — cross-reference, no catalogue ID expected |
| No catalogue ID at column end | `fragment` — entry continues in the next column |

### Entry types

| Type | Description |
|------|-------------|
| `normal` | Complete entry with ALL CAPS title + catalogue number |
| `cross_ref` | Starts with ALL CAPS title; second line is `BAK. <referenced title>`; no catalogue number |
| `fragment` | Last entry of a column with no catalogue number — continues in the next column |
| `stitched` | Fragment stitched with its continuation from the next column |

### Entry structure

```
SOME ALL CAPS TITLE              ← entry start (ALL CAPS)
Author. City: Publisher, 1932.   ← publication block (normal entries)
                          1234   ← catalogue number → entry end
```

```
SOME ALL CAPS TITLE              ← entry start (ALL CAPS)
BAK. Another Title Here          ← cross-reference marker
                                 ← no catalogue number (cross_ref type)
```

### Fragment stitching

Columns are processed in reading order:
`P001_L_L → P001_L_R → P001_R_L → P001_R_R → P002_L_L → …`

When the last entry of column N has no catalogue number it is held as a
pending fragment.  The first entry of column N+1 is then stitched onto it,
**unless** that entry is a `cross_ref` (BAK entries are always standalone).

Stitched images are stacked vertically and a three-panel review card
(fragment 1 | fragment 2 | stitched) is saved to
`output/review/stitched/{vol}/`.

---

## Sequence validation

After segmentation, catalogue numbers are checked for continuity across the
volume.  Anomalies are flagged in the `sequence_flag` CSV column but **never
auto-corrected** — all fixes go through the review stage.

| Flag | Meaning |
|------|---------|
| `duplicate` | Same catalogue number seen twice |
| `out_of_order` | Number lower than previous |
| `large_gap` | Jump > 20 (possible OCR misread or legitimate skip) |

Letter-suffix IDs (`123A`, `456M`) are valid and do not raise flags.

---

## Output CSV columns

`output/ocr_vol{vol}.csv`

| Column | Description |
|--------|-------------|
| `filename` | Entry crop filename (also the sidecar JSON stem) |
| `volume` | Volume number |
| `page_num` | Spread number |
| `page_side` | L or R page of spread |
| `column` | L or R column of page |
| `col_stem` | Full column stem, e.g. `V_P007_L_L` — use this for re-cropping |
| `entry_num` | Sequential position within the source column |
| `y1` | Top pixel bound in the primary column image |
| `y2` | Bottom pixel bound in the primary column image |
| `col_stem_2` | Second column stem (stitched entries only) |
| `y1_2` | Top pixel bound in the second column image |
| `y2_2` | Bottom pixel bound in the second column image |
| `ocr_text` | Combined OCR text for the entry |
| `ocr_length` | Character count |
| `line_count` | Number of OCR lines (1 = likely phantom number-only entry) |
| `catalogue_id` | Detected catalogue ID (`""` for cross-refs and unresolved fragments) |
| `entry_type` | `normal` / `cross_ref` / `fragment` / `stitched` |
| `confidence` | `high` / `medium` — detection confidence |
| `sequence_flag` | `""` / `duplicate` / `out_of_order` / `large_gap` |
| `is_stitched` | True if reconstructed from two columns |
| `source_col_2` | Alias for `col_stem_2` (kept for back-compatibility) |
| `is_cross_reference` | True for BAK entries |

### Sidecar JSON

Each entry PNG has a companion `*.json` in the same directory:

```json
{
  "col_stem":    "V_P007_L_L",
  "col_stem_2":  "",
  "entry_type":  "normal",
  "catalogue_id": "35",
  "lines":  [{"bbox": [x1,y1,x2,y2], "text": "SOME ALL CAPS TITLE"}, ...],
  "lines_2": []
}
```

The sidecar stores the raw OCR lines with bounding boxes so that:
- **Corrections** can recompute entry text / boundaries without re-running Tesseract
- **Split / merge** operations in Stage 04 can work directly from the stored lines
- **Re-cropping** only needs `col_stem + y1/y2` from the CSV

---

## Configuration (`config/pipeline_config.yaml`)

```yaml
tesseract_cmd:    "C:/Program Files/Tesseract-OCR/tesseract.exe"
tessdata_prefix:  "C:/Program Files/Tesseract-OCR/tessdata"
ocr_columns_dir:  "data/ocr_columns"   # intermediate JSON files
entry_split_ratio: 1.5                 # tune if over/under-splitting
```

**Tuning `entry_split_ratio`:**  lower values (e.g. 1.2) produce more splits
and may over-segment dense columns; higher values (e.g. 2.0) produce fewer
splits and may merge adjacent entries.  The ALL CAPS and catalogue-number
signals override whitespace, so this mainly affects columns where those
signals fail (OCR errors on the number, rare all-caps words mid-entry).

---

## Notes

- **Tesseract language**: `tur` (Latin-script Turkish). Ottoman Arabic-script
  text is not OCR'd; entries with it will have low `ocr_length` — expected.
- **Vol 5 addenda**: slightly different layout (catalogue number on right side).
  Investigate after first full segmentation run; may need a separate signal.
- **Re-running**: `ocr_columns.py` is resumable (skips existing JSONs).
  `segment_entries.py` overwrites the CSV and re-crops all entries — delete
  `data/ocr_columns/{vol}/` first if you want to re-OCR from scratch.

---

## Image preprocessing (`ocr_columns.py`)

Before passing each column image to Tesseract, `preprocess_for_ocr()` applies
one conditional step:

**Upscaling for Vol 5.**  The Vol 5 source PDF was scanned on a smaller bed
(A4) than Vols 1–4 (A3), so its column images are ~730 px wide vs ~1050 px.
At that width individual characters are only 20-25 px tall, which degrades
Tesseract accuracy.  Any column narrower than 1050 px is upscaled to 1050 px
using bicubic interpolation before OCR.

**Coordinate correction.**  Because `segment_entries.py` crops entry images
using the bounding boxes stored in the OCR JSON — and it crops from the
*original* (non-upscaled) column PNG on disk — all bounding box coordinates
returned by Tesseract are scaled back to the original image space before being
written to JSON.  The `width` and `height` fields in each JSON also reflect
the original image dimensions, not the upscaled ones.  This keeps the OCR and
segmentation steps fully decoupled: `segment_entries.py` does not need to know
that upscaling occurred.

No other preprocessing (binarisation, denoising, contrast enhancement) is
applied.  Tests showed that these steps either had no effect on the clean
majority of images or introduced artefacts that degraded Tesseract output.
