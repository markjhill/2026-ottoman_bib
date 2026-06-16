# Pipeline recovery guide

How to roll back to any previous stage, what is safe, what is not, and how to
rebuild from first principles.

---

## The short answer

The pipeline has two permanent anchor points from which everything else can be
rebuilt:

| Anchor | Location | What builds from it |
|--------|----------|---------------------|
| **Column images** | `output/{vol}/columns/` | All entry images, OCR CSV |
| **VLM parse CSV** | `output/parsed_vision_vol{N}.csv` | All corrected parse data |

Neither of these files is ever modified by any correction tool.  As long as they
exist, any downstream state can be regenerated — although some steps are
expensive (VLM calls) and some require re-doing manual GUI work.

---

## What lives where, and who touches it

```
output/{vol}/
    spreads/     ← raw scan input        — NEVER touched
    pages/       ← Stage 01 output       — NEVER touched
    columns/     ← Stage 02 output       — NEVER touched by review tools
    entries/     ← Stage 02 output       — ⚠ MODIFIED by review_parsed.py
                                            (split / merge / stitch renumber)

output/
    ocr_vol{N}.csv            ← Stage 02  — ⚠ MODIFIED by review_parsed.py
    parsed_vision_vol{N}.csv  ← Stage 03  — NEVER modified (protected explicitly)
    parsed_corrected_vol{N}.csv ← Stage 04 — created/updated by review_parsed.py;
                                             always regeneratable

data/
    corrections.db        ← segmentation audit log — NOT touched by review_parsed.py
    parse_corrections.db  ← parse audit log        — only appended to, never destructively modified
```

### Stage 02 — OCR / segmentation correction (`tools/review.py`)

`review.py` records segmentation corrections (column boundaries, entry splits)
to `data/corrections.db`.  Nothing is applied until you run the cascade:

```python
from lib.corrections import list_corrections
from lib.pipeline_runner import apply_correction
for c in list_corrections(vol=1, status='pending'):
    apply_correction(c['id'])
```

The cascade regenerates **entry images and `ocr_vol{N}.csv`** from the column
images.  It does not touch `columns/`, `pages/`, or any parse CSVs.

### Stage 04 — Parse review (`tools/review_parsed.py`)

`review_parsed.py` operates **directly on the file system** — no separate apply
step.  Every Split / Merge / Stitch action immediately:

1. Overwrites, creates, or deletes files in `output/{vol}/entries/`
2. Updates rows in `output/ocr_vol{N}.csv`
3. Updates `output/parsed_corrected_vol{N}.csv`
4. Appends a record to `data/parse_corrections.db`

`parsed_vision_vol{N}.csv` is **never touched**.

---

## Recovery paths

### Recover `parsed_corrected_vol{N}.csv` only

This is the cheapest rollback — discard all accept/skip/re-parse decisions,
keep everything else as-is.

```bash
# Delete the corrected CSV.
# review_parsed.py re-initialises it from parsed_vision on next launch.
del output\parsed_corrected_vol1.csv
```

The entry images and OCR CSV are unchanged; only the parse-level decisions are
reset.

---

### Roll back to post-VLM state (Stage 03)

Use this when you want to undo all parse-review edits — splits, merges,
stitches — and start fresh from the original VLM output.

```bash
# 1. Regenerate entry images and ocr_vol{N}.csv from column images.
#    --use-corrections preserves the segmentation-level corrections in corrections.db.
python 02_ocr/segment_entries.py --volumes 1 --use-corrections

# 2. Delete the corrected CSV so review_parsed.py re-initialises it.
del output\parsed_corrected_vol1.csv

# 3. (Optional) Re-launch the review tool — it will load parsed_vision fresh.
python tools\review_parsed.py --vol 1
```

After step 1 the entries directory contains the same images as immediately
after the Stage 02 cascade — i.e. any splits, merges, or stitches you did in
`review_parsed.py` are gone.

> **Limitation — parse corrections are not automatically replayable.**
> `parse_corrections.db` records every action taken in `review_parsed.py`, but
> there is currently no script that re-applies those corrections automatically
> after a rollback.  If you need to redo them, you must use the GUI again.
> The audit log shows exactly what was done and in what order, so the work is
> documented even if it is not yet scriptable.

---

### Roll back to post-segmentation state (Stage 02)

Use this when you want to rebuild from correctly-segmented columns without the
segmentation corrections (i.e. reset `corrections.db` changes too).

```bash
# WARNING: this discards segmentation corrections.  Use --use-corrections instead
# if you want to keep them.

python 02_ocr/ocr_columns.py     --volumes 1 --force-override
python 02_ocr/segment_entries.py --volumes 1 --force-override
```

Then re-run Stage 03 (VLM) and Stage 04 (parse review) as needed.

---

### Full rebuild from column images

The column images in `output/{vol}/columns/` are always intact.  Everything
below them can be rebuilt in order:

```
Step  Script                                            Output
────  ────────────────────────────────────────────────  ────────────────────────────────
  2a  02_ocr/ocr_columns.py     --volumes N             Column OCR JSON sidecars
  2b  02_ocr/segment_entries.py --volumes N             entries/*.png + ocr_vol{N}.csv
  ──  (apply segmentation corrections if any)           corrected entries/*.png + CSV
   3  03_parse/parse_arc.py     --volumes N --vision    parsed_vision_vol{N}.csv
   4  tools/review_parsed.py    --vol N                 parsed_corrected_vol{N}.csv
```

Steps 2a/2b and 3 are automated.  Step 4 requires manual GUI work unless a
replay script has been written for `parse_corrections.db`.

---

### Full rebuild from page images

If column images are also lost, rebuild from pages:

```
01_segment/split_pages.py  → pages
01_segment/crop_columns.py → columns
... then continue as above
```

---

## Which files to back up before a long parse-review session

If you are about to do a lot of Split / Merge / Stitch work and want a safety
net without relying on the rebuild path:

```bash
# Quick snapshot (copy, do not move — originals must stay in place)
xcopy /E /I output\1\entries  output\1\entries_backup
copy  output\ocr_vol1.csv     output\ocr_vol1_backup.csv
```

These two files are the only ones `review_parsed.py` modifies beyond its own
output CSV.  `parsed_vision_vol{N}.csv` never needs backing up.

---

## File safety reference

| File | Modified by | Safe to delete and regenerate? |
|------|-------------|-------------------------------|
| `output/{vol}/spreads/` | nothing | — do not delete (source data) |
| `output/{vol}/pages/` | nothing | regenerate from spreads via `01_segment` |
| `output/{vol}/columns/` | nothing | regenerate from pages via `01_segment` |
| `output/{vol}/entries/` | `review_parsed.py` (split/merge/stitch) | yes — `segment_entries.py --use-corrections` |
| `output/ocr_vol{N}.csv` | `review_parsed.py` (split/merge/stitch) | yes — `segment_entries.py --use-corrections` |
| `output/parsed_vision_vol{N}.csv` | **nothing — explicitly protected** | yes — but requires VLM re-run (expensive) |
| `output/parsed_corrected_vol{N}.csv` | `review_parsed.py` (all actions) | yes — delete and relaunch `review_parsed.py` |
| `data/corrections.db` | `review.py` (records); cascade (marks applied) | no — manual corrections lost |
| `data/parse_corrections.db` | `review_parsed.py` (appends only) | no — audit trail lost; no replay script yet |

---

## Notes

**Why are column images the safer anchor than entry images?**
Entry images are downstream of two correction layers (segmentation corrections
in `corrections.db`, then parse-level corrections in `review_parsed.py`).
Column images sit above both — regenerating entries from columns automatically
incorporates the segmentation corrections via `--use-corrections`.

**Why is `parsed_vision_vol{N}.csv` protected?**
VLM calls are the only part of the pipeline that costs money and time at scale
(~6 000 API calls per volume, several hours per volume on arc:nexus).
`review_parsed.py` creates a separate `parsed_corrected_vol{N}.csv` at first
launch and never touches the source file, so a bad review session cannot
destroy the VLM output.

**What is `parse_corrections.db` good for?**
It provides a complete audit trail of what a reviewer changed and why (with
optional notes), plus a `pending`/`applied` status so partial sessions can be
resumed.  A future `replay_parse_corrections.py` script could re-apply
structural corrections after a rollback; the information needed is all there.
