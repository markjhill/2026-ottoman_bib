# Stage 01: Segmentation

Converts raw PDFs into individual entry images through three levels of
YOLO-based detection. Each level requires its own model, trained on a small
set of manually annotated examples.

## Overview

```
PDF
 └─► extract_spreads.py ──► output/{vol}/spreads/        (one image per PDF page)
      └─► segment.py --level pages   ──► output/{vol}/pages/    (~2 per spread)
           └─► segment.py --level columns ──► output/{vol}/columns/  (~2 per page)
                └─► segment.py --level entries ──► output/{vol}/entries/ (~10 per column)
```

## Workflow per level

For each level (pages, columns, entries) the process is:

1. **Sample** — pick a representative set of source images
2. **Annotate** — draw bounding boxes interactively
3. **Train** — train a YOLO detector on the annotations
4. **Segment** — run the detector across all volumes

---

## Step 0 — Extract raw spreads

Each PDF page is a two-page spread. This saves them as-is before any splitting.

```bash
python 01_segment/extract_spreads.py --volumes 1 2 3 4 5
# Output: output/{vol}/spreads/S{spread:03d}.png
```

---

## Step 1 — Pages (spread → individual pages)

```bash
# Sample 50 spread images per volume
python 01_segment/sample.py --level spreads --n 50

# Annotate: draw a box around each page within the spread (usually 2 boxes)
python 01_segment/annotate.py \
    --images output/samples/spreads \
    --output data/annotations/pages \
    --class-name page

# Train
python 01_segment/train.py \
    --annotations data/annotations/pages \
    --model models/page_detector.pt \
    --epochs 50

# Segment all spreads
python 01_segment/segment.py --level pages --volumes 1 2 3 4 5
# Output: output/{vol}/pages/V_P{spread:03d}_{L|R}.png
```

**Annotation tips:**
- Draw one box tightly around each printed page within the spread
- Most spreads have exactly 2 pages; some (covers, blanks) may have 1
- Exclude the gutter/spine area from both boxes
- `d` = delete last box, `n` = next image, `q` = quit

---

## Step 1b — Validate and review page segmentation

Before moving on to column detection, run a validation pass to catch
mis-segmented pages.

```bash
# Detect size outliers and extra detections per spread
python 01_segment/validate_pages.py --level pages --volumes 1 2 3 4 5

# Review and correct flagged images interactively (local only — needs a display)
python 01_segment/review_pages.py
```

The validator flags two classes of problem:

| Flag | Meaning | Likely cause |
|------|---------|--------------|
| `extra_detection` | A spread produced more than 2 page images (label is not L or R) | YOLO detected a sub-region of a page as a third page |
| `size_outlier` | A page image is significantly narrower or shorter than the volume median | YOLO grabbed one column of a spread instead of the full page |

The review app shows the flagged image alongside its source spread and offers
four actions:

| Button | Effect |
|--------|--------|
| **Delete** | Move the file to `data/page_review/trash/` (recoverable) and mark resolved |
| **Split from Spread** | Load the spread image, drag a red line to set the page boundary, write new `_L.png` and `_R.png`, trash the bad file |
| **Keep** | Mark as a false positive (e.g. a legitimate single-column title page) |
| **← Back** | Return to the previous item |

Progress is auto-saved after every action; the session can be interrupted and
resumed at any time.

**Threshold**: pages below 75 % of the volume median width *or* height are
flagged. Adjust with `--threshold 0.70` if the default is too aggressive or
too lenient for a particular volume.

---

## Step 2 — Columns (page → columns)

```bash
python 01_segment/sample.py --level pages --n 50

python 01_segment/annotate.py \
    --images output/samples/pages \
    --output data/annotations/columns \
    --class-name column

python 01_segment/train.py \
    --annotations data/annotations/columns \
    --model models/column_detector.pt \
    --epochs 50

python 01_segment/segment.py --level columns --volumes 1 2 3 4 5
# Output: output/{vol}/columns/V_P{spread:03d}_{L|R}_{L|R}.png
```

### Step 2b — Validate column segmentation

After running column detection, run a second validation pass to catch pages
where the column detector found only 0 or 1 columns:

```bash
python 01_segment/validate_pages.py --level columns --volumes 1 2 3 4 5
python 01_segment/review_pages.py
```

This adds a fifth action to the review app:

| Button | Effect |
|--------|--------|
| **Split Page → Cols** | Load the page image, drag a red line to set the column boundary, write `{stem}_L.png` and `{stem}_R.png` into `columns/`, trash any bad existing column file |

Pages with only 1 detected column that are genuinely single-column (title
pages, blank pages, etc.) should be marked **Keep**.

**Annotation tips:**
- Draw one box around each text column (usually 2 per page)
- Exclude page numbers, headers, and margins
- Some pages (title pages, full-page illustrations) have only 1 column or none

---

## Step 3 — Entries

> **YOLO is not used for entry segmentation.**
>
> Entry boundaries are too subtle for reliable YOLO detection: columns vary in
> density, inter-entry gaps are only marginally larger than intra-entry line
> gaps, and the document's formatting conventions (ALL CAPS titles, catalogue
> numbers, BAK cross-references) are better exploited through OCR text analysis.
>
> Entry segmentation is handled entirely in **Stage 02** by `ocr_columns.py`
> and `segment_entries.py`. The `yolo_entry_model` config key and
> `models/entry_detector.pt` are not used.

`segment.py --level entries` and the entries section of the YOLO pipeline are
therefore skipped. Proceed directly to Stage 02 after column segmentation.

---

## Manually fixing a spread during annotation

If you notice a bad page segmentation while working through `annotate.py`,
you can re-crop that spread by hand without stopping annotation or running
`validate_pages.py` first.  In a second terminal:

```bash
python 01_segment/review_pages.py --fix --vol <vol> --spread <spread>

# Examples — all three forms are accepted:
python 01_segment/review_pages.py --fix --vol 1 --spread 42
python 01_segment/review_pages.py --fix --vol 1 --spread 042
python 01_segment/review_pages.py --fix --vol 1 --spread S042
```

This opens the box-crop dialog directly on that spread image.  Draw a box
around the left page (L) and the right page (R) — excluding page numbers and
margins, matching the training convention — then click **Confirm**.

The resulting crops are written to `output/{vol}/pages/V_P{n}_L.png` and
`V_P{n}_R.png`, overwriting any existing files for that spread.  Any
extra-detection files (e.g. `V_P042_3.png`) are **not** automatically removed;
delete them by hand or let `validate_pages.py` pick them up later.

Return to `annotate.py` and continue — no restart needed.

### What is and isn't affected by a manual fix

| | Affected? |
|---|---|
| `data/annotations/` (training dataset) | **No** — untouched |
| `models/page_detector.pt` (trained model) | **No** — untouched |
| Re-running `segment.py` after retraining | **No** — segment skips files that already exist, so manual fixes are preserved |
| A full clean re-segmentation (delete + rerun) | **Yes** — manual fixes would be lost |

### Making a fix permanent (hard-negative mining)

A hand-fixed spread is a perfect training example showing the model what it got
wrong.  To ensure the retrained model handles it correctly — and so you never
need to hand-fix it again — annotate it:

```bash
# Point annotate.py at just the one spread you fixed
python 01_segment/annotate.py \
    --images output/{vol}/spreads \
    --output data/annotations/pages \
    --class-name page
# Then press 'n' to skip through to the spread you want, annotate it, and quit
```

Or copy the specific spread image into a temporary folder and annotate from
there.  Once it is in the training set, retrain and re-run segmentation — the
model will get it right automatically and the hand fix becomes unnecessary.

### Downstream column images after a fix

If column segmentation has already been run, the column images derived from
the old (wrong) page are now stale.  To clean them up:

```bash
# Delete stale column images for the affected page(s), e.g.:
del output\3\columns\V_P201_L_*.png
del output\3\columns\V_P201_R_*.png

# Then re-run column segmentation for that volume (existing files are skipped,
# so only the missing columns for the fixed pages are regenerated):
python 01_segment/segment.py --level columns --volumes 3
```

This does not affect any column annotation data or the column detector model —
only the output images in `columns/` are changed.

---

## Resuming annotation

Progress is auto-saved to `progress.json` in the annotation output directory.
Re-running `annotate.py` skips already-annotated images.

## Re-training

Models can be fine-tuned on new examples without starting from scratch:

```bash
python 01_segment/train.py \
    --annotations data/annotations/entries \
    --model models/entry_detector.pt \
    --epochs 50
# If models/entry_detector.pt already exists it is used as the starting point.
```

## Output filename conventions

| Level | Pattern | Example | Produced by |
|-------|---------|---------|-------------|
| Spread | `S{spread:03d}.png` | `S001.png` | `extract_spreads.py` |
| Page | `V_P{spread:03d}_{side}.png` | `V_P001_L.png` | `segment.py --level pages` |
| Column | `V_P{spread:03d}_{side}_{col}.png` | `V_P001_L_R.png` | `segment.py --level columns` |
| Entry | `V_P{spread:03d}_{side}_{col}_E_{entry:05d}.png` | `V_P001_L_R_E_00003.png` | `segment_entries.py` (Stage 02) |

`side` = L (left page of spread) or R (right page of spread)
`col`  = L (left column of page) or R (right column of page)

Volume is identified by directory, not filename — consistent with v1.
