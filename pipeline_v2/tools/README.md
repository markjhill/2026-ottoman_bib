# Correction tools

GUI and command-line tools for recording and applying human corrections to
pipeline segmentation errors.

---

## How to run a correction end to end

### Step 1 — Open the GUI and record corrections

```bash
python tools/review.py --vol 1
```

1. Select a spread from the list on the right.
2. The spread loads with overlaid boxes: **blue** = page, **green** = column,
   **orange** = entry.
3. Click a box to select it (red handles appear on the edges).
4. Drag an edge handle to adjust the boundary.
5. For a column: set **Rotation °** if the scan is tilted.
6. Add an optional note, then click **Save Correction**.

Corrections are written to `data/corrections.db` with status `pending`.  The GUI
does not apply anything yet — it just records intent.

### Step 2 — Apply the segmentation cascade

Run this locally (no GPU needed):

```bash
python -c "
from lib.corrections import list_corrections
from lib.pipeline_runner import apply_correction
for c in list_corrections(vol=1, status='pending'):
    apply_correction(c['id'])
"
```

What this does per correction type:

| Type | Steps run |
|------|-----------|
| `entry_segmentation` | Re-slice all spans from existing OCR JSON → delete old entry PNGs → new entry PNGs (renumbered 1..N) → update OCR CSV |
| `column_boundary` | Re-crop from page (+ rotate) → Tesseract → re-segment entries → new entry PNGs → update OCR CSV |
| `entry_boundary` | Re-slice single entry from existing OCR JSON → new entry PNG + sidecar → update OCR CSV |

After a successful cascade each correction is promoted from `pending` → `applied`.

### Step 3 — Re-parse affected entries with the LLM

Run on a machine with a GPU (can be HPC):

```bash
python apply_llm.py --vol 1 --device cuda
# or for multiple volumes:
python apply_llm.py --vol 1 2 3 4 5 --device cuda
```

This reads `corrections.db`, identifies which OCR CSV entries were affected,
re-runs Qwen, and merges the updated rows back into `parsed_vol{N}.csv`.

---

## Re-running the pipeline after corrections

The pipeline guard in `ocr_columns.py` and `segment_entries.py` stops a
re-run from silently overwriting applied corrections:

```
ERROR: Column V_P005_L_L (vol 1) has applied human corrections.
Re-run with one of:
  --use-corrections   preserve corrections, skip corrected columns
  --force-override    overwrite corrections (irreversible)
```

Normal re-run (preserves all corrections):

```bash
python 02_ocr/ocr_columns.py     --volumes 1 --use-corrections
python 02_ocr/segment_entries.py --volumes 1 --use-corrections
```

---

## Files

| File | Purpose |
|------|---------|
| `tools/review.py` | tkinter GUI — spread viewer, box editor, saves corrections |
| `lib/corrections.py` | SQLite store; pipeline guard (`has_applied`, `guard_column`) |
| `lib/pipeline_runner.py` | Cascade runner — re-crop, Tesseract, entry crops, OCR CSV |
| `apply_llm.py` | Standalone LLM re-parse command (root of pipeline_v2/) |

---

## Correction types

### `entry_segmentation`

The full ordered entry list for a column is replaced atomically.  Produced by
the GUI whenever you use **Merge**, **Split**, or **Add entry** on a column.
When applied, all existing entry images for the column are deleted and re-created
numbered 1..N in the order you specified.  No Tesseract re-run (re-slices from
the existing column OCR JSON).

Payload:
```json
{"entries": [{"y1_px": 0, "y2_px": 180}, {"y1_px": 180, "y2_px": 420}, ...]}
```
(y coordinates are in column-pixel space)

**GUI operations that produce this type:**

| Operation | How to trigger |
|-----------|----------------|
| **Merge** | Ctrl+click two or more entries in the same column, then click **Merge** |
| **Split** | Click an entry, click **Split**, drag the purple line to the cut point, click **Confirm** |
| **Add entry** | Click **Add entry**, drag a rectangle on the canvas, click **Done** |

All three operations update a per-column working list (`_working[col_stem]`).
One `entry_segmentation` record is saved per dirty column when you click **Save**.

### `column_boundary`

The column crop itself is wrong — too narrow, clipping text, or at an angle.
Adjust the x/y extents and optional rotation.

Payload: `{"x1": 120, "y1": 0, "x2": 580, "y2": 2400, "rotation_deg": -1.8}`
(coordinates are in page-pixel space)

Full cascade: re-crop → Tesseract → re-segment entries → update OCR CSV.

### `entry_boundary` *(legacy)*

Single-entry y-bound adjustment from an earlier GUI version.  Still applied by
the cascade, but the GUI no longer generates this type — use `entry_segmentation`
instead.

Payload: `{"entry_num": 3, "new_y1_px": 240, "new_y2_px": 580}`
(coordinates are in column-pixel space)

---

## Database schema

`data/corrections.db` — SQLite, single table `corrections`:

| Column | Type | Notes |
|--------|------|-------|
| `id` | INTEGER PK | Auto-increment |
| `vol` | INTEGER | Volume 1–5 |
| `col_stem` | TEXT | e.g. `V_P005_L_L` |
| `correction_type` | TEXT | `entry_segmentation`, `column_boundary`, or `entry_boundary` |
| `payload` | TEXT | JSON payload (see above) |
| `status` | TEXT | `pending` → `applied` → `superseded` |
| `created_at` | TEXT | ISO 8601 UTC |
| `applied_at` | TEXT | ISO 8601 UTC, null until cascade runs |
| `note` | TEXT | Free-text from GUI |

---

## Notes and limitations

**Adjacency:** when a column boundary is moved, the GUI checks for x-overlap
with the adjacent column.  If overlap is detected it requires you to fix the
neighbour in the same session before either can be saved.

**Rotation:** the cascade applies `cv2.warpAffine` around the crop centre before
passing the image to Tesseract.  Positive degrees = clockwise.

**LLM is separate by design:** `apply_llm.py` is intentionally decoupled from
the GUI so it can run on HPC while corrections are recorded locally.  Use
`--model` to swap in a different model (Qwen 4B, VLM, etc.).

**Web interface:** `lib/corrections.py` has no tkinter dependency and is designed
to be imported by a future Flask/FastAPI backend.  `tools/review.py` is a
placeholder prototype.
