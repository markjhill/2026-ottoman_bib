# Pipeline v2 — To-Do

## Stage 01: Segmentation
**Status: ✅ Complete**

- [x] `extract_spreads.py` — PDF → raw spread images
- [x] `sample.py` — sample images for annotation per level
- [x] `annotate.py` — interactive bbox annotation (page / column)
- [x] `train.py` — YOLO training with fine-tune support
- [x] `segment.py` — pages and columns via `--level` flag; `full_height=True` for columns
- [x] `validate_pages.py` — detect size outliers, extra detections, and single-column pages
- [x] `review_pages.py` — tkinter review app: Delete / Split from Spread / Split Page→Cols / Keep
- [x] `README.md`
- [x] Page detector trained and run across all volumes
- [x] Column detector trained and run across all volumes
- [x] Column segmentation validated and problem columns re-reviewed/re-pulled
- [ ] **Note**: entry detector (YOLO) **not used** — entry segmentation moved to Stage 02

---

## Stage 02: OCR & Entry Segmentation
**Status: ✅ Complete**

- [x] `ocr_columns.py` — Tesseract OCR on column images → per-column JSON (resumable)
  - Parallelised with `--workers N` (ProcessPoolExecutor across columns)
- [x] `segment_entries.py` — entry segmentation from OCR; fragment stitching; sequence validation; outputs entry crops + CSV
  - Parallelised with `--workers N --parts N` (splits volumes into column-slices)
  - Resumable with `--resume` (skips existing entry images)
- [x] `README.md`
- [x] `ocr_columns.py` re-run across all volumes (after column re-review)
- [x] **Superseded** (kept for reference): `ocr.py`, `reconstruct.py`
- [x] `segment_entries.py` re-run across all volumes
- [x] Entry counts sanity-checked; spot-check looked good
- [ ] **Deferred**: fix broken column (scan angle, partial crop) — original page has full column

---

## Stage 03: Parse
**Status: 🔄 In progress — script ready, prompt tested, not yet run at scale**

- [x] `README.md` — output schema with MARC21 crosswalk; references metadata plan doc
- [x] `parse.py` — Qwen3 LLM extracts structured metadata from OCR text
  - One row per publication/manifestation (see README for schema)
  - Resume support (skips already-parsed entries)
  - Incremental CSV saves every N entries
  - MPS/CUDA device support; `--device` override flag
  - Default model: `Qwen/Qwen3-8B`; override with `--model`
- [x] Prompt tested on 7 entries (Vol 1); revised to fix:
  - "X'den Y" translation pattern (title was absorbing contributor info)
  - Unlabelled name after title now extracted as author
  - Catalogue number noise stripped from `physical_description`
  - Place/publisher split when city name repeated (e.g. "Kazan Kazan Üniv…")
  - Subtitle extraction (parenthetical and inline forms)
  - Series extraction (`Kütüphane-i X`, `X Kütüphanesi` patterns)
  - Confidence calibration (more conservative)
  - **Known edge case**: personal name followed by OCR colon (e.g. "Şakir Can :")
    may land in `subtitle_raw` instead of `author_raw` — minor, rare
- [ ] `validate_ids.py` — sequence validation (port from v1 `05.2a`)
- [ ] **Action needed**: run `parse.py` across all volumes
  - Command: `python 03_parse/parse.py --volumes 1 2 3 4 5 --device mps`
- [ ] **Action needed**: sanity check output (confidence breakdown, multi-edition rows, cross-references)

---

## Correction system
**Status: ✅ Core infrastructure complete**

- [x] `lib/corrections.py` — SQLite correction store; `has_applied()` guard, CRUD API
- [x] `lib/pipeline_runner.py` — cascade: re-crop (+ rotation) → Tesseract → entry crops → OCR CSV
- [x] `apply_llm.py` — standalone LLM re-parse for affected entries; `--model` / `--device` flags
- [x] `tools/review.py` — tkinter GUI: spread viewer, page/column/entry overlay, edge dragging, adjacency check, rotation spinbox, saves to corrections.db
- [x] Pipeline guards in `ocr_columns.py` and `segment_entries.py` (`--use-corrections` / `--force-override`)
- [x] `tools/README.md` — full documentation (workflow, schema, API reference)
- [x] `entry_segmentation` cascade handler added to `lib/pipeline_runner.py` (re-slices all spans, renumbers 1..N, updates OCR CSV)
- [x] Apply cascade from GUI — "Apply cascade" button saves pending state then runs all pending corrections in a background thread; progress shown in log + status bar
- [ ] Web interface to replace tkinter prototype (Flask/FastAPI; `lib/corrections.py` is already backend-agnostic)
- [ ] VLM re-parse command (`apply_vlm.py`) when VLM stage is added

---

## Stage 04: Review
**Status: 📋 Planned**

- [ ] Visual review queue for stitched cross-segment entries (approve/reject)
  - Integrate with existing review app (`../ottoman-review-app/`)
  - Or standalone lightweight HTML viewer
- [ ] Duplicate ID resolution (port from v1 `review_duplicates.py`)
- [ ] Sequence gap resolution (port from v1 `review_sequence_segmentation.py`)
- [ ] Apply corrections (port from v1 `apply_sequence_operations.py`)
- [ ] `README.md`

---

## Deferred / Investigate later

- **Vol 5 addenda**: entries with catalogue number on right side, slightly
  smaller. Investigate layout after segmentation produces examples.
  May need a new YOLO class or OCR-pattern detection.
  New fields needed: `is_addendum`, `references_catalogue_id`.

- **Other cross-reference patterns**: only BAK. confirmed so far.
  Check after OCR pass whether other shorthand forms appear.

- ~~**Entry YOLO model reuse**~~: entry segmentation replaced by OCR-based
  approach in Stage 02 (`segment_entries.py`). YOLO not used for entries.

---

## Cross-cutting concerns

- [ ] Catalogue ID regex updated everywhere: `\d{1,5}\s*[A-Z]?`
- [ ] Filename convention unchanged from v1 (`pages/` onwards) — v1
  downstream scripts (OCR, parse) reusable with minimal changes
- [ ] HPC SLURM scripts for OCR and parse stages
- [ ] `config/pipeline_config.yaml` — verify paths before each HPC run
  - Note: `tesseract_cmd` and `tessdata_prefix` cleared for Mac; restore for Windows/HPC
