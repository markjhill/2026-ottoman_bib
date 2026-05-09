"""
Apply human corrections and cascade the pipeline changes.

Type 1 — entry_boundary:
  Re-slice entries from the existing column OCR JSON using new y-pixel bounds.
  No Tesseract re-run. Updates entry PNGs, sidecar JSONs, and OCR CSV rows.

Type 2 — column_boundary:
  Re-crop the column from the source page image (applying rotation if set),
  then full cascade: Tesseract → entry segmentation → entry crops → OCR CSV.

Type 3 — entry_segmentation:
  Atomically replace all entries for a column with a human-provided ordered
  list of y-pixel spans.  Re-slices each span from the existing OCR JSON
  (no Tesseract), renumbers 1..N, updates entry PNGs and OCR CSV rows.

All types mark affected entries for LLM re-parse via corrections.db.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import yaml

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

sys.path.insert(0, str(ROOT))


def _load_stage(module_name: str, rel_path: str):
    """Import a pipeline stage module by path (avoids digit-prefix issues)."""
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

from lib.corrections import (
    get_correction, mark_applied, add_correction, DB_PATH
)

log = logging.getLogger(__name__)

PADDING = 5


# ── Coordinate helpers ────────────────────────────────────────────────────────

def col_stem_to_page_stem(col_stem: str) -> str:
    """'V_P005_L_L' → 'V_P005_L'"""
    parts = col_stem.split("_")
    return "_".join(parts[:3])


def col_stem_to_spread_stem(col_stem: str) -> str:
    """'V_P005_L_L' → 'S005'"""
    parts = col_stem.split("_")
    return "S" + parts[1][1:]    # P005 → 005


def _load_config(root: Path) -> dict:
    cfg_path = root / "config" / "pipeline_config.yaml"
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _crop_rotated(img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                  rotation_deg: float) -> np.ndarray:
    """
    Crop region [x1:x2, y1:y2] from img, optionally deskewing by rotation_deg
    degrees around the crop centre before returning.
    """
    h, w = img.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    crop = img[y1c:y2c, x1c:x2c]

    if abs(rotation_deg) < 0.05 or crop.size == 0:
        return crop

    ch, cw = crop.shape[:2]
    cx, cy = cw / 2, ch / 2
    M = cv2.getRotationMatrix2D((cx, cy), rotation_deg, 1.0)
    # Expand canvas so corners are not clipped
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(ch * sin + cw * cos)
    new_h = int(ch * cos + cw * sin)
    M[0, 2] += (new_w - cw) / 2
    M[1, 2] += (new_h - ch) / 2
    return cv2.warpAffine(crop, M, (new_w, new_h),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


# ── Template matching ─────────────────────────────────────────────────────────

def find_bbox_in_parent(child_img: np.ndarray,
                        parent_img: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """
    Find child_img inside parent_img via template matching.
    Returns (x1, y1, x2, y2) in parent-pixel space, or None on failure.
    """
    if child_img is None or parent_img is None:
        return None
    if child_img.shape[0] > parent_img.shape[0] or child_img.shape[1] > parent_img.shape[1]:
        return None

    result = cv2.matchTemplate(parent_img, child_img, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)

    if score < 0.85:
        return None

    x1, y1 = loc
    x2 = x1 + child_img.shape[1]
    y2 = y1 + child_img.shape[0]
    return x1, y1, x2, y2


# ── Type 2: column boundary cascade ──────────────────────────────────────────

def apply_column_correction(correction_id: int, db_path=DB_PATH) -> bool:
    """
    Run the full cascade for a column_boundary correction:
      page crop → Tesseract → segment entries → update OCR CSV → mark applied.

    Returns True on success.
    """
    # Defer heavy imports so the module loads without GPU
    _ocr_mod  = _load_stage("ocr_columns",    "02_ocr/ocr_columns.py")
    _seg_mod  = _load_stage("segment_entries", "02_ocr/segment_entries.py")
    ocr_column     = _ocr_mod.ocr_column
    segment_column = _seg_mod.segment_column
    validate_sequence = _seg_mod.validate_sequence
    crop_entry     = _seg_mod.crop_entry

    corr = get_correction(correction_id, db_path)
    if corr is None:
        log.error(f"Correction {correction_id} not found")
        return False

    payload    = json.loads(corr["payload"])
    col_stem   = corr["col_stem"]
    vol        = corr["vol"]
    cfg        = _load_config(ROOT)
    output_base = ROOT / cfg["output_base_dir"]
    ocr_dir     = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")

    page_stem = col_stem_to_page_stem(col_stem)
    page_path = output_base / str(vol) / "pages" / f"{page_stem}.png"
    if not page_path.exists():
        log.error(f"Page image not found: {page_path}")
        return False

    page_img = cv2.imread(str(page_path))
    if page_img is None:
        log.error(f"Could not read page image: {page_path}")
        return False

    # 1. Crop and deskew
    x1 = payload["x1"]; y1 = payload["y1"]
    x2 = payload["x2"]; y2 = payload["y2"]
    rot = payload.get("rotation_deg", 0.0)
    col_crop = _crop_rotated(page_img, x1, y1, x2, y2, rot)

    if col_crop.size == 0:
        log.error(f"Empty crop for {col_stem}")
        return False

    # 2. Save new column image
    col_img_path = output_base / str(vol) / "columns" / f"{col_stem}.png"
    cv2.imwrite(str(col_img_path), col_crop)
    log.info(f"  Saved corrected column: {col_img_path.name}")

    # 3. Re-run Tesseract
    ocr_result = ocr_column(col_img_path)
    if ocr_result is None:
        log.error(f"Tesseract failed for {col_stem}")
        return False

    ocr_json_path = ocr_dir / str(vol) / f"{col_stem}.json"
    ocr_json_path.write_text(
        json.dumps(ocr_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info(f"  Saved OCR JSON: {ocr_json_path.name}")

    # 4. Re-segment entries
    split_ratio = cfg.get("entry_split_ratio", 1.5)
    new_entries = segment_column(ocr_result, split_ratio)
    validate_sequence(new_entries)

    entries_dir = output_base / str(vol) / "entries"
    review_dir  = output_base / "review" / "stitched" / str(vol)
    col_images  = {col_stem: col_crop}

    # Remove old entry files for this column
    for old_f in entries_dir.glob(f"{col_stem}_E_*.png"):
        old_f.unlink(missing_ok=True)
    for old_f in entries_dir.glob(f"{col_stem}_E_*.json"):
        old_f.unlink(missing_ok=True)

    # Crop new entries
    for i, entry in enumerate(new_entries, 1):
        crop_entry(entry, col_images, entries_dir, i, review_dir, dry_run=False)

    # 5. Update OCR CSV
    _update_ocr_csv(vol, col_stem, new_entries, output_base, cfg)
    log.info(f"  Updated OCR CSV for vol {vol}")

    mark_applied(correction_id, db_path)
    log.info(f"  Correction {correction_id} applied.")
    return True


# ── Type 1: entry boundary re-slice ──────────────────────────────────────────

def apply_entry_correction(correction_id: int, db_path=DB_PATH) -> bool:
    """
    Re-slice a single entry using new y-pixel bounds from the existing OCR JSON.
    No Tesseract re-run. Updates the entry PNG, sidecar, and OCR CSV row.

    Returns True on success.
    """
    _seg_mod  = _load_stage("segment_entries", "02_ocr/segment_entries.py")
    Line       = _seg_mod.Line
    Entry      = _seg_mod.Entry
    crop_entry = _seg_mod.crop_entry

    corr = get_correction(correction_id, db_path)
    if corr is None:
        log.error(f"Correction {correction_id} not found")
        return False

    payload    = json.loads(corr["payload"])
    col_stem   = corr["col_stem"]
    vol        = corr["vol"]
    entry_num  = payload["entry_num"]
    new_y1     = payload["new_y1_px"]
    new_y2     = payload["new_y2_px"]

    cfg        = _load_config(ROOT)
    output_base = ROOT / cfg["output_base_dir"]
    ocr_dir     = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")

    # Load column OCR JSON
    ocr_json_path = ocr_dir / str(vol) / f"{col_stem}.json"
    if not ocr_json_path.exists():
        log.error(f"OCR JSON not found: {ocr_json_path}")
        return False

    with open(ocr_json_path, encoding="utf-8") as f:
        col_data = json.load(f)

    # Filter lines within the new y range
    all_lines = col_data.get("lines", [])
    entry_lines = [
        Line(l["bbox"], l["text"], l.get("words", []))
        for l in all_lines
        if l["bbox"][1] >= new_y1 and l["bbox"][3] <= new_y2
    ]

    if not entry_lines:
        log.error(f"No OCR lines found in y-range [{new_y1}, {new_y2}] for {col_stem}")
        return False

    # Build minimal Entry object
    entry = Entry(col_stem=col_stem, lines=entry_lines)

    # Load column image
    col_img_path = output_base / str(vol) / "columns" / f"{col_stem}.png"
    col_img = cv2.imread(str(col_img_path))
    if col_img is None:
        log.error(f"Could not read column image: {col_img_path}")
        return False

    entries_dir = output_base / str(vol) / "entries"
    review_dir  = output_base / "review" / "stitched" / str(vol)
    col_images  = {col_stem: col_img}

    # Remove old entry files
    old_png  = entries_dir / f"{col_stem}_E_{entry_num:05d}.png"
    old_json = entries_dir / f"{col_stem}_E_{entry_num:05d}.json"
    old_png.unlink(missing_ok=True)
    old_json.unlink(missing_ok=True)

    # Crop and save
    crop_entry(entry, col_images, entries_dir, entry_num, review_dir, dry_run=False)

    # Update OCR CSV row
    csv_path = output_base / f"ocr_vol{vol}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        mask = (df["col_stem"] == col_stem) & (df["entry_num"] == entry_num)
        if mask.any():
            df.loc[mask, "y1"]       = new_y1
            df.loc[mask, "y2"]       = new_y2
            df.loc[mask, "ocr_text"] = " ".join(l.text for l in entry_lines)
            df.loc[mask, "ocr_length"] = sum(len(l.text) for l in entry_lines)
            df.loc[mask, "line_count"] = len(entry_lines)
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    mark_applied(correction_id, db_path)
    log.info(f"  Correction {correction_id} (entry_boundary) applied.")
    return True


# ── Type 3: entry segmentation replacement ───────────────────────────────────

def apply_entry_segmentation_correction(correction_id: int, db_path=DB_PATH) -> bool:
    """
    Atomically replace all entries for a column using a human-supplied y-span list.

    Payload: {"entries": [{"y1_px": int, "y2_px": int}, ...]}

    For each span:
      - filters OCR lines whose centres fall within [y1_px, y2_px]
      - builds an Entry, crops the image, saves PNG + sidecar
    Entries with no matching OCR lines are still cropped (blank text).
    Renumbers everything 1..N, then updates the OCR CSV.

    Returns True on success.
    """
    _seg_mod          = _load_stage("segment_entries", "02_ocr/segment_entries.py")
    Line              = _seg_mod.Line
    Entry             = _seg_mod.Entry
    stem_to_location  = _seg_mod.stem_to_location
    PADDING           = getattr(_seg_mod, "PADDING", 5)

    corr = get_correction(correction_id, db_path)
    if corr is None:
        log.error(f"Correction {correction_id} not found")
        return False

    payload  = json.loads(corr["payload"])
    col_stem = corr["col_stem"]
    vol      = corr["vol"]
    spans    = payload.get("entries", [])   # [{"y1_px": ..., "y2_px": ...}, ...]

    if not spans:
        log.error(f"entry_segmentation payload has no entries for {col_stem}")
        return False

    cfg         = _load_config(ROOT)
    output_base = ROOT / cfg["output_base_dir"]
    ocr_dir     = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")

    # Load column OCR JSON
    ocr_json_path = ocr_dir / str(vol) / f"{col_stem}.json"
    if not ocr_json_path.exists():
        log.error(f"OCR JSON not found: {ocr_json_path}")
        return False

    with open(ocr_json_path, encoding="utf-8") as f:
        col_data = json.load(f)

    all_lines = [
        Line(l["bbox"], l["text"], l.get("words", []))
        for l in col_data.get("lines", [])
    ]

    # Load column image
    col_img_path = output_base / str(vol) / "columns" / f"{col_stem}.png"
    col_img = cv2.imread(str(col_img_path))
    if col_img is None:
        log.error(f"Could not read column image: {col_img_path}")
        return False

    col_h = col_img.shape[0]
    entries_dir = output_base / str(vol) / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)

    # Delete all existing entry files for this column
    for old_f in entries_dir.glob(f"{col_stem}_E_*.png"):
        old_f.unlink(missing_ok=True)
    for old_f in entries_dir.glob(f"{col_stem}_E_*.json"):
        old_f.unlink(missing_ok=True)

    # Build entries and write PNGs/sidecars using the user-specified span bounds.
    # crop_entry uses line-derived y1/y2 which ignores whitespace the user
    # intentionally included — so we crop directly here.
    loc      = stem_to_location(col_stem)
    new_rows = []

    for i, span in enumerate(spans, 1):
        y1_px = int(span["y1_px"])
        y2_px = int(span["y2_px"])

        # Support both new-style "continuations" list and legacy "col_stem_2" field
        continuations: list[dict] = span.get("continuations", [])
        if not continuations and span.get("col_stem_2"):
            continuations = [{
                "col_stem": span["col_stem_2"],
                "y1_px":    int(span.get("y1_2_px", 0)),
                "y2_px":    int(span.get("y2_2_px", 0)),
            }]
        is_stitched = bool(continuations)

        # Assign OCR lines whose vertical centre falls within this span
        entry_lines = [
            l for l in all_lines
            if y1_px <= (l.bbox[1] + l.bbox[3]) / 2 <= y2_px
        ]
        entry = Entry(col_stem=col_stem, lines=entry_lines)

        # Crop PNG: primary segment first, then each continuation stacked below
        crop_y1 = max(0,     y1_px - PADDING)
        crop_y2 = min(col_h, y2_px + PADDING)
        crop    = col_img[crop_y1:crop_y2, :]

        all_cont_lines: list = []
        sidecar_continuations: list = []

        for cont in continuations:
            cs2    = cont["col_stem"]
            y1_c   = int(cont["y1_px"])
            y2_c   = int(cont["y2_px"])
            lines_c: list = []
            ocr_j2 = ocr_dir / str(vol) / f"{cs2}.json"
            if ocr_j2.exists():
                with open(ocr_j2, encoding="utf-8") as fj:
                    cd2 = json.load(fj)
                raw2 = [Line(l["bbox"], l["text"], l.get("words", []))
                        for l in cd2.get("lines", [])]
                lines_c = [l for l in raw2
                           if y1_c <= (l.bbox[1] + l.bbox[3]) / 2 <= y2_c]
            all_cont_lines.extend(lines_c)
            sidecar_continuations.append({
                "col_stem": cs2,
                "y1_px": y1_c, "y2_px": y2_c,
                "lines": [{"bbox": l.bbox, "text": l.text} for l in lines_c],
            })

            col_img_c = cv2.imread(
                str(output_base / str(vol) / "columns" / f"{cs2}.png")
            )
            if col_img_c is not None:
                ch_c = col_img_c.shape[0]
                c_y1 = max(0,    y1_c - PADDING)
                c_y2 = min(ch_c, y2_c + PADDING)
                crop_c = col_img_c[c_y1:c_y2, :]
                w = max(crop.shape[1], crop_c.shape[1])
                if crop.shape[1] < w:
                    crop   = cv2.copyMakeBorder(crop,   0, 0, 0, w - crop.shape[1],
                                                cv2.BORDER_CONSTANT, value=255)
                if crop_c.shape[1] < w:
                    crop_c = cv2.copyMakeBorder(crop_c, 0, 0, 0, w - crop_c.shape[1],
                                                cv2.BORDER_CONSTANT, value=255)
                crop = np.vstack([crop, crop_c])

        fname = f"{col_stem}_E_{i:05d}.png"
        cv2.imwrite(str(entries_dir / fname), crop)

        # Sidecar JSON
        sidecar = {
            "col_stem":       col_stem,
            "entry_type":     entry.entry_type,
            "catalogue_id":   entry.catalogue_id,
            "lines":          [{"bbox": l.bbox, "text": l.text} for l in entry_lines],
            "continuations":  sidecar_continuations,
            # Legacy fields (first continuation for back-compat readers)
            "col_stem_2":     continuations[0]["col_stem"] if continuations else "",
            "lines_2":        [{"bbox": l.bbox, "text": l.text}
                               for l in (all_cont_lines[:len(
                                   sidecar_continuations[0]["lines"])]
                                   if sidecar_continuations else [])],
        }
        (entries_dir / fname.replace(".png", ".json")).write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # CSV row
        all_lines_combined = entry_lines + all_cont_lines
        ocr_text  = " ".join(l.text for l in all_lines_combined)
        first_cont = continuations[0] if continuations else {}
        new_rows.append({
            "filename":           fname,
            "volume":             vol,
            "page_num":           loc.get("page_num"),
            "page_side":          loc.get("page_side"),
            "column":             loc.get("column"),
            "col_stem":           col_stem,
            "entry_num":          i,
            "y1":                 y1_px,
            "y2":                 y2_px,
            "col_stem_2":         first_cont.get("col_stem", ""),
            "y1_2":               first_cont.get("y1_px", 0),
            "y2_2":               first_cont.get("y2_px", 0),
            "ocr_text":           ocr_text,
            "ocr_length":         len(ocr_text),
            "line_count":         len(all_lines_combined),
            "catalogue_id":       entry.catalogue_id,
            "entry_type":         "stitched" if is_stitched else entry.entry_type,
            "confidence":         entry.confidence,
            "sequence_flag":      entry.sequence_flag,
            "is_stitched":        is_stitched,
            "source_col_2":       first_cont.get("col_stem", ""),
            "is_cross_reference": entry.entry_type == "cross_ref",
        })

    # Update OCR CSV
    csv_path = output_base / f"ocr_vol{vol}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        df = df[df["col_stem"] != col_stem]
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df.sort_values(["page_num", "page_side", "column", "entry_num"],
                       inplace=True, ignore_index=True)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    log.info(f"  Updated OCR CSV for vol {vol} ({len(spans)} entries)")

    mark_applied(correction_id, db_path)
    log.info(f"  Correction {correction_id} (entry_segmentation) applied.")
    return True


# ── OCR CSV update helper ─────────────────────────────────────────────────────

def _update_ocr_csv(vol: int, col_stem: str, entries: list, output_base: Path, cfg: dict):
    """Replace OCR CSV rows for col_stem with newly segmented entries."""
    _seg_mod = _load_stage("segment_entries", "02_ocr/segment_entries.py")
    stem_to_location = _seg_mod.stem_to_location

    csv_path = output_base / f"ocr_vol{vol}.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = df[df["col_stem"] != col_stem]   # drop old rows

    loc = stem_to_location(col_stem)
    new_rows = []
    for i, entry in enumerate(entries, 1):
        fname = f"{col_stem}_E_{i:05d}.png"
        new_rows.append({
            "filename":           fname,
            "volume":             vol,
            "page_num":           loc.get("page_num"),
            "page_side":          loc.get("page_side"),
            "column":             loc.get("column"),
            "col_stem":           col_stem,
            "entry_num":          i,
            "y1":                 entry.y1,
            "y2":                 entry.y2,
            "col_stem_2":         entry.col_stem_2,
            "y1_2":               entry.y1_2,
            "y2_2":               entry.y2_2,
            "ocr_text":           entry.text,
            "ocr_length":         len(entry.text),
            "line_count":         len(entry.lines) + len(entry.lines_2),
            "catalogue_id":       entry.catalogue_id,
            "entry_type":         entry.entry_type,
            "confidence":         entry.confidence,
            "sequence_flag":      entry.sequence_flag,
            "is_stitched":        entry.entry_type == "stitched",
            "source_col_2":       entry.col_stem_2,
            "is_cross_reference": entry.entry_type == "cross_ref",
        })

    new_df = pd.DataFrame(new_rows)
    df = pd.concat([df, new_df], ignore_index=True)
    df.sort_values(["page_num", "page_side", "column", "entry_num"],
                   inplace=True, ignore_index=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")


# ── Dispatch ──────────────────────────────────────────────────────────────────

def apply_correction(correction_id: int, db_path=DB_PATH) -> bool:
    """Dispatch to the right handler based on correction_type."""
    corr = get_correction(correction_id, db_path)
    if corr is None:
        log.error(f"Correction {correction_id} not found")
        return False
    ctype = corr["correction_type"]
    if ctype == "column_boundary":
        return apply_column_correction(correction_id, db_path)
    if ctype == "entry_boundary":
        return apply_entry_correction(correction_id, db_path)
    if ctype == "entry_segmentation":
        return apply_entry_segmentation_correction(correction_id, db_path)
    log.error(f"Unknown correction_type: {ctype}")
    return False
