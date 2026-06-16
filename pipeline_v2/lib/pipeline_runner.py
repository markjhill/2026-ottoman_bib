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
    get_correction, mark_applied, add_correction, list_corrections, DB_PATH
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

    # 2. Save new column image — read old one first so we can compute the
    #    y-shift needed for the OCR-coordinate fallback below.
    col_img_path = output_base / str(vol) / "columns" / f"{col_stem}.png"
    old_col_img  = cv2.imread(str(col_img_path))
    old_y1_page  = y1  # will be refined below if we can locate the old column
    if old_col_img is not None:
        ph, pw = page_img.shape[:2]
        old_gray  = cv2.cvtColor(old_col_img, cv2.COLOR_BGR2GRAY) \
                    if old_col_img.ndim == 3 else old_col_img
        page_gray = cv2.cvtColor(page_img,    cv2.COLOR_BGR2GRAY) \
                    if page_img.ndim    == 3 else page_img
        band = old_gray[:min(200, old_gray.shape[0]), :]
        if band.shape[0] > 0 and band.shape[1] <= pw and band.shape[0] <= ph:
            res = cv2.matchTemplate(page_gray.astype(np.float32),
                                    band.astype(np.float32),
                                    cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score >= 0.7:
                old_y1_page = int(loc[1])

    cv2.imwrite(str(col_img_path), col_crop)
    log.info(f"  Saved corrected column: {col_img_path.name}")

    # 3. Re-run Tesseract; fall back to coordinate-shifting the existing OCR
    #    JSON when Tesseract is unavailable (e.g. not installed in this env).
    #    TesseractNotFoundError is an EnvironmentError (not TesseractError), so
    #    we catch Exception broadly and treat any failure as "unavailable".
    ocr_json_path = ocr_dir / str(vol) / f"{col_stem}.json"
    try:
        ocr_result = ocr_column(col_img_path)
    except Exception as tess_exc:
        log.warning(f"  Tesseract unavailable ({tess_exc}); using OCR coordinate fallback")
        ocr_result = None
    if ocr_result is None:
        if not ocr_json_path.exists():
            log.error(f"Tesseract unavailable and no existing OCR JSON for {col_stem}")
            return False
        with open(ocr_json_path, encoding="utf-8") as f:
            ocr_result = json.load(f)
        dy = old_y1_page - y1   # pixels added at the top of the column
        if dy != 0:
            for line in ocr_result.get("lines", []):
                b = line["bbox"]
                line["bbox"] = [b[0], b[1] + dy, b[2], b[3] + dy]
                for w in line.get("words", []):
                    wb = w["bbox"]
                    w["bbox"] = [wb[0], wb[1] + dy, wb[2], wb[3] + dy]
        ocr_result["height"] = col_crop.shape[0]
        log.info(f"  Tesseract unavailable — shifted OCR coords by dy={dy}px for {col_stem}")
    else:
        log.info(f"  Saved OCR JSON: {ocr_json_path.name}")

    ocr_json_path.write_text(
        json.dumps(ocr_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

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

    # 6. Scrub stale rows from parse-review CSV
    _scrub_parsed_corrected_csv(vol, [col_stem], output_base)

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


# ── Reading-order sort key ────────────────────────────────────────────────────

def _col_order_key(col_stem: str) -> tuple:
    """
    Return a sort key that orders column stems left-to-right across a spread.

    Stem format: V_P{page_num}_{page_side}_{col_side}
      page_side: L = left half of spread, R = right half
      col_side:  L = left column on that page, R = right column

    Left-to-right order: left page before right page, left column before right.
    """
    parts = col_stem.split("_")
    try:
        page_num = int(parts[1][1:])     # "P021" → 21
    except (IndexError, ValueError):
        page_num = 0
    page_side = parts[2] if len(parts) > 2 else "L"
    col_side  = parts[3] if len(parts) > 3 else "L"
    return (page_num,
            0 if page_side == "L" else 1,
            0 if col_side  == "L" else 1)


# ── Auto-extend helpers ───────────────────────────────────────────────────────

def _auto_extend_page_if_needed(page_stem: str, extra_top: int, extra_bottom: int,
                                 vol: int, output_base: Path,
                                 cfg: dict) -> tuple[Optional[np.ndarray], int]:
    """
    Re-crop the page PNG from the spread to add extra_top/extra_bottom pixels.
    Returns (new_page_img, dy) where dy = pixels added at the top (old content
    now sits at y+dy in the new image).  Returns (None, 0) on failure.
    """
    if extra_top <= 0 and extra_bottom <= 0:
        img = cv2.imread(str(output_base / str(vol) / "pages" / f"{page_stem}.png"))
        return img, 0

    spread_stem = col_stem_to_spread_stem(page_stem)
    spread_path = output_base / str(vol) / "spreads" / f"{spread_stem}.png"
    page_path   = output_base / str(vol) / "pages"   / f"{page_stem}.png"

    spread_img = cv2.imread(str(spread_path))
    page_img   = cv2.imread(str(page_path))
    if spread_img is None or page_img is None:
        log.error(f"  Cannot extend page {page_stem}: spread or page unreadable")
        return None, 0

    sh, sw = spread_img.shape[:2]
    ph, pw = page_img.shape[:2]

    spread_gray = cv2.cvtColor(spread_img, cv2.COLOR_BGR2GRAY) if spread_img.ndim == 3 else spread_img
    page_gray   = cv2.cvtColor(page_img,   cv2.COLOR_BGR2GRAY) if page_img.ndim   == 3 else page_img

    band_h = min(120, ph)
    band   = page_gray[:band_h, :]
    px1_s, py1_s = 0, 0
    if band.shape[0] <= sh and band.shape[1] <= sw:
        res = cv2.matchTemplate(spread_gray.astype(np.float32),
                                band.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score >= 0.60:
            px1_s, py1_s = int(loc[0]), int(loc[1])
        else:
            log.warning(f"  matchTemplate score {score:.2f} too low to find page in spread; cannot extend page")
            return page_img, 0

    py2_s = py1_s + ph
    new_py1_s = max(0,  py1_s - extra_top)
    new_py2_s = min(sh, py2_s + extra_bottom)
    dy = py1_s - new_py1_s   # pixels added at the top

    new_page_img = spread_img[new_py1_s:new_py2_s, px1_s:px1_s + pw]
    if new_page_img.size == 0:
        return page_img, 0

    if not cv2.imwrite(str(page_path), new_page_img):
        log.error(f"  cv2.imwrite failed for auto-extended page: {page_path}")
        return page_img, 0

    log.info(f"  Auto-extended page {page_stem}: +{dy}px top, +{new_py2_s - py2_s}px bottom")

    # Invalidate bbox cache for this page and its columns
    cache_path = ROOT / "data" / "bbox_cache" / f"vol_{vol}.json"
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            sc = cache.get(spread_stem, {})
            sc.get("pages", {}).pop(page_stem, None)
            for k in [k for k in sc.get("columns", {}) if k.startswith(page_stem + "_")]:
                sc["columns"].pop(k, None)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    return new_page_img, dy


def _auto_extend_column_if_needed(col_stem: str, span_min_y: int, span_max_y: int,
                                   vol: int, output_base: Path, ocr_dir: Path,
                                   cfg: dict) -> tuple[Optional[np.ndarray], int]:
    """
    Ensure the column PNG covers [span_min_y, span_max_y].  If it does not,
    re-crop from the page (extending the page from the spread first if the page
    itself is too small).

    Returns (col_img, dy) where dy = pixels added at the top of the column
    (callers must add dy to all span y-coords).  Returns (None, 0) on failure.
    """
    col_img_path = output_base / str(vol) / "columns" / f"{col_stem}.png"
    col_img      = cv2.imread(str(col_img_path))
    if col_img is None:
        log.error(f"  Cannot read column image: {col_img_path}")
        return None, 0

    col_h, col_w = col_img.shape[:2]
    extra_top    = max(0, -span_min_y)
    extra_bottom = max(0, span_max_y - col_h)

    if extra_top == 0 and extra_bottom == 0:
        return col_img, 0   # already fits; nothing to do

    log.info(f"  Spans exceed column bounds for {col_stem}: "
             f"need +{extra_top}px top, +{extra_bottom}px bottom")

    page_stem = col_stem_to_page_stem(col_stem)
    page_path = output_base / str(vol) / "pages" / f"{page_stem}.png"
    page_img  = cv2.imread(str(page_path))
    if page_img is None:
        log.error(f"  Cannot read page image: {page_path}")
        return col_img, 0

    ph, pw = page_img.shape[:2]

    # Locate column top-band in page via template matching
    col_gray  = cv2.cvtColor(col_img,  cv2.COLOR_BGR2GRAY) if col_img.ndim  == 3 else col_img
    page_gray = cv2.cvtColor(page_img, cv2.COLOR_BGR2GRAY) if page_img.ndim == 3 else page_img
    band_h = min(120, col_h)
    band   = col_gray[:band_h, :]
    cx1_p, cy1_p = 0, 0
    if band.shape[0] <= ph and band.shape[1] <= pw:
        res = cv2.matchTemplate(page_gray.astype(np.float32),
                                band.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score >= 0.60:
            cx1_p, cy1_p = int(loc[0]), int(loc[1])
        else:
            log.warning(f"  matchTemplate score {score:.2f} too low to find column in page; cannot auto-extend")
            return col_img, 0

    cy2_p = cy1_p + col_h
    new_cy1_p = cy1_p - extra_top
    new_cy2_p = cy2_p + extra_bottom

    # If the needed crop exceeds the current page, extend the page first
    page_dy = 0
    if new_cy1_p < 0 or new_cy2_p > ph:
        page_extra_top    = max(0, -new_cy1_p)
        page_extra_bottom = max(0, new_cy2_p - ph)
        page_img, page_dy = _auto_extend_page_if_needed(
            page_stem, page_extra_top, page_extra_bottom, vol, output_base, cfg)
        if page_img is None:
            return col_img, 0
        new_cy1_p += page_dy
        new_cy2_p += page_dy
        ph = page_img.shape[0]

    # Re-crop column from the (possibly extended) page
    crop_y1 = max(0, new_cy1_p)
    crop_y2 = min(ph, new_cy2_p)
    new_col  = page_img[crop_y1:crop_y2, cx1_p:cx1_p + col_w]
    if new_col.size == 0:
        log.warning(f"  Empty auto-extended crop for {col_stem}")
        return col_img, 0

    dy = (cy1_p + page_dy) - crop_y1   # old content is now dy pixels further down

    if not cv2.imwrite(str(col_img_path), new_col):
        log.error(f"  cv2.imwrite failed for auto-extended column: {col_img_path}")
        return col_img, 0

    log.info(f"  Auto-extended column {col_stem}: +{dy}px top shift, new height={new_col.shape[0]}")

    # Shift OCR JSON y-coords to match the new column origin
    ocr_json_path = ocr_dir / str(vol) / f"{col_stem}.json"
    if ocr_json_path.exists() and dy != 0:
        try:
            with open(ocr_json_path, encoding="utf-8") as f:
                ocr_data = json.load(f)
            for line in ocr_data.get("lines", []):
                b = line["bbox"]
                line["bbox"] = [b[0], b[1] + dy, b[2], b[3] + dy]
                for w in line.get("words", []):
                    wb = w["bbox"]
                    w["bbox"] = [wb[0], wb[1] + dy, wb[2], wb[3] + dy]
            ocr_data["height"] = new_col.shape[0]
            ocr_json_path.write_text(
                json.dumps(ocr_data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            log.warning(f"  Could not update OCR JSON for {col_stem}: {e}")

    # Invalidate column from bbox cache
    spread_stem = col_stem_to_spread_stem(col_stem)
    cache_path  = ROOT / "data" / "bbox_cache" / f"vol_{vol}.json"
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            cache.get(spread_stem, {}).get("columns", {}).pop(col_stem, None)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    return new_col, dy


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
        log.warning(f"entry_segmentation payload has no entries for {col_stem}; skipping as no-op")
        mark_applied(correction_id, db_path)
        return True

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

    # Load column image, auto-extending it (and the parent page if necessary)
    # when any span falls outside the current column bounds.
    col_img_path = output_base / str(vol) / "columns" / f"{col_stem}.png"
    span_min_y = min(s["y1_px"] for s in spans)
    span_max_y = max(s["y2_px"] for s in spans)
    col_img, ext_dy = _auto_extend_column_if_needed(
        col_stem, span_min_y, span_max_y, vol, output_base, ocr_dir, cfg)
    if col_img is None:
        log.error(f"Could not read or extend column image: {col_img_path}")
        return False

    # If the column was extended upward, shift all span y-coords to match
    if ext_dy != 0:
        spans = [
            {**span,
             "y1_px": span["y1_px"] + ext_dy,
             "y2_px": span["y2_px"] + ext_dy}
            for span in spans
        ]
        # Reload OCR lines from the updated JSON (coords were shifted in-place)
        if ocr_json_path.exists():
            with open(ocr_json_path, encoding="utf-8") as f:
                col_data = json.load(f)
            all_lines = [
                Line(l["bbox"], l["text"], l.get("words", []))
                for l in col_data.get("lines", [])
            ]

    col_h = col_img.shape[0]
    entries_dir = output_base / str(vol) / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)

    # ── Snapshot old entry positions BEFORE we touch anything ────────────────
    # We'll use these to remap VLM parse data (in parsed_corrected_vol{n}.csv)
    # to their new filenames rather than discarding all parse work.
    # Format: [(old_entry_num, y1_px, y2_px), ...]
    old_entry_positions: list[tuple[int, float, float]] = []
    _ocr_csv_path = output_base / f"ocr_vol{vol}.csv"
    if _ocr_csv_path.exists():
        try:
            _ocr_df_snap = pd.read_csv(_ocr_csv_path, encoding="utf-8-sig")
            _col_rows = _ocr_df_snap[_ocr_df_snap["col_stem"] == col_stem]
            for _, _r in _col_rows.iterrows():
                try:
                    old_entry_positions.append((
                        int(_r["entry_num"]),
                        float(_r["y1"]),
                        float(_r["y2"]),
                    ))
                except (KeyError, ValueError):
                    pass
        except Exception as _exc:
            log.warning(f"  Could not snapshot old OCR positions for remap: {_exc}")

    # Adjust old positions to match the extended-column coordinate space
    if ext_dy != 0 and old_entry_positions:
        old_entry_positions = [
            (num, y1 + ext_dy, y2 + ext_dy)
            for num, y1, y2 in old_entry_positions
        ]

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

        # Collect all segments (primary + continuations), sort left-to-right,
        # then stack so the VLM sees them in correct reading order.
        crop_y1 = max(0,     y1_px - PADDING)
        crop_y2 = min(col_h, y2_px + PADDING)

        # Each item: (col_stem, crop_array, lines_list)
        seg_items: list[tuple[str, np.ndarray, list]] = [
            (col_stem, col_img[crop_y1:crop_y2, :], entry_lines)
        ]

        all_cont_lines: list = []
        sidecar_continuations: list = []

        for cont in continuations:
            cs2  = cont["col_stem"]
            y1_c = int(cont["y1_px"])
            y2_c = int(cont["y2_px"])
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
            cont_crop: np.ndarray = np.zeros((0, 0, 3), dtype=np.uint8)
            if col_img_c is not None:
                ch_c = col_img_c.shape[0]
                c_y1 = max(0,    y1_c - PADDING)
                c_y2 = min(ch_c, y2_c + PADDING)
                cont_crop = col_img_c[c_y1:c_y2, :]
            seg_items.append((cs2, cont_crop, lines_c))

        # Sort segments left-to-right so the PNG reads naturally top→bottom
        seg_items.sort(key=lambda s: _col_order_key(s[0]))

        # Vstack valid crops, equalising widths with white padding
        valid_crops = [cr for _, cr, _ in seg_items if cr.size > 0]
        if valid_crops:
            max_w = max(cr.shape[1] for cr in valid_crops)
            padded = []
            for cr in valid_crops:
                if cr.shape[1] < max_w:
                    cr = cv2.copyMakeBorder(cr, 0, 0, 0, max_w - cr.shape[1],
                                            cv2.BORDER_CONSTANT, value=255)
                padded.append(cr)
            crop = np.vstack(padded)
        else:
            crop = col_img[crop_y1:crop_y2, :]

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

    # ── Build old→new filename rename map via y-centre containment ───────────
    # For each old entry, find which new span (if any) its vertical centre
    # falls inside.  Entries whose centre lies in a new span keep their VLM
    # parse data; entries that were merged away or deleted are dropped.
    rename_map: dict[str, str] = {}
    for old_num, old_y1, old_y2 in old_entry_positions:
        old_center = (old_y1 + old_y2) / 2.0
        for new_i, span in enumerate(spans, 1):
            if span["y1_px"] <= old_center <= span["y2_px"]:
                old_img = f"{col_stem}_E_{old_num:05d}.png"
                new_img = f"{col_stem}_E_{new_i:05d}.png"
                if old_img != new_img:
                    rename_map[old_img] = new_img
                # else: same filename → no rename needed; neither add nor drop
                break
        # If no new span claimed this old entry, it was deleted/merged — it will
        # be dropped from the parsed CSV (not added to rename_map).

    log.info(
        f"  Parse-CSV remap: {len(rename_map)} rename(s) for {col_stem} "
        f"({len(old_entry_positions)} old → {len(spans)} new entries)"
    )

    # Remap/scrub the parse-review CSV.  Continuation-stem rows are always
    # scrubbed (they're fully rebuilt as part of the primary entry's new PNG).
    cont_stems = list({
        c["col_stem"]
        for span in spans
        for c in span.get("continuations", [])
        if c.get("col_stem")
    })
    if not cont_stems and any(s.get("col_stem_2") for s in spans):
        cont_stems = list({s["col_stem_2"] for s in spans if s.get("col_stem_2")})
    _remap_parsed_corrected_csv(
        vol, col_stem, rename_map, old_entry_positions, cont_stems, output_base
    )

    mark_applied(correction_id, db_path)
    log.info(f"  Correction {correction_id} (entry_segmentation) applied.")
    return True


# ── Parsed-corrected CSV cleanup ─────────────────────────────────────────────

def _scrub_parsed_corrected_csv(vol: int, col_stems: list[str], output_base: Path) -> None:
    """
    Remove stale rows from parsed_corrected_vol{n}.csv for the given column stems.

    When a segmentation or boundary correction replaces all entries for a column,
    the parsed_corrected CSV (written by the parse-review pane) still holds rows
    referencing the *old* entry filenames.  Those filenames either no longer exist
    on disk or now point to completely different entries, so they must be purged.

    Rows whose entry_img starts with ``{col_stem}_E_`` are dropped for every
    stem in col_stems.
    """
    if not col_stems:
        return

    # Try both possible locations for the corrected CSV — cascade_ops.py writes
    # to ROOT/"output" hardcoded; pipeline configs may use a different output_base.
    candidates = [
        output_base / f"parsed_corrected_vol{vol}.csv",
        ROOT / "output" / f"parsed_corrected_vol{vol}.csv",
    ]
    # Deduplicate (they may resolve to the same resolved path)
    seen: set[str] = set()
    csv_paths = []
    for p in candidates:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            csv_paths.append(p)

    prefixes = tuple(f"{cs}_E_" for cs in col_stems)

    for csv_path in csv_paths:
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
            if "entry_img" not in df.columns:
                continue
            mask = df["entry_img"].str.startswith(prefixes, na=False)
            if not mask.any():
                continue
            n_dropped = int(mask.sum())
            df = df[~mask]
            tmp = csv_path.with_suffix(".tmp")
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(csv_path)
            log.info(f"  Scrubbed {n_dropped} stale row(s) from {csv_path.name} "
                     f"for: {', '.join(col_stems)}")
        except Exception as exc:
            log.warning(f"  Could not scrub {csv_path.name}: {exc}")


def _remap_parsed_corrected_csv(
    vol: int,
    col_stem: str,
    rename_map: dict[str, str],
    old_entry_positions: list[tuple[int, float, float]],
    cont_stems: list[str],
    output_base: Path,
) -> None:
    """
    Update parsed_corrected_vol{n}.csv after an entry-segmentation correction.

    Instead of blindly deleting all parse data for a column (as _scrub does),
    this preserves VLM parse rows by remapping their ``entry_img`` values to
    the new filenames wherever an old entry's y-centre fell inside a new span.

    Decision for each primary-col_stem row:
      - img in rename_map           → update entry_img to the new filename
      - img NOT in rename_map AND
        the PNG still exists on disk → entry number is unchanged; keep row
      - img NOT in rename_map AND
        PNG is gone                  → entry was deleted/merged; drop row
    Continuation-stem rows are always dropped (they're rebuilt into the
    primary entry's new PNG).
    """
    entries_dir    = output_base / str(vol) / "entries"
    primary_prefix = f"{col_stem}_E_"
    cont_prefixes  = tuple(f"{cs}_E_" for cs in cont_stems) if cont_stems else ()

    candidates = [
        output_base / f"parsed_corrected_vol{vol}.csv",
        ROOT / "output" / f"parsed_corrected_vol{vol}.csv",
    ]
    seen: set[str] = set()
    csv_paths = []
    for p in candidates:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            csv_paths.append(p)

    for csv_path in csv_paths:
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
            if "entry_img" not in df.columns:
                continue

            drop_indices: list[int] = []
            n_renamed = 0

            for idx in df.index:
                img = str(df.at[idx, "entry_img"])

                if img.startswith(primary_prefix):
                    if img in rename_map:
                        # Old entry matched a new span with a different number
                        df.at[idx, "entry_img"] = rename_map[img]
                        n_renamed += 1
                    elif not (entries_dir / img).exists():
                        # Old entry was deleted or merged — PNG is gone
                        drop_indices.append(idx)
                    # else: entry number unchanged, PNG still on disk → keep row

                elif cont_prefixes and img.startswith(cont_prefixes):
                    # Continuation segments are rebuilt into the primary PNG
                    drop_indices.append(idx)

            if drop_indices:
                df = df.drop(index=drop_indices)

            tmp = csv_path.with_suffix(".tmp")
            df.reset_index(drop=True).to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(csv_path)
            log.info(
                f"  Parse-CSV remap for {csv_path.name}: "
                f"{n_renamed} renamed, {len(drop_indices)} dropped ({col_stem})"
            )
        except Exception as exc:
            log.warning(f"  Could not remap {csv_path.name}: {exc}")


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


# ── Type 4: page boundary re-crop ────────────────────────────────────────────

def apply_page_correction(correction_id: int, db_path=DB_PATH) -> bool:
    """
    Re-crop a page from the spread using new user-drawn bounds, then rebuild
    every column that belongs to that page: extend each column to y=0 (the
    new page top), shift OCR JSON coordinates accordingly, re-segment entries,
    and update the OCR CSV.

    Payload: {"x1": int, "y1": int, "x2": int, "y2": int}  (spread-pixel space)
    The correction's col_stem field holds the page_stem (e.g. "V_P014_L").
    """
    _ocr_mod       = _load_stage("ocr_columns",    "02_ocr/ocr_columns.py")
    _seg_mod       = _load_stage("segment_entries", "02_ocr/segment_entries.py")
    ocr_column     = _ocr_mod.ocr_column
    segment_column = _seg_mod.segment_column
    validate_sequence = _seg_mod.validate_sequence
    crop_entry     = _seg_mod.crop_entry

    corr = get_correction(correction_id, db_path)
    if corr is None:
        log.error(f"Correction {correction_id} not found")
        return False

    payload    = json.loads(corr["payload"])
    page_stem  = corr["col_stem"]   # page_stem stored in col_stem field
    vol        = corr["vol"]
    cfg        = _load_config(ROOT)
    output_base = ROOT / cfg["output_base_dir"]
    ocr_dir     = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")

    spread_stem = col_stem_to_spread_stem(page_stem)
    spread_path = output_base / str(vol) / "spreads" / f"{spread_stem}.png"
    if not spread_path.exists():
        log.error(f"Spread not found: {spread_path}")
        return False

    spread_img = cv2.imread(str(spread_path))
    if spread_img is None:
        log.error(f"Could not read spread: {spread_path}")
        return False

    # 1. Crop new page from spread at the user-specified bounds
    sh, sw = spread_img.shape[:2]
    sx1, sy1 = max(0, payload["x1"]), max(0, payload["y1"])
    sx2, sy2 = min(sw, payload["x2"]), min(sh, payload["y2"])
    new_page_img = spread_img[sy1:sy2, sx1:sx2]
    if new_page_img.size == 0:
        log.error(f"Empty page crop for {page_stem}")
        return False

    new_ph, new_pw = new_page_img.shape[:2]
    new_page_gray = cv2.cvtColor(new_page_img, cv2.COLOR_BGR2GRAY) \
                    if new_page_img.ndim == 3 else new_page_img

    page_path = output_base / str(vol) / "pages" / f"{page_stem}.png"
    if not cv2.imwrite(str(page_path), new_page_img):
        log.error(f"  cv2.imwrite failed for page: {page_path}")
        return False
    log.info(f"  Saved corrected page: {page_path.name}")

    # 2. Invalidate bbox cache entries for this page
    cache_path = ROOT / "data" / "bbox_cache" / f"vol_{vol}.json"
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            skey = spread_stem
            if skey in cache:
                cache[skey].get("pages", {}).pop(page_stem, None)
            cache_path.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    # 3. Rebuild every column that belongs to this page
    col_dir = output_base / str(vol) / "columns"
    entries_dir = output_base / str(vol) / "entries"
    split_ratio = cfg.get("entry_split_ratio", 1.5)
    review_dir  = output_base / "review" / "stitched" / str(vol)

    any_col_ok = False

    for col_path in sorted(col_dir.glob(f"{page_stem}_*.png")):
        col_stem = col_path.stem
        log.info(f"  Processing column: {col_stem}")

        # Read old column before we overwrite it
        old_col_img = cv2.imread(str(col_path))
        if old_col_img is None:
            log.warning(f"  Could not read old column: {col_path}")
            continue

        old_col_gray = cv2.cvtColor(old_col_img, cv2.COLOR_BGR2GRAY) \
                       if old_col_img.ndim == 3 else old_col_img
        old_col_h, old_col_w = old_col_img.shape[:2]

        # Check for an existing column_boundary correction; if one exists use
        # those page-relative coords to re-crop from the new (taller) page.
        col_corrs = list_corrections(vol=vol, col_stem=col_stem)
        col_corr  = next((c for c in col_corrs
                          if c["correction_type"] == "column_boundary"), None)

        if col_corr:
            pl  = json.loads(col_corr["payload"])
            x1, y1, x2, y2 = pl["x1"], pl["y1"], pl["x2"], pl["y2"]
            rot = pl.get("rotation_deg", 0.0)
            col_crop = _crop_rotated(new_page_img, x1, y1, x2, y2, rot)
            # Old content was at y1 in page; in new column image it's at y=0
            # (because the correction already pins y1 as the column top).
            col_y1_in_new_col = 0
        else:
            # Locate old column top band in the new (taller) page image
            band_h = min(100, old_col_h)
            band   = old_col_gray[:band_h, :]
            found_y1 = None
            found_x1 = 0

            if (band.shape[0] > 0
                    and band.shape[1] <= new_pw
                    and band.shape[0] <= new_ph):
                res = cv2.matchTemplate(
                    new_page_gray.astype(np.float32),
                    band.astype(np.float32),
                    cv2.TM_CCOEFF_NORMED
                )
                _, score, _, loc = cv2.minMaxLoc(res)
                if score >= 0.60:
                    found_y1 = int(loc[1])
                    found_x1 = int(loc[0])

            if found_y1 is None:
                log.warning(f"  matchTemplate failed for {col_stem} (score too low); skipping")
                continue

            # Extend column to the top of the new page
            x1, y1 = found_x1, 0
            x2, y2 = found_x1 + old_col_w, found_y1 + old_col_h
            col_crop = new_page_img[y1:min(new_ph, y2), x1:min(new_pw, x2)]
            # In the new extended column, old content starts at found_y1
            col_y1_in_new_col = found_y1

        if col_crop.size == 0:
            log.warning(f"  Empty crop for {col_stem}; skipping")
            continue

        # Invalidate column from bbox cache
        if cache_path.exists():
            try:
                cache = json.loads(cache_path.read_text(encoding="utf-8"))
                if spread_stem in cache:
                    cache[spread_stem].get("columns", {}).pop(col_stem, None)
                cache_path.write_text(
                    json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except Exception:
                pass

        if not cv2.imwrite(str(col_path), col_crop):
            log.error(f"  cv2.imwrite failed for column: {col_path}")
            continue
        log.info(f"  Saved corrected column: {col_path.name}")

        # Re-run Tesseract; fall back to shifting existing OCR JSON on failure
        ocr_json_path = ocr_dir / str(vol) / f"{col_stem}.json"
        try:
            ocr_result = ocr_column(col_path)
        except Exception as tess_exc:
            log.warning(f"  Tesseract unavailable ({tess_exc}); using coordinate fallback")
            ocr_result = None

        if ocr_result is None:
            if not ocr_json_path.exists():
                log.error(f"  No OCR JSON for {col_stem}; cannot shift coords")
                continue
            with open(ocr_json_path, encoding="utf-8") as f:
                ocr_result = json.load(f)
            dy = col_y1_in_new_col
            if dy != 0:
                for line in ocr_result.get("lines", []):
                    b = line["bbox"]
                    line["bbox"] = [b[0], b[1] + dy, b[2], b[3] + dy]
                    for w in line.get("words", []):
                        wb = w["bbox"]
                        w["bbox"] = [wb[0], wb[1] + dy, wb[2], wb[3] + dy]
            ocr_result["height"] = col_crop.shape[0]
            log.info(f"  Shifted OCR coords by dy={dy}px for {col_stem}")

        ocr_json_path.write_text(
            json.dumps(ocr_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Re-segment entries
        new_entries = segment_column(ocr_result, split_ratio)
        validate_sequence(new_entries)

        col_images = {col_stem: col_crop}

        for old_f in entries_dir.glob(f"{col_stem}_E_*.png"):
            old_f.unlink(missing_ok=True)
        for old_f in entries_dir.glob(f"{col_stem}_E_*.json"):
            old_f.unlink(missing_ok=True)

        for i, entry in enumerate(new_entries, 1):
            crop_entry(entry, col_images, entries_dir, i, review_dir, dry_run=False)

        _update_ocr_csv(vol, col_stem, new_entries, output_base, cfg)
        log.info(f"  Updated OCR CSV for {col_stem}")
        any_col_ok = True

    # Scrub stale parse-review rows for every column that was rebuilt
    rebuilt_col_stems = [p.stem for p in sorted(col_dir.glob(f"{page_stem}_*.png"))]
    if rebuilt_col_stems:
        _scrub_parsed_corrected_csv(vol, rebuilt_col_stems, output_base)

    mark_applied(correction_id, db_path)
    log.info(f"  Correction {correction_id} (page_boundary) applied.")
    return True


# ── Dispatch ──────────────────────────────────────────────────────────────────

def apply_correction(correction_id: int, db_path=DB_PATH) -> bool:
    """Dispatch to the right handler based on correction_type."""
    corr = get_correction(correction_id, db_path)
    if corr is None:
        log.error(f"Correction {correction_id} not found")
        return False
    ctype = corr["correction_type"]
    if ctype == "page_boundary":
        return apply_page_correction(correction_id, db_path)
    if ctype == "column_boundary":
        return apply_column_correction(correction_id, db_path)
    if ctype == "entry_boundary":
        return apply_entry_correction(correction_id, db_path)
    if ctype == "entry_segmentation":
        return apply_entry_segmentation_correction(correction_id, db_path)
    log.error(f"Unknown correction_type: {ctype}")
    return False
