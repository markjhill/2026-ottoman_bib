#!/usr/bin/env python3
"""
Post-parse review GUI — examine and correct VLM parsing results.

Data model
----------
  Source  : parsed_vision_vol{N}.csv   — original VLM output, NEVER modified.
  Output  : parsed_corrected_vol{N}.csv — human-reviewed version; initialised
             from source on first launch.  All corrections land here.
  Records : data/parse_corrections.db  — audit log; separate from the
             segmentation corrections.db so parse actions don't trigger the
             OCR pipeline guard.

Cascade semantics
-----------------
Every structural operation (split, merge, stitch) performs a FULL cascade:

  1. Physical PNG (and sidecar JSON) files renamed / created / deleted in the
     entries directory.  Renumbering of all subsequent entries in affected
     columns is done in the correct order to avoid conflicts.
  2. ocr_vol{N}.csv updated: filenames, entry_nums, and (for stitch) the
     col_stem_2 / y1_2 / y2_2 / is_stitched fields.
  3. parsed_corrected_vol{N}.csv updated: entry_img renamed for every row
     whose file was renamed (parse data unchanged), then the newly re-parsed
     rows replace the old ones.
  4. Correction recorded in parse_corrections.db (pending → applied).

The VLM re-parse runs immediately in a background thread so the GUI stays
responsive; all file and CSV operations happen before the VLM call.

Stitching
---------
  The segmenter occasionally splits a single long entry at a column boundary
  into two (or more) separate entries in different columns or pages.  The
  "Stitch →" button opens a dialog that lets the user browse all entries in
  the volume, select the continuation segment, preview the combined image, and
  confirm.  The cascade:

    a. Concatenate primary PNG + continuation PNG → overwrite primary PNG
    b. Delete continuation PNG (and sidecar)
    c. Renumber the continuation column's subsequent entries downward
    d. Update ocr_vol{N}.csv: mark primary as stitched, remove continuation
       row, renumber continuation column
    e. Update parsed_corrected_vol{N}.csv: rename renamed entries, remove
       continuation rows, re-parse combined image

Usage:
    python tools/review_parsed.py --vol 1
    python tools/review_parsed.py --vol 1 --model arc:lite

Environment:
    ARC_AI_API_KEY must be set for Re-parse / Split / Merge / Stitch.
    Accept and Skip work without it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk, ImageDraw
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}\nInstall: pip install pillow")

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# ── Constants ──────────────────────────────────────────────────────────────────

MIN_ZOOM     = 0.05
MAX_ZOOM     = 10.0
SPLIT_COLOUR = "#e05555"
STITCH_COLOUR = "#5599ee"

CATEGORIES = [
    ("all",        "All issues"),
    ("failed",     "Failed (no parse)"),
    ("low",        "Low confidence"),
    ("missing_id", "Missing ID"),
    ("medium",     "Medium confidence"),
]

DISPLAY_FIELDS = [
    ("catalogue_id",           "Catalogue ID"),
    ("title_raw",              "Title"),
    ("subtitle_raw",           "Subtitle"),
    ("author_raw",             "Author"),
    ("translator_raw",         "Translator"),
    ("editor_raw",             "Editor"),
    ("other_contributors_raw", "Other contributors"),
    ("place_of_publication",   "Place"),
    ("publisher_raw",          "Publisher"),
    ("date_raw",               "Date"),
    ("edition_raw",            "Edition"),
    ("physical_description",   "Physical desc."),
    ("series_title_raw",       "Series"),
    ("is_cross_reference",     "Cross-reference"),
    ("is_periodical",          "Periodical"),
    ("notes_raw",              "Notes"),
    ("parse_confidence",       "Confidence"),
    ("parse_notes",            "Parse notes"),
    ("raw_ocr",                "Raw OCR (VLM)"),
]

_CAT_PRIO = {"failed": 0, "low": 1, "missing_id": 2, "medium": 3, "ok": 99}
_ENTRY_RE  = re.compile(r"^(.+?)_E_(\d{5})([a-z_]*)\.png$", re.IGNORECASE)
PARSE_CORR_DB = ROOT / "data" / "parse_corrections.db"

_PARSE_SCHEMA = """
CREATE TABLE IF NOT EXISTS parse_corrections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    vol             INTEGER NOT NULL,
    entry_img       TEXT    NOT NULL,
    col_stem        TEXT    NOT NULL,
    correction_type TEXT    NOT NULL,
    payload         TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'pending',
    created_at      TEXT    NOT NULL,
    applied_at      TEXT,
    note            TEXT    DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_pcor_entry
    ON parse_corrections (entry_img, vol, status);
"""


# ── File / path helpers ────────────────────────────────────────────────────────

def parse_entry_filename(name: str) -> tuple[str, int, str]:
    """Decompose entry filename → (col_stem, entry_num, suffix)."""
    m = _ENTRY_RE.match(Path(name).name)
    if not m:
        raise ValueError(f"Cannot parse entry filename: {name!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def col_stem_from_img(entry_img: str) -> str:
    return parse_entry_filename(entry_img)[0]


def entries_dir(vol: int) -> Path:
    return ROOT / "output" / str(vol) / "entries"


def source_csv_path(vol: int) -> Path:
    return ROOT / "output" / f"parsed_vision_vol{vol}.csv"


def corrected_csv_path(vol: int) -> Path:
    return ROOT / "output" / f"parsed_corrected_vol{vol}.csv"


def ocr_csv_path(vol: int) -> Path:
    return ROOT / "output" / f"ocr_vol{vol}.csv"


# ── Parse corrections DB ───────────────────────────────────────────────────────

@contextmanager
def _pcdb():
    PARSE_CORR_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(PARSE_CORR_DB))
    con.row_factory = sqlite3.Row
    try:
        con.executescript(_PARSE_SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def record_correction(vol: int, entry_img: str, corr_type: str,
                      payload: dict, note: str = "") -> int:
    col_stem = col_stem_from_img(entry_img)
    now = datetime.now(timezone.utc).isoformat()
    with _pcdb() as con:
        cur = con.execute(
            "INSERT INTO parse_corrections "
            "(vol,entry_img,col_stem,correction_type,payload,created_at,note) "
            "VALUES (?,?,?,?,?,?,?)",
            (vol, entry_img, col_stem, corr_type,
             json.dumps(payload, ensure_ascii=False), now, note),
        )
        return int(cur.lastrowid)


def mark_applied(corr_id: int) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _pcdb() as con:
        con.execute(
            "UPDATE parse_corrections SET status='applied',applied_at=? WHERE id=?",
            (now, corr_id),
        )


# ── Stitch map ─────────────────────────────────────────────────────────────────

def load_stitch_map(vol: int) -> dict[str, dict]:
    """
    Dict: entry_img (= ocr.filename) → stitch metadata.
    Loaded from ocr_vol{N}.csv.
    """
    ocr_path = ocr_csv_path(vol)
    if not ocr_path.exists():
        log.warning("OCR CSV not found — stitch detection disabled")
        return {}
    df = pd.read_csv(ocr_path, encoding="utf-8-sig", dtype=str)

    def _int(v: str) -> int:
        try: return int(float(str(v)))
        except: return 0

    result: dict[str, dict] = {}
    for _, row in df.iterrows():
        img = str(row.get("filename", "")).strip()
        if not img or img in ("nan", "NaN", ""):
            continue
        cs2 = str(row.get("col_stem_2", "")).strip()
        stitched = cs2 not in ("", "nan", "NaN", "None")
        result[img] = {
            "is_stitched": stitched,
            "col_stem_2":  cs2 if stitched else "",
            "y1":   _int(row.get("y1",   "0")),
            "y2":   _int(row.get("y2",   "0")),
            "y1_2": _int(row.get("y1_2", "0")),
            "y2_2": _int(row.get("y2_2", "0")),
        }
    n = sum(1 for v in result.values() if v["is_stitched"])
    log.info("Stitch map: %d entries, %d stitched", len(result), n)
    return result


# ── Column entry helpers ───────────────────────────────────────────────────────

def list_col_stems(vol: int) -> list[str]:
    edir = entries_dir(vol)
    stems: set[str] = set()
    for p in edir.glob("*_E_*.png"):
        try:
            cs, _, sfx = parse_entry_filename(p.name)
            if not sfx:
                stems.add(cs)
        except ValueError:
            pass
    return sorted(stems)


def list_col_entries(vol: int, col_stem: str) -> list[str]:
    edir = entries_dir(vol)
    result = []
    for p in sorted(edir.glob(f"{col_stem}_E_*.png")):
        try:
            _, _, sfx = parse_entry_filename(p.name)
            if not sfx:
                result.append(p.name)
        except ValueError:
            pass
    return result


# ── Cascade helpers ────────────────────────────────────────────────────────────

def _renumber_up(edir: Path, col_stem: str, after_num: int) -> dict[str, str]:
    """
    Rename all plain entries with num > after_num upward by 1.
    Processes in DESCENDING order to avoid name collisions.
    Returns {old_filename: new_filename}.
    """
    candidates = []
    for p in edir.glob(f"{col_stem}_E_*.png"):
        try:
            _, num, sfx = parse_entry_filename(p.name)
            if num > after_num and not sfx:
                candidates.append(num)
        except ValueError:
            pass
    candidates.sort(reverse=True)

    renames: dict[str, str] = {}
    for num in candidates:
        old = f"{col_stem}_E_{num:05d}.png"
        new = f"{col_stem}_E_{num+1:05d}.png"
        (edir / old).rename(edir / new)
        sidecar = edir / f"{col_stem}_E_{num:05d}.json"
        if sidecar.exists():
            sidecar.rename(edir / f"{col_stem}_E_{num+1:05d}.json")
        renames[old] = new
    return renames


def _renumber_down(edir: Path, col_stem: str, after_num: int) -> dict[str, str]:
    """
    Rename all plain entries with num > after_num downward by 1.
    Processes in ASCENDING order (no collisions when renaming into freed slot).
    Returns {old_filename: new_filename}.
    """
    candidates = []
    for p in edir.glob(f"{col_stem}_E_*.png"):
        try:
            _, num, sfx = parse_entry_filename(p.name)
            if num > after_num and not sfx:
                candidates.append(num)
        except ValueError:
            pass
    candidates.sort()

    renames: dict[str, str] = {}
    for num in candidates:
        old = f"{col_stem}_E_{num:05d}.png"
        new = f"{col_stem}_E_{num-1:05d}.png"
        (edir / old).rename(edir / new)
        sidecar = edir / f"{col_stem}_E_{num:05d}.json"
        if sidecar.exists():
            sidecar.rename(edir / f"{col_stem}_E_{num-1:05d}.json")
        renames[old] = new
    return renames


def _apply_renames_to_parsed(corrected_csv: Path, renames: dict[str, str]) -> None:
    """Update entry_img column in corrected CSV for all renamed files."""
    if not corrected_csv.exists() or not renames:
        return
    df = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
    for old, new in renames.items():
        df.loc[df["entry_img"] == old, "entry_img"] = new
    tmp = corrected_csv.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(corrected_csv)


def _apply_renames_to_ocr(ocr_csv: Path, renames: dict[str, str],
                           entry_num_delta: int) -> None:
    """Update filename and entry_num in OCR CSV for all renamed files."""
    if not ocr_csv.exists() or not renames:
        return
    df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
    for old, new in renames.items():
        mask = df["filename"] == old
        df.loc[mask, "filename"]  = new
        df.loc[mask, "entry_num"] = df.loc[mask, "entry_num"] + entry_num_delta
    tmp = ocr_csv.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(ocr_csv)


# ── Core cascades ──────────────────────────────────────────────────────────────

def cascade_split(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img: str, y_frac: float, vol: int, model: str,
) -> list[dict]:
    """
    Split entry at y_frac.  Full cascade:
      1. Renumber subsequent entries in column upward (+1), descending order.
      2. Overwrite original PNG with top half; create new PNG for bottom half.
      3. Update ocr_vol{N}.csv (rename rows, insert new row for bottom half).
      4. Update parsed_corrected_vol{N}.csv (rename rows).
      5. Re-parse both halves; replace original rows with new parse rows.
    """
    col_stem, entry_num, _ = parse_entry_filename(entry_img)
    src = edir / entry_img
    img = Image.open(src)
    w, h = img.size
    split_y_px = max(1, min(h - 1, int(h * y_frac)))
    top_img = img.crop((0, 0, w, split_y_px))
    bot_img = img.crop((0, split_y_px, w, h))

    bot_name = f"{col_stem}_E_{entry_num+1:05d}.png"

    # 1. Renumber subsequent entries upward (descending order)
    renames = _renumber_up(edir, col_stem, entry_num)

    # 2. Write new image files
    top_img.save(src)                   # overwrite original with top half
    bot_img.save(edir / bot_name)       # new file for bottom half

    # 3. Update OCR CSV
    if ocr_csv.exists():
        _apply_renames_to_ocr(ocr_csv, renames, +1)       # writes independently
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")   # load post-rename state

        orig_mask = df["filename"] == entry_img
        if orig_mask.any():
            try:
                y1 = int(float(df.loc[orig_mask, "y1"].iloc[0]))
                y2 = int(float(df.loc[orig_mask, "y2"].iloc[0]))
                split_col_y = y1 + int((y2 - y1) * y_frac)
                # Trim original row to top half
                df.loc[orig_mask, "y2"] = split_col_y
                # Build new row for bottom half
                new_row = df[orig_mask].iloc[0].copy().to_dict()
                new_row["filename"]  = bot_name
                new_row["entry_num"] = entry_num + 1
                new_row["y1"]        = split_col_y
                new_row["y2"]        = y2
                new_row["ocr_text"]  = ""
                new_row["catalogue_id"] = ""
                new_row["is_stitched"]  = False
                new_row["col_stem_2"]   = ""
                new_row["y1_2"] = 0; new_row["y2_2"] = 0
                # Insert after original row
                idx = df.index[orig_mask][0]
                before = df.iloc[:idx+1]
                after  = df.iloc[idx+1:]
                df = pd.concat([before, pd.DataFrame([new_row]), after], ignore_index=True)
            except Exception as exc:
                log.warning("OCR CSV row update skipped: %s", exc)
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    # 4. Update parsed corrected CSV (rename subsequent rows)
    _apply_renames_to_parsed(corrected_csv, renames)

    # 5. Re-parse both halves and update corrected CSV
    rows_top = reparse_image(src,           model, vol)
    rows_bot = reparse_image(edir/bot_name, model, vol)
    new_rows = rows_top + rows_bot
    update_corrected_csv(corrected_csv, {entry_img}, new_rows)
    log.info("Split cascade complete: %s → %s + %s", entry_img, entry_img, bot_name)
    return new_rows


def cascade_merge_same(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img_a: str, entry_img_b: str, vol: int, model: str,
) -> list[dict]:
    """
    Merge two adjacent entries in the same column (b must follow a immediately).
    Full cascade:
      1. Concatenate a+b vertically; overwrite a's PNG.
      2. Delete b's PNG (and sidecar).
      3. Renumber entries after b downward (-1), ascending order.
      4. Update ocr_vol{N}.csv — remove b row, extend a's y2 to b's y2, rename rest.
      5. Update parsed_corrected_vol{N}.csv — remove both old row sets immediately
         (so the CSV is consistent even if step 6 fails), then add new rows.
      6. Re-parse merged entry; replace both old row sets.
    """
    col_stem_a, num_a, _ = parse_entry_filename(entry_img_a)
    col_stem_b, num_b, _ = parse_entry_filename(entry_img_b)
    if col_stem_a != col_stem_b or num_b != num_a + 1:
        raise ValueError(
            f"Merge requires adjacent entries in the same column; "
            f"got {entry_img_a} and {entry_img_b}"
        )
    col_stem = col_stem_a

    # 0. Capture b's y2 from OCR CSV BEFORE we delete the row (needed to extend a's bounds)
    y2_b = None
    if ocr_csv.exists():
        _ocr = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        b_rows = _ocr[_ocr["filename"] == entry_img_b]
        if not b_rows.empty and "y2" in b_rows.columns:
            try:
                y2_b = float(b_rows.iloc[0]["y2"])
            except (ValueError, TypeError):
                pass

    # 1. Concatenate images → overwrite a
    ia = Image.open(edir / entry_img_a)
    ib = Image.open(edir / entry_img_b)
    wa, ha = ia.size; wb, hb = ib.size
    merged = Image.new("RGB", (max(wa, wb), ha + hb), (255, 255, 255))
    merged.paste(ia, (0, 0))
    merged.paste(ib, (0, ha))
    merged.save(edir / entry_img_a)

    # 2. Delete b's files
    (edir / entry_img_b).unlink(missing_ok=True)
    (edir / f"{col_stem}_E_{num_b:05d}.json").unlink(missing_ok=True)

    # 3. Renumber entries after b downward (ascending order; b slot now free)
    renames = _renumber_down(edir, col_stem, num_b)

    # 4. Update OCR CSV — remove b row, extend a's y2, then rename subsequent
    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        df = df[df["filename"] != entry_img_b]       # remove b row
        # Extend a's y2 to cover b's extent
        if y2_b is not None and "y2" in df.columns:
            df.loc[df["filename"] == entry_img_a, "y2"] = y2_b
        # Flush BEFORE _apply_renames_to_ocr reads the file
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)
        _apply_renames_to_ocr(ocr_csv, renames, -1)  # rename subsequent (reads/writes)

    # 5a. Remove BOTH old row sets from corrected CSV immediately (before reparse).
    #     This ensures the CSV is consistent even if reparse throws below.
    if corrected_csv.exists():
        cdf = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
        cdf = cdf[~cdf["entry_img"].isin({entry_img_a, entry_img_b})]
        tmp = corrected_csv.with_suffix(".tmp")
        cdf.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(corrected_csv)
    # Rename subsequent entries in corrected CSV
    _apply_renames_to_parsed(corrected_csv, renames)

    # 5b. Insert a placeholder "failed" row for a so it remains visible in the
    #     review queue if reparse crashes below.
    placeholder = [{
        "volume":           vol,
        "entry_img":        entry_img_a,
        "col_stem":         col_stem,
        "entry_type":       "normal",
        "is_stitched":      False,
        "catalogue_id":     "",
        "raw_ocr":          "",
        "parse_confidence": "failed",
        "parse_notes":      "Merged with " + entry_img_b + " — awaiting reparse",
    }]
    update_corrected_csv(corrected_csv, set(), placeholder)

    # 6. Re-parse merged entry; replace placeholder with real result
    new_rows = reparse_image(edir / entry_img_a, model, vol)
    update_corrected_csv(corrected_csv, {entry_img_a}, new_rows)
    log.info("Merge cascade complete: %s + %s", entry_img_a, entry_img_b)
    return new_rows


def cascade_stitch(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    primary_img: str, continuation_img: str, vol: int, model: str,
) -> list[dict]:
    """
    Stitch primary entry with a continuation from a different (or same) column.
    The continuation is the next segment of the same physical entry that the
    segmenter incorrectly placed as a separate entry.

    Full cascade:
      1. Concatenate primary+continuation vertically; overwrite primary PNG.
      2. Delete continuation PNG (and sidecar).
      3. Renumber continuation column's entries after continuation downward.
      4. Update ocr_vol{N}.csv: mark primary as stitched, remove continuation
         row, renumber continuation column.
      5. Update parsed_corrected_vol{N}.csv: rename continuation-column rows,
         remove continuation entry rows.
      6. Re-parse stitched image; replace primary and continuation row sets.
    """
    col_stem_p, num_p, _ = parse_entry_filename(primary_img)
    col_stem_c, num_c, _ = parse_entry_filename(continuation_img)

    # 1. Concatenate → overwrite primary
    ip = Image.open(edir / primary_img)
    ic = Image.open(edir / continuation_img)
    wp, hp = ip.size; wc, hc = ic.size
    stitched = Image.new("RGB", (max(wp, wc), hp + hc), (255, 255, 255))
    stitched.paste(ip, (0, 0))
    stitched.paste(ic, (0, hp))
    stitched.save(edir / primary_img)

    # Capture continuation y-bounds from OCR CSV before deleting
    y1_2 = y2_2 = 0
    if ocr_csv.exists():
        df_ocr_tmp = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        cont_rows = df_ocr_tmp[df_ocr_tmp["filename"] == continuation_img]
        if not cont_rows.empty:
            try:
                y1_2 = int(float(cont_rows.iloc[0]["y1"]))
                y2_2 = int(float(cont_rows.iloc[0]["y2"]))
            except Exception:
                pass

    # 2. Delete continuation
    (edir / continuation_img).unlink(missing_ok=True)
    (edir / f"{col_stem_c}_E_{num_c:05d}.json").unlink(missing_ok=True)

    # 3. Renumber continuation column downward (ascending order)
    renames_c = _renumber_down(edir, col_stem_c, num_c)

    # 4. Update OCR CSV
    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        # Remove continuation row
        df = df[df["filename"] != continuation_img]
        # Rename subsequent in continuation column
        for old, new in renames_c.items():
            mask = df["filename"] == old
            df.loc[mask, "filename"]  = new
            df.loc[mask, "entry_num"] = df.loc[mask, "entry_num"] - 1
        # Mark primary as stitched
        mask_p = df["filename"] == primary_img
        df.loc[mask_p, "col_stem_2"]  = col_stem_c
        df.loc[mask_p, "y1_2"]        = y1_2
        df.loc[mask_p, "y2_2"]        = y2_2
        df.loc[mask_p, "is_stitched"] = True
        df.loc[mask_p, "entry_type"]  = "stitched"
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    # 5. Update parsed corrected CSV
    _apply_renames_to_parsed(corrected_csv, renames_c)

    # 6. Re-parse; replace both old row sets
    new_rows = reparse_image(edir / primary_img, model, vol)
    update_corrected_csv(corrected_csv, {primary_img, continuation_img}, new_rows)
    log.info("Stitch cascade complete: %s ← %s", primary_img, continuation_img)
    return new_rows


# ── Issue classification ───────────────────────────────────────────────────────

def _cat_for_row(row: dict) -> str:
    conf = str(row.get("parse_confidence", ""))
    if conf == "failed":
        return "failed"
    if conf == "low":
        return "low"
    cid   = str(row.get("catalogue_id", "")).strip()
    empty = cid in ("", "nan", "NaN", "None")
    cross = str(row.get("is_cross_reference", "")).lower() in ("true", "1", "yes")
    if empty and not cross and conf not in ("failed", "low", "skip"):
        return "missing_id"
    if conf == "medium":
        return "medium"
    return "ok"


def build_issue_list(df: pd.DataFrame) -> list[dict]:
    groups: dict[str, dict] = {}
    for _, row in df.iterrows():
        img = str(row.get("entry_img", "")).strip()
        if not img or img in ("nan", "NaN", ""):
            continue
        cat = _cat_for_row(row.to_dict())
        if img not in groups:
            groups[img] = {"entry_img": img, "category": cat, "rows": []}
        elif _CAT_PRIO[cat] < _CAT_PRIO[groups[img]["category"]]:
            groups[img]["category"] = cat
        groups[img]["rows"].append(row.to_dict())
    issues = [v for v in groups.values() if v["category"] != "ok"]
    issues.sort(key=lambda x: (_CAT_PRIO[x["category"]], x["entry_img"]))
    return issues


# ── VLM interface ──────────────────────────────────────────────────────────────

def _load_parse_arc():
    path = ROOT / "03_parse" / "parse_arc.py"
    if not path.exists():
        raise FileNotFoundError(f"parse_arc.py not found at {path}")
    spec = importlib.util.spec_from_file_location("parse_arc", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reparse_image(img_path: Path, model: str, vol: int,
                  max_tokens: int = 8192) -> list[dict]:
    """
    Call the VLM on img_path and return a list of parsed row dicts.

    Mirrors the _parse_img closure in parse_arc.py's vision-mode batch loop.
    _flatten_entry is intentionally NOT used — that function reads catalogue_id
    from the OCR CSV row (Tesseract path), which is wrong here.

    max_tokens controls the output-token budget for the API call.  The default
    of 8192 is generous for interactive single-entry reparsing (the batch
    pipeline uses 4096).  Increase for very long entries with many publications.

    If the VLM still returns empty (output truncated or input context overflow),
    the image is automatically downscaled and retried at 75% then 50% scale.
    """
    mod    = _load_parse_arc()
    parser = mod.ARCParser(model=model, max_tokens=max_tokens)
    col_stem, _, _ = parse_entry_filename(img_path.name)

    # Scales to try in order; stop at the first non-None result.
    # If 8192 output tokens still isn't enough, reducing image scale lowers the
    # input-token cost, which can free headroom on models that share a combined
    # input+output budget.
    SCALES = [1.0, 0.75, 0.5]
    result     = None
    used_scale = 1.0
    tmp_path: Optional[Path] = None

    for scale in SCALES:
        if scale < 1.0:
            pil  = Image.open(img_path)
            w, h = pil.size
            scaled = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            tmp_path = img_path.with_suffix(f"._tmp{int(scale*100)}.png")
            scaled.save(tmp_path)
            parse_path = tmp_path
        else:
            parse_path = img_path

        try:
            result = parser.parse_vision(parse_path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
                tmp_path = None

        if result is not None:
            used_scale = scale
            log.info("reparse_image: success at scale %.2f for %s", scale, img_path.name)
            break
        else:
            log.warning("reparse_image: VLM returned empty at scale %.2f for %s",
                        scale, img_path.name)

    if result is None:
        return [{
            "volume":           vol,
            "entry_img":        img_path.name,
            "col_stem":         col_stem,
            "entry_type":       "normal",
            "parse_confidence": "failed",
            "parse_notes":      (
                "VLM returned empty at 100%, 75%, and 50% scale "
                "(max_tokens=8192) — entry may need to be split into "
                "smaller pieces."
            ),
        }]

    scale_note = f" [reparsed at {int(used_scale*100)}%]" if used_scale < 1.0 else ""

    # Build rows the same way the batch pipeline does in vision mode.
    base = {
        "volume":                  vol,
        "entry_img":               img_path.name,
        "col_stem":                col_stem,
        "entry_type":              "normal",
        "is_stitched":             False,
        "stitch_confidence":       "",
        "catalogue_id":            str(result.get("catalogue_id", "")),
        "raw_ocr":                 result.get("raw_text", ""),
        "title_raw":               result.get("title_raw", ""),
        "subtitle_raw":            result.get("subtitle_raw", ""),
        "author_raw":              result.get("author_raw", ""),
        "translator_raw":          result.get("translator_raw", ""),
        "editor_raw":              result.get("editor_raw", ""),
        "other_contributors_raw":  result.get("other_contributors_raw", ""),
        "is_cross_reference":      bool(result.get("is_cross_reference", False)),
        "referenced_title_raw":    result.get("referenced_title_raw", ""),
        "referenced_catalogue_id": result.get("referenced_catalogue_id", ""),
        "is_addendum":             bool(result.get("is_addendum", False)),
        "addendum_for_id":         result.get("addendum_for_id", ""),
        "notes_raw":               result.get("notes_raw", ""),
        "parse_confidence":        result.get("parse_confidence", ""),
        "parse_notes":             result.get("parse_notes", "") + scale_note,
    }
    publications = result.get("publications") or [{}]
    rows = []
    for i, pub in enumerate(publications):
        row = dict(base)
        row["publication_index"] = i
        row.update({**mod._EMPTY_PUB, **pub})
        rows.append(row)
    return rows


# ── CSV management ─────────────────────────────────────────────────────────────

def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    for col in ("is_cross_reference", "is_periodical", "is_addendum"):
        if col in df.columns:
            df[col] = df[col].isin({"True", "true", "1", "yes", "YES"})
    return df


def update_corrected_csv(path: Path, old_imgs: set[str], new_rows: list[dict]) -> None:
    """
    Atomically replace rows matching old_imgs with new_rows.
    Insertion position preserved at first matching row.
    """
    df   = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    cols = list(df.columns)
    mask = df["entry_img"].isin(old_imgs)

    if mask.any():
        first_pos = int(df.index[mask][0])
        before = df.iloc[:first_pos][~df.iloc[:first_pos]["entry_img"].isin(old_imgs)]
        after  = df.iloc[first_pos:][~df.iloc[first_pos:]["entry_img"].isin(old_imgs)]
    else:
        before = df
        after  = pd.DataFrame(columns=cols)

    new_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame(columns=cols)
    result = pd.concat([before, new_df, after], ignore_index=True)
    for c in cols:
        if c not in result.columns:
            result[c] = ""
    result = result[cols]
    tmp = path.with_suffix(".tmp")
    result.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


# ── Stitch dialog ──────────────────────────────────────────────────────────────

class StitchDialog(tk.Toplevel):
    """
    Dialog for selecting a continuation entry to stitch with the primary.

    Left  — primary entry image (fixed, read-only)
    Right — column browser: pick col_stem → pick entry → preview
    Bottom — combined preview + Confirm button
    """

    def __init__(self, parent: tk.Tk, vol: int, primary_img: str,
                 primary_path: Path):
        super().__init__(parent)
        self.vol          = vol
        self.primary_img  = primary_img
        self.primary_path = primary_path
        self.result: Optional[str] = None   # set to continuation entry_img on confirm

        self.title(f"Stitch — {primary_img}")
        self.geometry("900x650")
        self.resizable(True, True)
        self.grab_set()  # modal

        self._pil_primary  = Image.open(primary_path)
        self._pil_cont:  Optional[Image.Image] = None
        self._tk_primary:  Optional[ImageTk.PhotoImage] = None
        self._tk_cont:     Optional[ImageTk.PhotoImage] = None
        self._tk_combined: Optional[ImageTk.PhotoImage] = None
        self._cont_img:    Optional[str] = None   # currently selected continuation filename

        self._build()
        self._load_col_stems()

    def _build(self):
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        # ── Header ──
        hdr = tk.Frame(self, bg="#e8e8e8")
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=(4, 0))
        tk.Label(hdr, text="Primary entry (fixed):", bg="#e8e8e8",
                 font=("", 9, "bold")).pack(side="left", padx=6)
        tk.Label(hdr, text=self.primary_img, bg="#e8e8e8",
                 font=("Courier", 9)).pack(side="left")

        # ── Left: primary image ──
        left = tk.Frame(self, bd=1, relief="sunken")
        left.grid(row=1, column=0, sticky="nsew", padx=(4, 2), pady=4)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self._canvas_p = tk.Canvas(left, bg="#333")
        self._canvas_p.grid(sticky="nsew")
        self._canvas_p.bind("<Configure>", lambda _: self._render_primary())

        # ── Right: browser + continuation ──
        right = tk.Frame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(2, 4), pady=4)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        tk.Label(right, text="Column:", anchor="w").grid(row=0, column=0, sticky="w", padx=4, pady=(4,0))
        self._col_var = tk.StringVar()
        self._col_combo = ttk.Combobox(right, textvariable=self._col_var,
                                        state="readonly", width=26)
        self._col_combo.grid(row=1, column=0, sticky="ew", padx=4, pady=(0,4))
        self._col_combo.bind("<<ComboboxSelected>>", self._on_col_select)

        lb_frame = tk.Frame(right)
        lb_frame.grid(row=2, column=0, sticky="nsew", padx=4)
        lb_frame.columnconfigure(0, weight=1)
        lb_frame.rowconfigure(0, weight=1)
        sb = tk.Scrollbar(lb_frame)
        sb.grid(row=0, column=1, sticky="ns")
        self._entry_lb = tk.Listbox(lb_frame, yscrollcommand=sb.set,
                                     font=("Courier", 8), selectmode="single")
        self._entry_lb.grid(row=0, column=0, sticky="nsew")
        sb.config(command=self._entry_lb.yview)
        self._entry_lb.bind("<<ListboxSelect>>", self._on_entry_select)

        self._cont_canvas = tk.Canvas(right, bg="#444", height=180)
        self._cont_canvas.grid(row=3, column=0, sticky="ew", padx=4, pady=(4, 0))

        self._cont_label = tk.StringVar(value="← select continuation entry")
        tk.Label(right, textvariable=self._cont_label, font=("", 9),
                 fg="#555").grid(row=4, column=0, sticky="w", padx=4)

        # ── Bottom: confirm ──
        bot = tk.Frame(self)
        bot.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 6))
        tk.Button(bot, text="✓ Confirm Stitch", command=self._confirm,
                  bg="#d06000", fg="white", padx=12, pady=4).pack(side="right", padx=4)
        tk.Button(bot, text="Cancel", command=self.destroy,
                  bg="#888", fg="white", padx=12, pady=4).pack(side="right")
        self._status_var = tk.StringVar(value="Select a continuation entry from the right panel.")
        tk.Label(bot, textvariable=self._status_var, fg="#444",
                 font=("", 9)).pack(side="left", padx=4)

    def _load_col_stems(self):
        stems = list_col_stems(self.vol)
        self._col_combo["values"] = stems
        # Pre-select the continuation column heuristic: next column after primary
        primary_stem = col_stem_from_img(self.primary_img)
        idx = stems.index(primary_stem) + 1 if primary_stem in stems else 0
        if idx < len(stems):
            self._col_combo.current(idx)
            self._on_col_select()

    def _on_col_select(self, _=None):
        col_stem = self._col_var.get()
        entries  = list_col_entries(self.vol, col_stem)
        self._entry_lb.delete(0, "end")
        for e in entries:
            self._entry_lb.insert("end", e)

    def _on_entry_select(self, _=None):
        sel = self._entry_lb.curselection()
        if not sel:
            return
        col_stem = self._col_var.get()
        entry    = self._entry_lb.get(sel[0])
        self._cont_img = entry
        path = entries_dir(self.vol) / entry
        if path.exists():
            self._pil_cont = Image.open(path)
            self._render_cont()
            self._cont_label.set(entry)
            self._status_var.set(
                f"Primary: {self.primary_img}  +  Continuation: {entry}"
            )

    def _render_primary(self):
        if self._pil_primary is None:
            return
        cw = self._canvas_p.winfo_width() or 300
        ch = self._canvas_p.winfo_height() or 400
        img = self._pil_primary.copy()
        img.thumbnail((cw, ch), Image.LANCZOS)
        self._tk_primary = ImageTk.PhotoImage(img)
        self._canvas_p.delete("all")
        self._canvas_p.create_image(cw//2, ch//2, anchor="center",
                                     image=self._tk_primary)

    def _render_cont(self):
        if self._pil_cont is None:
            return
        cw = max(self._cont_canvas.winfo_width(), 200)
        ch = 160
        img = self._pil_cont.copy()
        img.thumbnail((cw, ch), Image.LANCZOS)
        self._tk_cont = ImageTk.PhotoImage(img)
        self._cont_canvas.config(height=img.height + 10)
        self._cont_canvas.delete("all")
        self._cont_canvas.create_image(cw//2, (img.height+10)//2, anchor="center",
                                        image=self._tk_cont)

    def _confirm(self):
        if not self._cont_img:
            messagebox.showwarning("No continuation", "Select a continuation entry first.",
                                   parent=self)
            return
        if self._cont_img == self.primary_img:
            messagebox.showwarning("Same entry", "Continuation must differ from primary.",
                                   parent=self)
            return
        self.result = self._cont_img
        self.destroy()


# ── Cascade delete ─────────────────────────────────────────────────────────────

def cascade_delete(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img: str, vol: int,
) -> None:
    """
    Remove a noise/blank entry from the pipeline entirely.
    Full cascade:
      1. Delete the PNG and sidecar JSON.
      2. Renumber subsequent entries in the column downward.
      3. Update ocr_vol{N}.csv (remove row, rename subsequent).
      4. Update parsed_corrected_vol{N}.csv (remove rows, rename subsequent).
    No VLM call — caller records the correction.
    """
    col_stem, num, _ = parse_entry_filename(entry_img)

    # 1. Delete files
    (edir / entry_img).unlink(missing_ok=True)
    (edir / f"{col_stem}_E_{num:05d}.json").unlink(missing_ok=True)

    # 2. Renumber subsequent entries down
    renames = _renumber_down(edir, col_stem, num)

    # 3. Update OCR CSV
    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        df = df[df["filename"] != entry_img]
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)
        _apply_renames_to_ocr(ocr_csv, renames, -1)

    # 4. Update parsed corrected CSV
    if corrected_csv.exists():
        df = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
        df = df[df["entry_img"] != entry_img]
        tmp = corrected_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(corrected_csv)
        _apply_renames_to_parsed(corrected_csv, renames)

    log.info("Delete cascade complete: removed %s, renumbered %d entries",
             entry_img, len(renames))


# ── Cascade insert ─────────────────────────────────────────────────────────────

def cascade_insert(
    edir: Path, col_dir: Path, ocr_csv: Path, corrected_csv: Path,
    col_stem: str, y1_col: int, y2_col: int, insert_after_num: int, vol: int,
) -> str:
    """
    Create a new entry by cropping [y1_col, y2_col] from the column PNG.
    Insert it as entry number (insert_after_num + 1), shifting all higher-
    numbered entries in the column up by one.

    Full cascade:
      1. Renumber existing entries from (insert_after_num+1) upward (+1),
         descending order to avoid conflicts.
      2. Apply renames to OCR CSV and corrected CSV.
      3. Crop the region from the column PNG; save as the new entry image.
      4. Add a new row to OCR CSV.
      5. Add a "failed" placeholder row to corrected CSV (ready for Re-parse).

    Returns the new entry filename.
    """
    new_num  = insert_after_num + 1
    new_name = f"{col_stem}_E_{new_num:05d}.png"

    # 1. Renumber existing entries upward (DESCENDING order avoids conflicts)
    renames = _renumber_up(edir, col_stem, insert_after_num)

    # 2. Apply renames to both CSVs
    _apply_renames_to_ocr(ocr_csv, renames, +1)
    _apply_renames_to_parsed(corrected_csv, renames)

    # 3. Crop column image and save new entry PNG
    col_path = col_dir / f"{col_stem}.png"
    col_img  = Image.open(col_path)
    cw       = col_img.width
    region   = col_img.crop((0, int(y1_col), cw, int(y2_col)))
    region.save(edir / new_name)

    # 4. Add OCR CSV row for the new entry
    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        new_row: dict = {c: "" for c in df.columns}
        new_row["filename"]  = new_name
        new_row["y1"]        = y1_col
        new_row["y2"]        = y2_col
        if "col_stem"   in df.columns: new_row["col_stem"]   = col_stem
        if "entry_num"  in df.columns: new_row["entry_num"]  = new_num
        if "vol"        in df.columns: new_row["vol"]         = vol
        if "is_stitched" in df.columns: new_row["is_stitched"] = False
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        # Re-sort so the new row sits in order within its column
        sort_cols = [c for c in ("col_stem", "entry_num") if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, ignore_index=True)
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    # 5. Add placeholder row to corrected CSV (shows as "failed" → ready for Re-parse)
    placeholder = [{
        "volume":           vol,
        "entry_img":        new_name,
        "col_stem":         col_stem,
        "entry_type":       "normal",
        "is_stitched":      False,
        "catalogue_id":     "",
        "raw_ocr":          "",
        "parse_confidence": "failed",
        "parse_notes":      "Manually inserted entry — needs reparse",
        "publication_index": 0,
    }]
    update_corrected_csv(corrected_csv, set(), placeholder)

    log.info("Insert cascade complete: %s (after #%d)", new_name, insert_after_num)
    return new_name


# ── Cascade recrop ─────────────────────────────────────────────────────────────

def cascade_recrop(
    edir: Path, col_dir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img: str, y1_new: int, y2_new: int, vol: int,
) -> None:
    """
    Re-crop an existing entry at new y-bounds by slicing directly from the
    column PNG.  The entry PNG is overwritten; OCR CSV y1/y2 are updated;
    the corrected CSV row is marked failed so the user is prompted to reparse.

    This is the equivalent of dragging an entry boundary handle in review.py,
    but applied to an already-segmented entry image rather than triggering a
    full re-segmentation cascade.
    """
    col_stem, _, _ = parse_entry_filename(entry_img)
    col_path = col_dir / f"{col_stem}.png"
    if not col_path.exists():
        raise FileNotFoundError(f"Column image not found: {col_path}")

    col_img = Image.open(col_path)
    region  = col_img.crop((0, int(y1_new), col_img.width, int(y2_new)))
    region.save(edir / entry_img)

    # Update OCR CSV y-bounds
    if ocr_csv.exists():
        df   = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        mask = df["filename"] == entry_img
        df.loc[mask, "y1"] = y1_new
        df.loc[mask, "y2"] = y2_new
        tmp  = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    # Mark corrected CSV entry as failed → appears in review queue for reparse
    if corrected_csv.exists():
        df   = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
        mask = df["entry_img"] == entry_img
        if mask.any():
            df.loc[mask, "parse_confidence"] = "failed"
            df.loc[mask, "parse_notes"]      = (
                f"Boundary adjusted (y1={y1_new}, y2={y2_new}) — reparse needed"
            )
            tmp = corrected_csv.with_suffix(".tmp")
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(corrected_csv)

    log.info("Recrop cascade complete: %s → y1=%d, y2=%d", entry_img, y1_new, y2_new)


# ── Main application ───────────────────────────────────────────────────────────

class ReviewParsedApp(tk.Tk):

    def __init__(self, vol: int, model: str):
        super().__init__()
        self.vol   = vol
        self.model = model

        self._source_csv    = source_csv_path(vol)
        self._corrected_csv = corrected_csv_path(vol)
        self._ocr_csv       = ocr_csv_path(vol)
        self._edir          = entries_dir(vol)
        self._col_dir       = ROOT / "output" / str(vol) / "columns"
        self._stitch_map:   dict[str, dict] = {}
        self._ocr_df:       Optional[pd.DataFrame] = None   # cached for column context

        # Entry crop canvas state
        self._pil_img: Optional[Image.Image]        = None
        self._tk_img:  Optional[ImageTk.PhotoImage] = None
        self._zoom   = 1.0
        self._pan_x  = self._pan_y = 0.0
        self._drag   = None

        # Column / page context canvas state
        self._tk_col_ctx: Optional[ImageTk.PhotoImage] = None
        self._col_scale:  float = 1.0   # display-px / src-px (set by _render_col_context)
        self._col_disp_h: int   = 0     # total scrollregion height in display-px
        self._col_x_cache: dict[str, int] = {}  # col_stem → x offset on page (cached)

        # Split mode
        self._split_mode = False
        self._split_frac: Optional[float] = None

        # Insert mode
        self._insert_mode = False
        self._insert_drag: Optional[tuple[int, int]] = None  # (y1_col_px, y2_col_px)

        # Adjust-bounds mode
        self._adjust_mode   = False
        self._adjust_handle: Optional[str]   = None  # "top" | "bottom"
        self._adjust_y1:     Optional[float] = None  # live y1 in col-px
        self._adjust_y2:     Optional[float] = None  # live y2 in col-px

        # Context canvas zoom (independent of the entry-crop zoom)
        self._col_zoom: float = 1.0

        # Entry lists — all entries loaded; issues is the flagged subset
        self._all_entries:  list[dict] = []
        self._issues:       list[dict] = []
        self._filtered:     list[dict] = []
        self.current_entry: Optional[dict] = None

        # Filter state
        self._issues_only = tk.BooleanVar(value=True)
        self._cat_filter  = tk.StringVar(value="all")
        self._search_var  = tk.StringVar()
        self._search_var.trace_add("write", lambda *_: self._apply_filter())
        self._working = False

        self.title(f"Parse Review — Vol {vol}")
        self.geometry("1620x940")
        self._build_ui()
        self._load_data()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Root: row 0 = PanedWindow (4 resizable panes), row 1 = bottom bar
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)
        self.columnconfigure(0, weight=1)

        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.grid(row=0, column=0, sticky="nsew")

        # ── Pane 0: Entry list ───────────────────────────────────────────────
        left = tk.Frame(pw, width=255, bg="#f0f0f0")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(6, weight=1)

        tk.Label(left, text=f"Vol {self.vol} — Entries",
                 font=("",11,"bold"), bg="#f0f0f0"
                 ).grid(row=0, column=0, sticky="w", padx=6, pady=(6,0))
        self._count_var = tk.StringVar(value="Loading…")
        tk.Label(left, textvariable=self._count_var,
                 bg="#f0f0f0", font=("",9), fg="#666"
                 ).grid(row=1, column=0, sticky="w", padx=6)

        tk.Checkbutton(left, text="Issues only", variable=self._issues_only,
                       bg="#f0f0f0", command=self._apply_filter
                       ).grid(row=2, column=0, sticky="w", padx=8, pady=(4,0))

        cat_f = tk.Frame(left, bg="#f0f0f0")
        cat_f.grid(row=3, column=0, sticky="ew", padx=8)
        for key, label in CATEGORIES:
            tk.Radiobutton(cat_f, text=label, variable=self._cat_filter, value=key,
                           bg="#f0f0f0", anchor="w", command=self._apply_filter
                           ).pack(anchor="w")

        tk.Label(left, text="Search (filename / title):", bg="#f0f0f0",
                 font=("",8)).grid(row=4, column=0, sticky="w", padx=8, pady=(6,0))
        tk.Entry(left, textvariable=self._search_var, font=("Courier",8)
                 ).grid(row=5, column=0, sticky="ew", padx=8, pady=(0,4))

        lb_f = tk.Frame(left)
        lb_f.grid(row=6, column=0, sticky="nsew", padx=4, pady=4)
        lb_f.columnconfigure(0, weight=1); lb_f.rowconfigure(0, weight=1)
        sb = tk.Scrollbar(lb_f)
        sb.grid(row=0, column=1, sticky="ns")
        self._listbox = tk.Listbox(lb_f, yscrollcommand=sb.set,
                                    selectmode="single", activestyle="dotbox",
                                    font=("Courier", 8))
        self._listbox.grid(row=0, column=0, sticky="nsew")
        sb.config(command=self._listbox.yview)
        self._listbox.bind("<<ListboxSelect>>", self._on_list_select)

        pw.add(left, weight=0)

        # ── Pane 1: Page / column context (resizable, zoomable) ─────────────
        col_frame = tk.Frame(pw, width=420, bg="#111")
        col_frame.columnconfigure(0, weight=1)
        col_frame.rowconfigure(0, weight=1)

        self._col_canvas = tk.Canvas(col_frame, bg="#111")
        self._col_canvas.grid(row=0, column=0, sticky="nsew")

        self._col_vsb = tk.Scrollbar(col_frame, orient="vertical",
                                      command=self._col_canvas.yview)
        self._col_vsb.grid(row=0, column=1, sticky="ns")
        self._col_hsb = tk.Scrollbar(col_frame, orient="horizontal",
                                      command=self._col_canvas.xview)
        self._col_hsb.grid(row=1, column=0, sticky="ew")
        self._col_canvas.configure(yscrollcommand=self._col_vsb.set,
                                    xscrollcommand=self._col_hsb.set)

        self._col_canvas.bind("<MouseWheel>",        self._col_wheel)
        self._col_canvas.bind("<Control-MouseWheel>", self._col_zoom_wheel)
        self._col_canvas.bind("<Button-1>",          self._col_insert_start)
        self._col_canvas.bind("<B1-Motion>",         self._col_insert_move)
        self._col_canvas.bind("<ButtonRelease-1>",   self._col_insert_release)
        self._col_canvas.bind("<Configure>",         lambda _: self._render_col_context())

        lbl_frame = tk.Frame(col_frame, bg="#111")
        lbl_frame.grid(row=2, column=0, columnspan=2, sticky="ew")
        tk.Label(lbl_frame, text="Page context  (Ctrl+wheel = zoom)",
                 bg="#111", fg="#666", font=("",8)).pack(side="left", padx=4)
        tk.Button(lbl_frame, text="Reset zoom", font=("",7),
                  command=self._col_zoom_reset, padx=3, pady=0
                  ).pack(side="right", padx=4)

        pw.add(col_frame, weight=1)

        # ── Pane 2: Entry crop canvas ────────────────────────────────────────
        centre = tk.Frame(pw, width=600)
        centre.columnconfigure(0, weight=1); centre.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(centre, bg="#2a2a2a", cursor="crosshair")
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._canvas.bind("<MouseWheel>",      self._on_wheel)
        self._canvas.bind("<Button-3>",        self._pan_start)
        self._canvas.bind("<B3-Motion>",       self._pan_move)
        self._canvas.bind("<Double-Button-1>", self._zoom_fit)
        self._canvas.bind("<Motion>",          self._canvas_motion)
        self._canvas.bind("<Configure>",       lambda _: self._render_canvas())

        pw.add(centre, weight=2)

        # ── Bottom bar: status + nav + actions ───────────────────────────────
        bot = tk.Frame(self, bg="#e8e8e8", relief="groove", bd=1)
        bot.grid(row=1, column=0, sticky="ew", padx=4, pady=(0,4))
        bot.columnconfigure(1, weight=1)

        # Prev/Next navigation
        nav = tk.Frame(bot, bg="#e8e8e8")
        nav.grid(row=0, column=0, sticky="w", padx=4, pady=3)
        tk.Button(nav, text="◄ Prev", command=self._prev,
                  padx=6, pady=2).pack(side="left", padx=2)
        tk.Button(nav, text="Next ►", command=self._next,
                  padx=6, pady=2).pack(side="left", padx=2)

        # Status label
        self._status_var = tk.StringVar(value="Select an entry from the list")
        tk.Label(bot, textvariable=self._status_var, anchor="w",
                 fg="#333", font=("",9), bg="#e8e8e8"
                 ).grid(row=0, column=1, sticky="ew", padx=8)

        # Action buttons
        af = tk.Frame(bot, bg="#e8e8e8")
        af.grid(row=0, column=2, sticky="e", padx=4, pady=3)

        # Model selector + max_tokens spinbox
        tk.Label(af, text="Model:", bg="#e8e8e8", font=("",8)).pack(side="left", padx=(0,2))
        self._model_var = tk.StringVar(value=self.model)
        combo = ttk.Combobox(af, textvariable=self._model_var, width=10,
                             values=["arc:nexus","arc:lite","arc:nano"], state="readonly")
        combo.pack(side="left", padx=(0,6))
        combo.bind("<<ComboboxSelected>>",
                   lambda _: setattr(self, "model", self._model_var.get()))

        tk.Label(af, text="Max tokens:", bg="#e8e8e8", font=("",8)).pack(side="left", padx=(0,2))
        self._max_tokens_var = tk.IntVar(value=8192)
        ttk.Spinbox(
            af, from_=1024, to=65536, increment=1024,
            textvariable=self._max_tokens_var, width=6, font=("",8),
        ).pack(side="left", padx=(0,10))

        def _b(text, cmd, bg):
            return tk.Button(af, text=text, command=cmd,
                             bg=bg, fg="white", padx=7, pady=2)

        self._btn_reparse = _b("Re-parse",     self._do_reparse,       "#4a90d9")
        self._btn_split   = _b("Split",         self._enter_split_mode, "#777777")
        self._btn_merge   = _b("Merge ↓",       self._do_merge,         "#777777")
        self._btn_stitch  = _b("Stitch →",      self._do_stitch,        "#7755bb")
        self._btn_accept  = _b("✓ Accept",      self._do_accept,        "#5a9e5a")
        self._btn_skip    = _b("⊘ Skip",        self._do_skip,          "#b05050")
        self._btn_delete  = _b("✕ Delete",      self._do_delete,        "#6a1010")
        self._btn_confirm     = _b("Confirm Split",   self._confirm_split,   "#d06000")
        self._btn_cancel      = _b("Cancel",           self._exit_split_mode, "#555555")
        self._btn_insert      = _b("+ Insert",         self._enter_insert_mode,  "#447755")
        self._btn_adjust      = _b("✎ Bounds",         self._enter_adjust_mode,  "#7755aa")
        self._btn_ins_confirm = _b("Confirm Insert",   self._confirm_insert,     "#225533")
        self._btn_ins_cancel  = _b("Cancel",           self._exit_insert_mode,   "#555555")
        self._btn_adj_confirm = _b("Confirm Bounds",   self._confirm_adjust,     "#553388")
        self._btn_adj_cancel  = _b("Cancel",           self._exit_adjust_mode,   "#555555")

        self._normal_btns = [self._btn_reparse, self._btn_split, self._btn_merge,
                             self._btn_stitch, self._btn_accept, self._btn_skip,
                             self._btn_delete, self._btn_insert, self._btn_adjust]
        self._split_btns  = [self._btn_confirm,     self._btn_cancel]
        self._insert_btns = [self._btn_ins_confirm, self._btn_ins_cancel]
        self._adjust_btns = [self._btn_adj_confirm, self._btn_adj_cancel]
        self._show_normal_buttons()

        # ── Pane 3: Parse data ────────────────────────────────────────────────
        right = tk.Frame(pw, width=340, bg="#fafafa")
        right.columnconfigure(0, weight=1); right.rowconfigure(0, weight=1)

        self._data_text = ScrolledText(right, wrap="word", font=("Courier",9),
                                        state="disabled", bg="#fafafa", relief="flat")
        self._data_text.grid(row=0, column=0, sticky="nsew", padx=2, pady=4)
        self._data_text.tag_config("hdr",  font=("Courier",9,"bold"), foreground="#333")
        self._data_text.tag_config("lbl",  foreground="#556")
        self._data_text.tag_config("val",  foreground="#111")
        self._data_text.tag_config("warn", foreground="#b04000", font=("Courier",9,"bold"))
        pw.add(right, weight=0)

    # ── Button state helpers ───────────────────────────────────────────────────

    def _show_normal_buttons(self):
        for b in self._split_btns + self._insert_btns + self._adjust_btns:
            b.pack_forget()
        for b in self._normal_btns: b.pack(side="left", padx=2)

    def _show_split_buttons(self):
        for b in self._normal_btns + self._insert_btns + self._adjust_btns:
            b.pack_forget()
        for b in self._split_btns:  b.pack(side="left", padx=2)

    def _show_insert_buttons(self):
        for b in self._normal_btns + self._split_btns + self._adjust_btns:
            b.pack_forget()
        for b in self._insert_btns: b.pack(side="left", padx=2)

    def _show_adjust_buttons(self):
        for b in self._normal_btns + self._split_btns + self._insert_btns:
            b.pack_forget()
        for b in self._adjust_btns: b.pack(side="left", padx=2)

    def _set_buttons(self, state: str):
        for b in (self._normal_btns + self._split_btns +
                  self._insert_btns + self._adjust_btns):
            b.config(state=state)

    # ── Data loading ───────────────────────────────────────────────────────────

    def _load_data(self):
        if not self._source_csv.exists():
            messagebox.showerror("Source not found",
                                 f"Run parse_arc.py --vision first.\n{self._source_csv}")
            return
        if not self._corrected_csv.exists():
            shutil.copy2(self._source_csv, self._corrected_csv)
            log.info("Initialised corrected CSV from source")
        if self._ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._ocr_csv, encoding="utf-8-sig")
        self._stitch_map = load_stitch_map(self.vol)
        self._rebuild_entries()
        self._apply_filter()

    def _rebuild_entries(self):
        if not self._corrected_csv.exists():
            return
        df = _read_csv(self._corrected_csv)
        groups: dict[str, dict] = {}
        for _, row in df.iterrows():
            img = str(row.get("entry_img", "")).strip()
            if not img or img in ("nan", "NaN", ""):
                continue
            cat = _cat_for_row(row.to_dict())
            if img not in groups:
                groups[img] = {"entry_img": img, "category": cat, "rows": []}
            elif _CAT_PRIO[cat] < _CAT_PRIO[groups[img]["category"]]:
                groups[img]["category"] = cat
            groups[img]["rows"].append(row.to_dict())
        self._all_entries = sorted(groups.values(), key=lambda x: x["entry_img"])
        self._issues = [e for e in self._all_entries if e["category"] != "ok"]

    def _reload(self):
        cur_img = self.current_entry["entry_img"] if self.current_entry else None
        if self._ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._ocr_csv, encoding="utf-8-sig")
        self._stitch_map = load_stitch_map(self.vol)
        self._rebuild_entries()
        self._apply_filter()
        # Reselect the current entry if it still exists
        if cur_img:
            for i, e in enumerate(self._filtered):
                if e["entry_img"] == cur_img:
                    self.current_entry = e
                    self._listbox.selection_clear(0, "end")
                    self._listbox.selection_set(i)
                    self._listbox.see(i)
                    break

    def _apply_filter(self):
        cat    = self._cat_filter.get()
        search = self._search_var.get().strip().lower()
        base   = self._issues if self._issues_only.get() else self._all_entries

        if cat != "all":
            base = [e for e in base if e["category"] == cat]

        if search:
            def _match(e):
                if search in e["entry_img"].lower():
                    return True
                return any(search in str(r.get("title_raw","")).lower() for r in e["rows"])
            base = [e for e in base if _match(e)]

        self._filtered = base
        n_all = len(self._all_entries)
        n_iss = len(self._issues)
        n_sho = len(self._filtered)
        self._count_var.set(f"{n_sho} shown  ({n_iss} issues / {n_all} total)")
        self._populate_listbox()

    _TAG = {"failed": "FAI", "low": "LOW", "missing_id": "MIS",
            "medium": "MED", "ok": " ok "}

    def _populate_listbox(self):
        cur_img = self.current_entry["entry_img"] if self.current_entry else None
        self._listbox.delete(0, "end")
        resel = -1
        for i, entry in enumerate(self._filtered):
            stitch = self._stitch_map.get(entry["entry_img"], {})
            stag   = "S" if stitch.get("is_stitched") else " "
            cat    = self._TAG.get(entry["category"], "???")
            img    = entry["entry_img"][-22:]
            title  = next(
                (str(r.get("title_raw","")) for r in entry["rows"]
                 if str(r.get("title_raw","")).strip() not in ("","nan","NaN")), "—")
            self._listbox.insert("end", f"[{cat}{stag}] {img}  {title[:20]}")
            if entry["entry_img"] == cur_img:
                resel = i
        if resel >= 0:
            self._listbox.selection_set(resel)
            self._listbox.see(resel)

    # ── Entry selection ────────────────────────────────────────────────────────

    def _on_list_select(self, _=None):
        sel = self._listbox.curselection()
        if sel and int(sel[0]) < len(self._filtered):
            self._load_entry(self._filtered[int(sel[0])])

    def _load_entry(self, entry: dict):
        self._exit_split_mode(render=False)
        self.current_entry = entry
        path = self._edir / entry["entry_img"]
        if path.exists():
            self._pil_img = Image.open(path)
            self._zoom = 1.0; self._pan_x = self._pan_y = 0.0
            self.after(30, self._zoom_fit)
        else:
            self._pil_img = None
            self._canvas.delete("all")
        self._render_data(entry["rows"])
        self._show_normal_buttons()
        self._set_buttons("normal")
        self._update_status(entry)
        self.after(50, self._render_col_context)   # deferred so canvas is sized first

    def _update_status(self, entry: dict):
        stitch = self._stitch_map.get(entry["entry_img"], {})
        stag   = "  [STITCHED]" if stitch.get("is_stitched") else ""
        n      = len(entry["rows"])
        self._status_var.set(
            f"{entry['entry_img']}  [{entry['category']}]{stag}"
            f"  ({n} pub row{'s' if n != 1 else ''})"
        )

    # ── Column context canvas ──────────────────────────────────────────────────

    # ── Column / page context helpers ─────────────────────────────────────────

    def _page_path_for_col(self, col_stem: str) -> Optional[Path]:
        """
        Derive the page image path from a col_stem.
        V_P009_L_R  →  output/{vol}/pages/V_P009_L.png
        """
        parts = col_stem.rsplit("_", 1)   # drop last component (L|R column designator)
        if len(parts) != 2:
            return None
        page_path = ROOT / "output" / str(self.vol) / "pages" / f"{parts[0]}.png"
        return page_path if page_path.exists() else None

    def _col_x_on_page(self, page_arr, col_stem: str) -> int:
        """
        Find the x-offset of the column image within the page image using
        fast row-wise MAE correlation (no cv2 required).  Result is cached
        per col_stem so it is only computed once per session.

        Only rows with high pixel variance (i.e., rows that contain text,
        not blank inter-entry whitespace) are used for correlation, because
        blank rows give MAE=0 at every x offset and produce false positives.
        """
        if col_stem in self._col_x_cache:
            return self._col_x_cache[col_stem]

        col_path = self._col_dir / f"{col_stem}.png"
        if not col_path.exists():
            return 0

        import numpy as np
        col_arr = np.array(Image.open(col_path).convert("L"))  # grayscale
        page_g  = page_arr if page_arr.ndim == 2 else np.array(
                      Image.fromarray(page_arr).convert("L"))
        ch, cw  = col_arr.shape
        ph, pw  = page_g.shape
        if cw > pw:
            self._col_x_cache[col_stem] = 0
            return 0

        n_candidates = pw - cw + 1

        # Find rows that contain text: row-wise std-dev above threshold
        row_var = np.std(col_arr, axis=1)
        content_rows = np.where(row_var > 15)[0]
        if len(content_rows) == 0:
            self._col_x_cache[col_stem] = 0
            return 0

        # Sample up to 7 well-spread content rows
        idx      = np.linspace(0, len(content_rows) - 1, min(7, len(content_rows)),
                               dtype=int)
        test_rows = content_rows[idx]

        xs = []
        for r in test_rows:
            if r >= ph:
                continue
            col_row  = col_arr[r, :].astype(np.float32)
            page_row = page_g[r, :].astype(np.float32)
            errors   = np.array([
                np.mean(np.abs(page_row[x:x + cw] - col_row))
                for x in range(n_candidates)
            ])
            best_x = int(np.argmin(errors))
            # Only accept if the match is unambiguous (best is clearly lower than 2nd best)
            sorted_e = np.sort(errors)
            if len(sorted_e) > 1 and sorted_e[0] < sorted_e[1] * 0.8:
                xs.append(best_x)

        result = int(np.median(xs)) if xs else 0
        self._col_x_cache[col_stem] = result
        log.info("col_x_on_page: %s -> x=%d  (from %d content rows)",
                 col_stem, result, len(xs))
        return result

    def _render_col_context(self):
        """
        Extract the column's x-slice from the raw page PNG and display it at
        full canvas width.  This gives 2× better resolution than showing the
        full page (which wastes half the pane on the adjacent column) and
        guarantees the full page height is shown — no YOLO bottom-crop artefacts.

        Y-coordinates in the OCR CSV are in column/page space (cy1 == 0 because
        YOLO crops columns at the full page height).  They are used directly as
        pixel offsets into the extracted column strip.

        Falls back to the YOLO column PNG if the page image is not found.
        """
        if self.current_entry is None:
            self._col_canvas.delete("all")
            return

        entry_img = self.current_entry["entry_img"]
        col_stem  = col_stem_from_img(entry_img)

        page_path = self._page_path_for_col(col_stem)
        col_path  = self._col_dir / f"{col_stem}.png"

        # ── Build the strip image (column x-slice from page, OR column PNG) ───
        if page_path is not None and col_path.exists():
            # Preferred: crop the column x-range from the raw page PNG.
            # This gives the full page height regardless of any YOLO crop.
            import numpy as np
            page_img = Image.open(page_path)
            page_arr = np.array(page_img)
            col_x0   = self._col_x_on_page(page_arr, col_stem)
            col_w    = Image.open(col_path).width
            # Clamp to image bounds
            x1 = max(0, col_x0)
            x2 = min(page_img.width, col_x0 + col_w)
            strip = page_img.crop((x1, 0, x2, page_img.height))
        elif col_path.exists():
            # Fallback: use the YOLO column PNG directly
            strip = Image.open(col_path)
        else:
            cw = self._col_canvas.winfo_width() or 200
            ch = self._col_canvas.winfo_height() or 300
            self._col_canvas.delete("all")
            self._col_canvas.create_text(cw // 2, ch // 2,
                                          text="Page / column\nimage not found",
                                          fill="#666", justify="center", font=("", 9))
            return

        strip_w, strip_h = strip.size
        cw    = max(self._col_canvas.winfo_width(), 220)
        # Base scale: fit strip width to canvas; _col_zoom multiplies on top
        base_scale = cw / strip_w
        scale  = base_scale * self._col_zoom
        disp_w = int(strip_w * scale)
        disp_h = int(strip_h * scale)
        pil_disp = strip.resize((disp_w, disp_h), Image.LANCZOS)

        self._col_scale  = scale   # used by adjust-handle drawing
        self._col_disp_h = disp_h

        draw = ImageDraw.Draw(pil_disp)

        # ── Entry bounding boxes (full display width — strip IS the column) ───
        dx1, dx2 = 0, disp_w - 1
        cur_centre_y = disp_h // 2

        if self._ocr_df is not None:
            if "col_stem" in self._ocr_df.columns:
                col_rows = self._ocr_df[self._ocr_df["col_stem"] == col_stem]
            else:
                prefix   = col_stem + "_E_"
                col_rows = self._ocr_df[
                    self._ocr_df["filename"].str.startswith(prefix, na=False)]

            for _, row in col_rows.iterrows():
                try:
                    ey1 = int(float(row["y1"]) * scale)
                    ey2 = int(float(row["y2"]) * scale)
                    is_cur = str(row.get("filename", "")) == entry_img
                    if is_cur:
                        draw.rectangle([dx1, ey1, dx2, ey2],
                                       outline="#ff4444", width=3)
                        cur_centre_y = (ey1 + ey2) // 2
                    else:
                        draw.rectangle([dx1, ey1, dx2, ey2],
                                       outline="#4488ff", width=1)
                except Exception:
                    pass

        # ── Render ────────────────────────────────────────────────────────────
        self._tk_col_ctx = ImageTk.PhotoImage(pil_disp)
        self._col_canvas.delete("all")
        self._col_canvas.create_image(0, 0, anchor="nw", image=self._tk_col_ctx)
        self._col_canvas.configure(scrollregion=(0, 0, disp_w, disp_h))

        # Re-draw any active overlay (adjust handles etc.) on top
        if self._adjust_mode:
            self.after(10, self._draw_adjust_handles)

        # Auto-scroll to show current entry centred in the visible area
        ch_vis = self._col_canvas.winfo_height() or 600
        target = max(0.0, (cur_centre_y - ch_vis // 2) / max(disp_h, 1))
        self._col_canvas.yview_moveto(target)

    def _col_wheel(self, e):
        self._col_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

    def _col_zoom_wheel(self, e):
        """Ctrl+MouseWheel: zoom the page context canvas in/out."""
        factor = 1.15 if e.delta > 0 else 1 / 1.15
        self._col_zoom = max(0.1, min(8.0, self._col_zoom * factor))
        self._render_col_context()

    def _col_zoom_reset(self):
        """Reset page context zoom to 1.0."""
        self._col_zoom = 1.0
        self._render_col_context()

    # ── Entry crop canvas ──────────────────────────────────────────────────────

    def _render_canvas(self):
        if self._pil_img is None:
            return
        cw = self._canvas.winfo_width(); ch = self._canvas.winfo_height()
        if cw < 4 or ch < 4:
            return
        iw, ih = self._pil_img.size
        dw = max(1, int(iw * self._zoom)); dh = max(1, int(ih * self._zoom))
        self._pan_x = max(min(self._pan_x, cw/2), cw/2 - dw)
        self._pan_y = max(min(self._pan_y, ch/2), ch/2 - dh)
        resized = self._pil_img.resize((dw, dh), Image.LANCZOS)

        if self._split_mode and self._split_frac is not None:
            draw   = ImageDraw.Draw(resized)
            line_y = int(dh * self._split_frac)
            draw.line([(0, line_y), (dw-1, line_y)], fill=SPLIT_COLOUR, width=3)
            draw.text((4, max(0, line_y-14)), "↕ split here", fill=SPLIT_COLOUR)
            if self.current_entry:
                s = self._stitch_map.get(self.current_entry["entry_img"], {})
                if s.get("is_stitched"):
                    y1, y2     = s.get("y1",0),   s.get("y2",0)
                    y1_2, y2_2 = s.get("y1_2",0), s.get("y2_2",0)
                    total = (y2-y1) + (y2_2-y1_2)
                    if total > 0:
                        bf = (y2-y1) / total
                        sy = int(dh * bf)
                        draw.line([(0,sy),(dw-1,sy)], fill=STITCH_COLOUR, width=2)
                        draw.text((4, max(0,sy-14)),
                                  f"↔ col boundary ≈{bf:.0%}", fill=STITCH_COLOUR)

        self._tk_img = ImageTk.PhotoImage(resized)
        self._canvas.delete("all")
        self._canvas.create_image(int(cw/2+self._pan_x), int(ch/2+self._pan_y),
                                   anchor="center", image=self._tk_img)

    def _zoom_fit(self, _=None):
        if self._pil_img is None: return
        cw = self._canvas.winfo_width() or 500
        ch = self._canvas.winfo_height() or 700
        iw, ih = self._pil_img.size
        self._zoom = min(cw/iw, ch/ih, MAX_ZOOM)
        self._pan_x = self._pan_y = 0.0
        self._render_canvas()

    def _on_wheel(self, e):
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM,
                         self._zoom * (1.1 if e.delta > 0 else 1/1.1)))
        self._render_canvas()

    def _pan_start(self, e):
        self._drag = (e.x, e.y, self._pan_x, self._pan_y)
    def _pan_move(self, e):
        if not self._drag: return
        sx, sy, px0, py0 = self._drag
        self._pan_x = px0 + e.x - sx
        self._pan_y = py0 + e.y - sy
        self._render_canvas()

    def _canvas_motion(self, e):
        if not self._split_mode or self._pil_img is None: return
        _, ih = self._pil_img.size
        dh = ih * self._zoom; ch = self._canvas.winfo_height()
        img_top = ch/2 + self._pan_y - dh/2
        self._split_frac = max(0.02, min(0.98, (e.y - img_top) / dh))
        self._render_canvas()

    # ── Right panel ────────────────────────────────────────────────────────────

    def _render_data(self, rows: list[dict]):
        t = self._data_text
        t.config(state="normal"); t.delete("1.0", "end")
        for i, row in enumerate(rows):
            if len(rows) > 1:
                t.insert("end", f"── Publication {i+1} of {len(rows)} ──\n", "hdr")
            for key, label in DISPLAY_FIELDS:
                val = str(row.get(key, "")).strip()
                if val in ("", "nan", "NaN", "None", "False", "false"):
                    continue
                t.insert("end", f"{label}: ", "lbl")
                t.insert("end", f"{val}\n",   "val")
            t.insert("end", "\n")
        if self.current_entry:
            s = self._stitch_map.get(self.current_entry["entry_img"], {})
            if s.get("is_stitched"):
                t.insert("end",
                         f"⚡ STITCHED — spans {s.get('col_stem_2','?')}\n", "warn")
        t.config(state="disabled")

    # ── Split ──────────────────────────────────────────────────────────────────

    def _enter_split_mode(self):
        if self._pil_img is None or self._working: return
        self._split_mode = True; self._split_frac = 0.5
        self._show_split_buttons(); self._set_buttons("normal")
        self._status_var.set("Move cursor over entry image to set split line → Confirm Split")
        self._render_canvas()

    def _exit_split_mode(self, render=True):
        self._split_mode = False; self._split_frac = None
        self._show_normal_buttons()
        if self.current_entry: self._update_status(self.current_entry)
        if render: self._render_canvas()

    def _confirm_split(self):
        frac  = self._split_frac
        entry = self.current_entry
        if frac is None or frac <= 0.05 or frac >= 0.95 or entry is None:
            messagebox.showwarning("Invalid split", "Move the line away from the edge.")
            return
        self._exit_split_mode(render=False)
        self._begin_work(f"Splitting at {frac:.0%}…")
        threading.Thread(target=self._split_worker,
                         args=(entry, frac), daemon=True).start()

    def _split_worker(self, entry: dict, frac: float):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_split",
                                         {"entry_img": entry_img, "y_frac": frac})
            new_rows = cascade_split(self._edir, self._ocr_csv, self._corrected_csv,
                                     entry_img, frac, self.vol, self.model)
            mark_applied(corr_id)
            self.after(0, self._on_done, "Split complete", entry, new_rows)
        except Exception as exc:
            log.exception("Split failed")
            self.after(0, self._on_error, str(exc))

    # ── Re-parse ───────────────────────────────────────────────────────────────

    def _do_reparse(self):
        if self.current_entry is None or self._working: return
        entry = self.current_entry
        self._begin_work("Re-parsing…")
        threading.Thread(target=self._reparse_worker, args=(entry,), daemon=True).start()

    def _reparse_worker(self, entry: dict):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_reparse",
                                         {"entry_img": entry_img})
            new_rows = reparse_image(self._edir / entry_img, self.model, self.vol,
                                     max_tokens=self._max_tokens_var.get())
            update_corrected_csv(self._corrected_csv, {entry_img}, new_rows)
            mark_applied(corr_id)
            self.after(0, self._on_done, "Re-parsed", entry, new_rows)
        except Exception as exc:
            log.exception("Re-parse failed")
            self.after(0, self._on_error, str(exc))

    # ── Merge (same column, adjacent) ─────────────────────────────────────────

    def _do_merge(self):
        if self.current_entry is None or self._working: return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        col_stem, num, _ = parse_entry_filename(entry_img)
        next_name = f"{col_stem}_E_{num+1:05d}.png"
        if not (self._edir / next_name).exists():
            messagebox.showinfo("Cannot merge",
                                "No immediately adjacent next entry in this column.\n"
                                "Use Stitch → for entries in other columns.")
            return
        if not messagebox.askyesno(
            "Confirm merge",
            f"Merge:\n  {entry_img}\nwith:\n  {next_name}\n\n"
            f"The two entries are combined and re-parsed.\n"
            f"All subsequent entries in the column are renumbered."
        ):
            return
        self._begin_work(f"Merging with {next_name}…")
        threading.Thread(target=self._merge_worker,
                         args=(entry, next_name), daemon=True).start()

    def _merge_worker(self, entry: dict, next_name: str):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_merge",
                                         {"entry_img_a": entry_img,
                                          "entry_img_b": next_name})
            new_rows = cascade_merge_same(self._edir, self._ocr_csv,
                                          self._corrected_csv,
                                          entry_img, next_name,
                                          self.vol, self.model)
            mark_applied(corr_id)
            self.after(0, self._on_done, f"Merged ← {next_name}", entry, new_rows)
        except Exception as exc:
            log.exception("Merge failed")
            self.after(0, self._on_error, str(exc))

    # ── Stitch (cross-column / cross-page) ────────────────────────────────────

    def _do_stitch(self):
        if self.current_entry is None or self._working: return
        entry        = self.current_entry
        primary_path = self._edir / entry["entry_img"]
        if not primary_path.exists():
            messagebox.showerror("Image not found", str(primary_path))
            return
        dlg = StitchDialog(self, self.vol, entry["entry_img"], primary_path)
        self.wait_window(dlg)
        if dlg.result is None:
            return
        continuation_img = dlg.result
        if not messagebox.askyesno(
            "Confirm stitch",
            f"Stitch:\n  Primary:      {entry['entry_img']}\n"
            f"  Continuation: {continuation_img}\n\n"
            f"The continuation entry is removed from its column and all subsequent\n"
            f"entries in that column are renumbered.\n"
            f"The combined image replaces the primary entry and is re-parsed."
        ):
            return
        self._begin_work(f"Stitching with {continuation_img}…")
        threading.Thread(target=self._stitch_worker,
                         args=(entry, continuation_img), daemon=True).start()

    def _stitch_worker(self, entry: dict, continuation_img: str):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_stitch",
                                         {"primary": entry_img,
                                          "continuation": continuation_img})
            new_rows = cascade_stitch(self._edir, self._ocr_csv,
                                      self._corrected_csv,
                                      entry_img, continuation_img,
                                      self.vol, self.model)
            mark_applied(corr_id)
            self.after(0, self._on_done,
                       f"Stitched ← {continuation_img}", entry, new_rows)
        except Exception as exc:
            log.exception("Stitch failed")
            self.after(0, self._on_error, str(exc))

    # ── Accept / Skip ──────────────────────────────────────────────────────────

    def _do_accept(self):
        if self.current_entry is None or self._working: return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        corr_id   = record_correction(self.vol, entry_img, "parse_accept",
                                      {"entry_img": entry_img})
        df = pd.read_csv(self._corrected_csv, encoding="utf-8-sig", dtype=str)
        mask = df["entry_img"] == entry_img
        df.loc[mask, "parse_confidence"] = "high"
        df.loc[mask, "parse_notes"] = (
            df.loc[mask, "parse_notes"].fillna("") + " [Accepted by reviewer]"
        ).str.strip()
        self._write_df(df)
        mark_applied(corr_id)
        self._status_var.set(f"✓ Accepted: {entry_img}")
        self._reload()
        # advance only if the entry has left the filtered list
        if not any(e["entry_img"] == entry_img for e in self._filtered):
            self._advance()

    def _do_skip(self):
        if self.current_entry is None or self._working: return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        if not messagebox.askyesno("Skip", f"Mark {entry_img!r} as blank/separator?"):
            return
        corr_id = record_correction(self.vol, entry_img, "parse_skip",
                                    {"entry_img": entry_img})
        df = pd.read_csv(self._corrected_csv, encoding="utf-8-sig", dtype=str)
        mask = df["entry_img"] == entry_img
        df.loc[mask, "parse_confidence"] = "skip"
        df.loc[mask, "parse_notes"]      = "Blank/separator — marked by reviewer"
        self._write_df(df)
        mark_applied(corr_id)
        self._status_var.set(f"⊘ Skipped: {entry_img}")
        self._reload()
        if not any(e["entry_img"] == entry_img for e in self._filtered):
            self._advance()

    # ── Delete noise ───────────────────────────────────────────────────────────

    def _do_delete(self):
        if self.current_entry is None or self._working: return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        if not messagebox.askyesno(
            "Delete entry",
            f"Permanently delete  '{entry_img}'?\n\n"
            f"  • PNG file deleted\n"
            f"  • Row removed from ocr_vol{self.vol}.csv\n"
            f"  • All subsequent entries in the column renumbered\n"
            f"  • Row(s) removed from parsed_corrected_vol{self.vol}.csv\n\n"
            f"Cannot be undone without regenerating entries from columns.\n"
            f"(See RECOVERY.md)"
        ):
            return
        self._begin_work(f"Deleting {entry_img}…")
        threading.Thread(target=self._delete_worker,
                         args=(entry,), daemon=True).start()

    def _delete_worker(self, entry: dict):
        entry_img = entry["entry_img"]
        try:
            corr_id = record_correction(self.vol, entry_img, "parse_delete",
                                        {"entry_img": entry_img})
            cascade_delete(self._edir, self._ocr_csv, self._corrected_csv,
                           entry_img, self.vol)
            mark_applied(corr_id)
            self.after(0, self._on_delete_done, entry_img)
        except Exception as exc:
            log.exception("Delete failed")
            self.after(0, self._on_error, str(exc))

    def _on_delete_done(self, deleted_img: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✕ Deleted: {deleted_img}")
        self.current_entry = None
        self._reload()
        self._advance()

    def _write_df(self, df: pd.DataFrame):
        tmp = self._corrected_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(self._corrected_csv)

    # ── Insert (new entry from column image) ──────────────────────────────────

    def _enter_insert_mode(self):
        if self._working: return
        if self.current_entry is None:
            messagebox.showinfo(
                "Select an entry first",
                "Select any entry in the column you want to insert into, "
                "then click '+ Insert' again."
            )
            return
        self._insert_mode = True
        self._insert_drag = None
        self._show_insert_buttons()
        self._set_buttons("normal")
        self._col_canvas.config(cursor="crosshair")
        self._status_var.set(
            "Drag in the COLUMN CONTEXT (left of entry image) to mark the new entry region"
        )

    def _exit_insert_mode(self):
        self._insert_mode = False
        self._insert_drag = None
        self._col_canvas.delete("insert_sel")
        self._col_canvas.config(cursor="")
        self._show_normal_buttons()
        if self.current_entry:
            self._update_status(self.current_entry)

    def _col_insert_start(self, e):
        if self._adjust_mode:
            self._col_adjust_start(e); return
        if not self._insert_mode: return
        y_col = int(self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001))
        self._insert_drag = (y_col, y_col)
        self._draw_insert_sel()

    def _col_insert_move(self, e):
        if self._adjust_mode:
            self._col_adjust_move(e); return
        if not self._insert_mode or self._insert_drag is None: return
        y_col = int(self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001))
        self._insert_drag = (self._insert_drag[0], y_col)
        self._draw_insert_sel()

    def _col_insert_release(self, e):
        if self._adjust_mode:
            self._col_adjust_release(e); return
        if not self._insert_mode or self._insert_drag is None: return
        y_col = int(self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001))
        self._insert_drag = (self._insert_drag[0], y_col)
        self._draw_insert_sel()

    def _draw_insert_sel(self):
        """Draw the green rubber-band selection rectangle on the col_canvas."""
        if self._insert_drag is None: return
        y1_col, y2_col = sorted(self._insert_drag)
        # Convert column-pixel coords back to canvas-pixel coords for drawing
        y1_cv = int(y1_col * self._col_scale)
        y2_cv = int(y2_col * self._col_scale)
        cw = max(self._col_canvas.winfo_width(), 10)
        self._col_canvas.delete("insert_sel")
        self._col_canvas.create_rectangle(
            2, y1_cv, cw - 2, y2_cv,
            outline="#00cc44", width=2, fill="", tags="insert_sel"
        )
        self._col_canvas.create_rectangle(
            4, y1_cv + 2, cw - 4, y2_cv - 2,
            outline="#00cc4480", width=1, fill="", tags="insert_sel"
        )
        px = y2_col - y1_col
        self._col_canvas.create_text(
            cw // 2, max(y1_cv + 4, 4),
            text=f"{px} px", fill="#00cc44", font=("", 8), tags="insert_sel",
            anchor="nw" if y2_cv - y1_cv > 20 else "center",
        )

    def _confirm_insert(self):
        if self._insert_drag is None:
            messagebox.showwarning(
                "No selection",
                "Drag in the column context panel to select the entry region."
            )
            return
        y1_col, y2_col = sorted(self._insert_drag)
        if y2_col - y1_col < 5:
            messagebox.showwarning("Selection too small", "Drag a larger region.")
            return
        if self.current_entry is None:
            messagebox.showwarning("No current entry", "Cannot determine column.")
            return

        col_stem = col_stem_from_img(self.current_entry["entry_img"])

        # Determine insert_after_num: last entry whose y2 ≤ y1_col in this column
        insert_after_num = 0
        if self._ocr_df is not None:
            if "col_stem" in self._ocr_df.columns:
                col_rows = self._ocr_df[self._ocr_df["col_stem"] == col_stem]
            else:
                col_rows = self._ocr_df[
                    self._ocr_df["filename"].str.startswith(col_stem + "_E_", na=False)
                ]
            for _, row in col_rows.iterrows():
                try:
                    _, num, _ = parse_entry_filename(str(row["filename"]))
                    if float(row["y2"]) <= y1_col:
                        insert_after_num = max(insert_after_num, num)
                except Exception:
                    pass

        new_num = insert_after_num + 1
        if not messagebox.askyesno(
            "Confirm insert",
            f"Create new entry  {col_stem}_E_{new_num:05d}.png\n"
            f"cropped from column pixels y = {y1_col} … {y2_col}\n"
            f"(inserted after entry #{insert_after_num})\n\n"
            f"All subsequent entries in the column will be renumbered up by 1."
        ):
            return

        self._exit_insert_mode()
        self._begin_work(f"Inserting new entry #{new_num}…")
        threading.Thread(
            target=self._insert_worker,
            args=(col_stem, y1_col, y2_col, insert_after_num),
            daemon=True,
        ).start()

    def _insert_worker(self, col_stem: str, y1_col: int, y2_col: int,
                       insert_after_num: int):
        try:
            corr_id = record_correction(
                self.vol,
                f"{col_stem}_E_{insert_after_num:05d}.png",
                "parse_insert",
                {"col_stem": col_stem, "y1_col": y1_col, "y2_col": y2_col,
                 "insert_after_num": insert_after_num},
            )
            new_name = cascade_insert(
                self._edir, self._col_dir, self._ocr_csv, self._corrected_csv,
                col_stem, y1_col, y2_col, insert_after_num, self.vol,
            )
            mark_applied(corr_id)
            self.after(0, self._on_insert_done, new_name)
        except Exception as exc:
            log.exception("Insert failed")
            self.after(0, self._on_error, str(exc))

    def _on_insert_done(self, new_name: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✓ Inserted: {new_name} — Re-parse to extract metadata")
        # Refresh OCR df so the new row is visible in the column context
        if self._ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._ocr_csv, encoding="utf-8-sig")
        self._stitch_map = load_stitch_map(self.vol)
        self._rebuild_entries()
        self._apply_filter()
        # Select the new entry and load it
        for i, e in enumerate(self._filtered):
            if e["entry_img"] == new_name:
                self._listbox.selection_clear(0, "end")
                self._listbox.selection_set(i)
                self._listbox.see(i)
                self._load_entry(e)
                break

    # ── Adjust bounds (drag entry top/bottom edge in column context) ──────────

    def _enter_adjust_mode(self):
        if self._working: return
        if self.current_entry is None:
            messagebox.showinfo("Select an entry first",
                                "Select the entry you want to re-crop, then click '✎ Bounds'.")
            return
        entry_img = self.current_entry["entry_img"]
        # Seed adjust y-bounds from OCR CSV
        self._adjust_y1 = self._adjust_y2 = None
        if self._ocr_df is not None:
            row = self._ocr_df[self._ocr_df["filename"] == entry_img]
            if not row.empty:
                try:
                    self._adjust_y1 = float(row.iloc[0]["y1"])
                    self._adjust_y2 = float(row.iloc[0]["y2"])
                except (KeyError, ValueError):
                    pass
        if self._adjust_y1 is None:
            messagebox.showwarning("No OCR bounds",
                                   "This entry has no y1/y2 in the OCR CSV — "
                                   "cannot adjust bounds.")
            return
        self._adjust_mode   = True
        self._adjust_handle = None
        self._show_adjust_buttons()
        self._set_buttons("normal")
        self._col_canvas.config(cursor="sb_v_double_arrow")
        self._status_var.set(
            "Drag the TOP or BOTTOM orange handle in the column context to adjust bounds"
        )
        self._render_col_context()   # re-render with orange box
        self.after(30, self._draw_adjust_handles)

    def _exit_adjust_mode(self):
        self._adjust_mode   = False
        self._adjust_handle = None
        self._col_canvas.delete("adj_handle")
        self._col_canvas.config(cursor="")
        self._show_normal_buttons()
        if self.current_entry:
            self._update_status(self.current_entry)
        self._render_col_context()

    def _draw_adjust_handles(self):
        """Overlay orange handle bars on the col_canvas (no PIL re-render)."""
        self._col_canvas.delete("adj_handle")
        if not self._adjust_mode or self._adjust_y1 is None:
            return
        scale = self._col_scale
        cw    = max(self._col_canvas.winfo_width(), 10)
        y1_cv = int(self._adjust_y1 * scale)
        y2_cv = int(self._adjust_y2 * scale)

        # Entry bounding box
        self._col_canvas.create_rectangle(
            2, y1_cv, cw - 2, y2_cv,
            outline="#ff9900", width=2, tags="adj_handle"
        )
        # Top handle bar (thick, draggable)
        self._col_canvas.create_rectangle(
            0, y1_cv - 6, cw, y1_cv + 6,
            fill="#ff9900", outline="", tags="adj_handle"
        )
        # Bottom handle bar
        self._col_canvas.create_rectangle(
            0, y2_cv - 6, cw, y2_cv + 6,
            fill="#ff9900", outline="", tags="adj_handle"
        )
        # Y-coordinate labels
        self._col_canvas.create_text(
            4, y1_cv - 10, text=f"y1 = {int(self._adjust_y1)}",
            fill="#ff9900", font=("", 8), anchor="w", tags="adj_handle"
        )
        self._col_canvas.create_text(
            4, y2_cv + 10, text=f"y2 = {int(self._adjust_y2)}",
            fill="#ff9900", font=("", 8), anchor="w", tags="adj_handle"
        )

    # ── col_canvas mouse routing (insert AND adjust modes share the bindings) ─

    def _col_adjust_start(self, e):
        if self._adjust_y1 is None: return
        y_col = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
        tol   = max(15.0, 20.0 / max(self._col_scale, 0.001))  # ~20 canvas-px in col-px
        if abs(y_col - self._adjust_y1) < tol:
            self._adjust_handle = "top"
        elif abs(y_col - self._adjust_y2) < tol:
            self._adjust_handle = "bottom"
        else:
            self._adjust_handle = None

    def _col_adjust_move(self, e):
        if self._adjust_handle is None or self._adjust_y1 is None: return
        y_col = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
        if self._adjust_handle == "top":
            self._adjust_y1 = max(0.0, min(float(y_col), self._adjust_y2 - 5))
        else:
            self._adjust_y2 = max(self._adjust_y1 + 5, float(y_col))
        self._draw_adjust_handles()

    def _col_adjust_release(self, e):
        self._adjust_handle = None

    def _confirm_adjust(self):
        if self._adjust_y1 is None or self.current_entry is None:
            return
        y1 = int(self._adjust_y1)
        y2 = int(self._adjust_y2)
        if y2 - y1 < 5:
            messagebox.showwarning("Too small", "Selection is less than 5px — drag the handles further apart.")
            return
        entry_img = self.current_entry["entry_img"]
        if not messagebox.askyesno(
            "Confirm re-crop",
            f"Re-crop  {entry_img}\nfrom column pixels y = {y1} … {y2}?\n\n"
            f"The entry PNG will be overwritten and the entry will be\n"
            f"marked for re-parsing."
        ):
            return
        self._exit_adjust_mode()
        self._begin_work(f"Re-cropping {entry_img}…")
        threading.Thread(
            target=self._adjust_worker,
            args=(entry_img, y1, y2),
            daemon=True,
        ).start()

    def _adjust_worker(self, entry_img: str, y1: int, y2: int):
        try:
            corr_id = record_correction(
                self.vol, entry_img, "parse_recrop",
                {"entry_img": entry_img, "y1": y1, "y2": y2},
            )
            cascade_recrop(
                self._edir, self._col_dir, self._ocr_csv, self._corrected_csv,
                entry_img, y1, y2, self.vol,
            )
            mark_applied(corr_id)
            self.after(0, self._on_adjust_done, entry_img)
        except Exception as exc:
            log.exception("Re-crop failed")
            self.after(0, self._on_error, str(exc))

    def _on_adjust_done(self, entry_img: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✓ Re-cropped: {entry_img} — Re-parse to update metadata")
        # Refresh OCR df so new y1/y2 are reflected in the column context
        if self._ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._ocr_csv, encoding="utf-8-sig")
        self._rebuild_entries()
        self._apply_filter()
        # Reload the entry crop image
        path = self._edir / entry_img
        if path.exists():
            self._pil_img = Image.open(path)
            self._zoom = 1.0; self._pan_x = self._pan_y = 0.0
            self.after(30, self._zoom_fit)
        self.after(60, self._render_col_context)

    # ── Work state ─────────────────────────────────────────────────────────────

    def _begin_work(self, msg: str):
        self._working = True
        self._set_buttons("disabled")
        self._status_var.set(msg)

    def _on_done(self, msg: str, _entry: dict, new_rows: list[dict]):
        """
        Called when a VLM action (re-parse / split / merge / stitch) completes.
        Stays on the current entry — the user reviews the result and navigates
        manually.  The list updates to reflect the new state.
        """
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✓ {msg}")
        self._render_data(new_rows)
        # Reload lists but stay on the current entry
        self._reload()
        # Refresh the column context (entry image may have changed shape)
        if self.current_entry:
            path = self._edir / self.current_entry["entry_img"]
            if path.exists():
                self._pil_img = Image.open(path)
                self._zoom = 1.0; self._pan_x = self._pan_y = 0.0
                self.after(30, self._zoom_fit)
            self.after(60, self._render_col_context)

    def _on_error(self, msg: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✗ Error — {msg}")
        messagebox.showerror("Action failed", msg)

    # ── Navigation ─────────────────────────────────────────────────────────────

    def _prev(self):
        sel = self._listbox.curselection()
        cur = int(sel[0]) if sel else 1
        if cur > 0:
            self._listbox.selection_clear(0, "end")
            self._listbox.selection_set(cur - 1)
            self._listbox.see(cur - 1)
            self._on_list_select()

    def _next(self):
        sel = self._listbox.curselection()
        cur = int(sel[0]) if sel else -1
        n   = self._listbox.size()
        if cur < n - 1:
            self._listbox.selection_clear(0, "end")
            self._listbox.selection_set(cur + 1)
            self._listbox.see(cur + 1)
            self._on_list_select()

    def _advance(self):
        """Move to the next item in the current filtered list, or show all-done."""
        sel = self._listbox.curselection()
        cur = int(sel[0]) if sel else -1
        n   = self._listbox.size()
        if n == 0:
            cw = self._canvas.winfo_width() or 300
            ch = self._canvas.winfo_height() or 300
            self._canvas.delete("all")
            self._canvas.create_text(cw//2, ch//2,
                                      text="All issues resolved!", fill="#aaa",
                                      font=("",14))
            self._col_canvas.delete("all")
            return
        nxt = min(cur, n - 1)
        self._listbox.selection_clear(0, "end")
        self._listbox.selection_set(nxt)
        self._listbox.see(nxt)
        if nxt < len(self._filtered):
            self._load_entry(self._filtered[nxt])


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vol",   type=int, default=1)
    ap.add_argument("--model", default="arc:nexus")
    args = ap.parse_args()
    if not os.environ.get("ARC_AI_API_KEY"):
        print("WARNING: ARC_AI_API_KEY not set — VLM actions will fail.\n"
              "Accept and Skip work without it.\n")
    ReviewParsedApp(vol=args.vol, model=args.model).mainloop()


if __name__ == "__main__":
    main()
