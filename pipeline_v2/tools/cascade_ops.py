#!/usr/bin/env python3
"""
Pipeline cascade operations for the Ottoman bibliography parser.

Pure-Python (no GUI): cascade functions, VLM interface, CSV management,
and the parse-corrections database.  Imported by review_parsed.py.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import re
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from PIL import Image
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}\nInstall: pip install pillow")

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

log = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _safe_int(v, default: int = -1) -> int:
    """Convert v to int, tolerating float strings like '1.0' and NaN-ish values."""
    try:
        s = str(v).strip()
        if s in ("", "nan", "NaN", "None"):
            return default
        return int(float(s))
    except (ValueError, TypeError):
        return default


def _col_order_key(col_stem: str) -> tuple:
    """Return a sort key for left-to-right, top-to-bottom column ordering.

    Column stem format: V_P{spread_num}_{page_side}_{col_side}
    e.g. V_P021_R_R  →  spread 21, right page half, right column.
    Left page (L) sorts before right page (R); left column (L) sorts before
    right column (R).
    """
    parts = col_stem.split("_")
    try:
        page_num = int(parts[1][1:])
    except (IndexError, ValueError):
        page_num = 0
    page_side = parts[2] if len(parts) > 2 else "L"
    col_side  = parts[3] if len(parts) > 3 else "L"
    return (page_num,
            0 if page_side == "L" else 1,
            0 if col_side  == "L" else 1)


# ── Constants ──────────────────────────────────────────────────────────────────

_ENTRY_RE     = re.compile(r"^(.+?)_E_(\d{5})([a-z_]*)\.png$", re.IGNORECASE)
PARSE_CORR_DB = ROOT / "data" / "parse_corrections.db"
_CAT_PRIO     = {"failed": 0, "low": 1, "unlinked_add": 2, "missing_id": 3, "medium": 4, "ok": 99}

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

_EMPTY_PUB: dict = {
    "place_of_publication": "",
    "publisher_raw":        "",
    "date_raw":             "",
    "edition_raw":          "",
    "physical_description": "",
    "series_title_raw":     "",
    "is_periodical":        False,
}

# Fields the user may manually edit (shown as Entry / Checkbutton widgets).
# raw_ocr, parse_notes, parse_confidence are intentionally excluded.
EDITABLE_FIELDS: list[tuple[str, str]] = [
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
    ("is_cross_reference",     "Cross-reference"),   # bool → Checkbutton
    ("is_periodical",          "Periodical"),         # bool → Checkbutton
    ("is_addendum",            "Addendum"),           # bool → Checkbutton
    ("addendum_for_id",        "Addendum for ID"),    # manually correctable
    ("notes_raw",              "Notes"),
]

BOOL_FIELDS = {"is_cross_reference", "is_periodical", "is_addendum"}

READONLY_FIELDS: list[tuple[str, str]] = [
    ("parse_confidence",   "Confidence"),
    ("parse_notes",        "Parse notes"),
    ("raw_ocr",            "Raw OCR (VLM)"),
    ("merge_status",       "Link status"),        # "" | "linked" | "link_failed"
    ("addendum_entry_img", "Linked addendum"),    # set on the primary entry's row
    ("addendum_entry_vol", "Linked add. vol"),    # vol of the addendum entry
]


# ── File / path helpers ────────────────────────────────────────────────────────

def parse_entry_filename(name: str) -> tuple[str, int, str]:
    """Return (col_stem, entry_num, suffix) from an entry PNG filename."""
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
            "UPDATE parse_corrections SET status='applied', applied_at=? WHERE id=?",
            (now, corr_id),
        )


# ── Stitch map ─────────────────────────────────────────────────────────────────

def load_stitch_map(vol: int) -> dict[str, dict]:
    ocr_path = ocr_csv_path(vol)
    if not ocr_path.exists():
        log.warning("OCR CSV not found — stitch detection disabled")
        return {}
    df = pd.read_csv(ocr_path, encoding="utf-8-sig", dtype=str)

    def _int(v: str) -> int:
        try:
            return int(float(str(v)))
        except Exception:
            return 0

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


# ── Renumber helpers ───────────────────────────────────────────────────────────

def _renumber_up(edir: Path, col_stem: str, after_num: int) -> dict[str, str]:
    """Rename entries with num > after_num upward by 1 (descending order)."""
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
    """Rename entries with num > after_num downward by 1 (ascending order)."""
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


# ── Addendum-link helpers (used by cascade functions) ─────────────────────────

def _all_corrected_csvs() -> "dict[int, Path]":
    """Return {vol: path} for every corrected CSV that currently exists on disk."""
    return {v: p for v in range(1, 10) if (p := corrected_csv_path(v)).exists()}


def _rename_addendum_refs(renames: "dict[str, str]", renamed_vol: int,
                          all_vol_csvs: "dict[int, Path]") -> None:
    """Update addendum_entry_img pointers in all volume CSVs after a renumber.

    When entries are renumbered (up or down), any primary entry that references
    the old filename via ``addendum_entry_img`` must have its reference updated.
    Filtering by ``addendum_entry_vol`` is mandatory because the same filename
    may exist in multiple volumes.
    """
    if not renames:
        return
    for vol, csv_path in all_vol_csvs.items():
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
        except Exception as exc:
            log.warning("_rename_addendum_refs: cannot read %s — %s", csv_path, exc)
            continue
        if "addendum_entry_img" not in df.columns:
            continue
        # Ensure addendum_entry_vol column exists for filtering
        if "addendum_entry_vol" not in df.columns:
            df["addendum_entry_vol"] = ""
        changed = False
        for old_name, new_name in renames.items():
            mask = df["addendum_entry_img"] == old_name
            # Restrict to the volume where the rename actually occurred
            vol_mask = df["addendum_entry_vol"].apply(
                lambda x: _safe_int(x, -1)) == renamed_vol
            combined = mask & vol_mask
            if combined.any():
                df.loc[combined, "addendum_entry_img"] = new_name
                changed = True
                log.info("_rename_addendum_refs: updated %r → %r in vol %d CSV",
                         old_name, new_name, vol)
        if changed:
            tmp = csv_path.with_suffix(".tmp")
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(csv_path)


def _clear_addendum_link(entry_img: str, entry_vol: int,
                         corrected_csv: Path,
                         all_vol_csvs: "dict[int, Path]") -> None:
    """Break any active addendum link involving *entry_img* in both directions.

    * If *entry_img* is an **addendum** (``is_addendum=True``, ``merge_status='linked'``):
      finds the primary entry across all vol CSVs (filtering by both
      ``addendum_entry_img`` and ``addendum_entry_vol``) and clears its
      back-reference fields.

    * If *entry_img* is a **primary** (``addendum_entry_img`` set,
      ``merge_status='linked'``): flags the addendum's ``merge_status`` as
      ``'link_failed'`` and clears this primary's link fields.

    Does nothing if there is no active link.
    """
    if not corrected_csv.exists():
        return
    try:
        df = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
    except Exception as exc:
        log.warning("_clear_addendum_link: cannot read %s — %s", corrected_csv, exc)
        return

    rows = df[df["entry_img"] == entry_img]
    if rows.empty:
        return

    row = rows.iloc[0]
    is_add   = str(row.get("is_addendum", "")).lower() in ("true", "1", "yes")
    merge_st = str(row.get("merge_status", "")).strip()

    if is_add and merge_st == "linked":
        # This is an addendum — clear the primary's back-reference
        for vol, csv_path in all_vol_csvs.items():
            if not csv_path.exists():
                continue
            try:
                pdf = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
            except Exception:
                continue
            if "addendum_entry_img" not in pdf.columns:
                continue
            if "addendum_entry_vol" not in pdf.columns:
                pdf["addendum_entry_vol"] = ""
            mask = pdf["addendum_entry_img"] == entry_img
            vol_mask = pdf["addendum_entry_vol"].apply(
                lambda x: _safe_int(x, -1)) == entry_vol
            combined = mask & vol_mask
            if combined.any():
                pdf.loc[combined, "addendum_entry_img"] = ""
                pdf.loc[combined, "addendum_entry_vol"] = ""
                pdf.loc[combined, "merge_status"]       = ""
                tmp = csv_path.with_suffix(".tmp")
                pdf.to_csv(tmp, index=False, encoding="utf-8-sig")
                tmp.replace(csv_path)
                log.info("_clear_addendum_link: cleared primary back-ref for %s (vol %d)",
                         entry_img, entry_vol)
                break

    elif not is_add and merge_st == "linked":
        # This is a primary — flag the addendum as link_failed
        add_img     = str(row.get("addendum_entry_img", "")).strip()
        add_vol     = _safe_int(row.get("addendum_entry_vol", ""), -1)
        if add_img and add_vol > 0 and add_vol in all_vol_csvs:
            add_csv = all_vol_csvs[add_vol]
            if add_csv.exists():
                _update_csv_field(add_csv, add_img, "merge_status", "link_failed")
                log.info("_clear_addendum_link: flagged addendum %s (vol %d) as link_failed",
                         add_img, add_vol)
        # Clear the primary's own link fields
        _update_csv_field(corrected_csv, entry_img, "addendum_entry_img", "")
        _update_csv_field(corrected_csv, entry_img, "addendum_entry_vol", "")
        _update_csv_field(corrected_csv, entry_img, "merge_status",       "")


# ── Core cascades ──────────────────────────────────────────────────────────────

def cascade_split(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img: str, y_frac: float, vol: int, model: str,
) -> list[dict]:
    col_stem, entry_num, _ = parse_entry_filename(entry_img)
    src = edir / entry_img
    img = Image.open(src)
    w, h = img.size
    split_y_px = max(1, min(h - 1, int(h * y_frac)))
    top_img = img.crop((0, 0, w, split_y_px))
    bot_img = img.crop((0, split_y_px, w, h))
    bot_name = f"{col_stem}_E_{entry_num+1:05d}.png"

    renames = _renumber_up(edir, col_stem, entry_num)
    top_img.save(src)
    bot_img.save(edir / bot_name)

    if ocr_csv.exists():
        _apply_renames_to_ocr(ocr_csv, renames, +1)
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        orig_mask = df["filename"] == entry_img
        if orig_mask.any():
            try:
                y1 = int(float(df.loc[orig_mask, "y1"].iloc[0]))
                y2 = int(float(df.loc[orig_mask, "y2"].iloc[0]))
                split_col_y = y1 + int((y2 - y1) * y_frac)
                df.loc[orig_mask, "y2"] = split_col_y
                new_row = df[orig_mask].iloc[0].copy().to_dict()
                new_row["filename"]  = bot_name
                new_row["entry_num"] = entry_num + 1
                new_row["y1"]        = split_col_y
                new_row["y2"]        = y2
                new_row["ocr_text"]  = ""
                new_row["catalogue_id"]  = ""
                new_row["is_stitched"]   = False
                new_row["col_stem_2"]    = ""
                new_row["y1_2"] = 0
                new_row["y2_2"] = 0
                idx    = df.index[orig_mask][0]
                before = df.iloc[:idx+1]
                after  = df.iloc[idx+1:]
                df = pd.concat([before, pd.DataFrame([new_row]), after],
                               ignore_index=True)
            except Exception as exc:
                log.warning("OCR CSV row update skipped: %s", exc)
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    _apply_renames_to_parsed(corrected_csv, renames)
    _rename_addendum_refs(renames, vol, _all_corrected_csvs())

    rows_top = reparse_image(src,            model, vol)
    rows_bot = reparse_image(edir / bot_name, model, vol)
    new_rows = rows_top + rows_bot
    update_corrected_csv(corrected_csv, {entry_img}, new_rows)
    log.info("Split cascade complete: %s → %s + %s", entry_img, entry_img, bot_name)
    return new_rows


def cascade_merge_same(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img_a: str, entry_img_b: str, vol: int, model: str,
) -> list[dict]:
    col_stem_a, num_a, _ = parse_entry_filename(entry_img_a)
    col_stem_b, num_b, _ = parse_entry_filename(entry_img_b)
    if col_stem_a != col_stem_b or num_b != num_a + 1:
        raise ValueError(
            f"Merge requires adjacent entries in the same column; "
            f"got {entry_img_a} and {entry_img_b}"
        )
    col_stem = col_stem_a

    y2_b = None
    if ocr_csv.exists():
        _ocr = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        b_rows = _ocr[_ocr["filename"] == entry_img_b]
        if not b_rows.empty and "y2" in b_rows.columns:
            try:
                y2_b = float(b_rows.iloc[0]["y2"])
            except (ValueError, TypeError):
                pass

    # Break any addendum link on entry B before it is absorbed/deleted
    _clear_addendum_link(entry_img_b, vol, corrected_csv, _all_corrected_csvs())

    ia = Image.open(edir / entry_img_a)
    ib = Image.open(edir / entry_img_b)
    wa, ha = ia.size
    wb, hb = ib.size
    merged = Image.new("RGB", (max(wa, wb), ha + hb), (255, 255, 255))
    merged.paste(ia, (0, 0))
    merged.paste(ib, (0, ha))
    merged.save(edir / entry_img_a)

    (edir / entry_img_b).unlink(missing_ok=True)
    (edir / f"{col_stem}_E_{num_b:05d}.json").unlink(missing_ok=True)

    renames = _renumber_down(edir, col_stem, num_b)

    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        df = df[df["filename"] != entry_img_b]
        if y2_b is not None and "y2" in df.columns:
            df.loc[df["filename"] == entry_img_a, "y2"] = y2_b
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)
        _apply_renames_to_ocr(ocr_csv, renames, -1)

    if corrected_csv.exists():
        cdf = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
        cdf = cdf[~cdf["entry_img"].isin({entry_img_a, entry_img_b})]
        tmp = corrected_csv.with_suffix(".tmp")
        cdf.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(corrected_csv)
    _apply_renames_to_parsed(corrected_csv, renames)
    _rename_addendum_refs(renames, vol, _all_corrected_csvs())

    placeholder = [{
        "volume":           vol,
        "entry_img":        entry_img_a,
        "col_stem":         col_stem,
        "entry_type":       "normal",
        "is_stitched":      False,
        "catalogue_id":     "",
        "raw_ocr":          "",
        "parse_confidence": "failed",
        "parse_notes":      f"Merged with {entry_img_b} — awaiting reparse",
    }]
    update_corrected_csv(corrected_csv, set(), placeholder)

    new_rows = reparse_image(edir / entry_img_a, model, vol)
    update_corrected_csv(corrected_csv, {entry_img_a}, new_rows)
    log.info("Merge cascade complete: %s + %s", entry_img_a, entry_img_b)
    return new_rows


def cascade_stitch(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    primary_img: str, continuation_img: str, vol: int, model: str,
) -> list[dict]:
    col_stem_p, num_p, _ = parse_entry_filename(primary_img)
    col_stem_c, num_c, _ = parse_entry_filename(continuation_img)

    ip = Image.open(edir / primary_img)
    ic = Image.open(edir / continuation_img)

    # Determine correct visual order: left-to-right, top-to-bottom.
    # If the continuation column sorts before the primary, swap so the earlier
    # column appears on top.
    if _col_order_key(col_stem_c) < _col_order_key(col_stem_p):
        top_img, bot_img = ic, ip
        log.debug("cascade_stitch: swapping order — %s above %s", col_stem_c, col_stem_p)
    else:
        top_img, bot_img = ip, ic

    wt, ht = top_img.size
    wb, hb = bot_img.size
    stitched = Image.new("RGB", (max(wt, wb), ht + hb), (255, 255, 255))
    stitched.paste(top_img, (0, 0))
    stitched.paste(bot_img, (0, ht))
    stitched.save(edir / primary_img)

    y1_2 = y2_2 = 0
    if ocr_csv.exists():
        df_tmp = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        cont_rows = df_tmp[df_tmp["filename"] == continuation_img]
        if not cont_rows.empty:
            try:
                y1_2 = int(float(cont_rows.iloc[0]["y1"]))
                y2_2 = int(float(cont_rows.iloc[0]["y2"]))
            except Exception:
                pass

    # Break any addendum link on the continuation before it is absorbed/deleted
    _clear_addendum_link(continuation_img, vol, corrected_csv, _all_corrected_csvs())

    (edir / continuation_img).unlink(missing_ok=True)
    (edir / f"{col_stem_c}_E_{num_c:05d}.json").unlink(missing_ok=True)

    renames_c = _renumber_down(edir, col_stem_c, num_c)

    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        df = df[df["filename"] != continuation_img]
        for old, new in renames_c.items():
            mask = df["filename"] == old
            df.loc[mask, "filename"]  = new
            df.loc[mask, "entry_num"] = df.loc[mask, "entry_num"] - 1
        mask_p = df["filename"] == primary_img
        df.loc[mask_p, "col_stem_2"]  = col_stem_c
        df.loc[mask_p, "y1_2"]        = y1_2
        df.loc[mask_p, "y2_2"]        = y2_2
        df.loc[mask_p, "is_stitched"] = True
        df.loc[mask_p, "entry_type"]  = "stitched"
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    _apply_renames_to_parsed(corrected_csv, renames_c)
    _rename_addendum_refs(renames_c, vol, _all_corrected_csvs())
    new_rows = reparse_image(edir / primary_img, model, vol)
    update_corrected_csv(corrected_csv, {primary_img, continuation_img}, new_rows)
    log.info("Stitch cascade complete: %s ← %s", primary_img, continuation_img)
    return new_rows


def cascade_unstitch(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    primary_img: str, stitch_info: dict, vol: int, model: str,
) -> list[dict]:
    """
    Reverse a stitch: split the combined PNG back into its two component
    segments and restore the continuation as a separate entry in col_stem_2.

    stitch_info must have keys: col_stem_2, y1, y2, y1_2, y2_2
    (as returned by load_stitch_map).

    The split position is estimated from the y-span proportions recorded in
    the OCR CSV.  cascade_stitch stacks segments in left-to-right reading
    order, so we apply the same _col_order_key logic in reverse.
    """
    col_stem_p, num_p, _ = parse_entry_filename(primary_img)
    col_stem_c = str(stitch_info.get("col_stem_2", "")).strip()
    y1   = int(stitch_info.get("y1",   0))
    y2   = int(stitch_info.get("y2",   0))
    y1_2 = int(stitch_info.get("y1_2", 0))
    y2_2 = int(stitch_info.get("y2_2", 0))

    if not col_stem_c:
        raise ValueError(f"{primary_img}: not marked as stitched (col_stem_2 is empty)")

    # Determine which segment was placed on top in the combined PNG.
    # cascade_stitch puts the visually earlier (smaller _col_order_key) segment on top.
    cont_is_top = _col_order_key(col_stem_c) < _col_order_key(col_stem_p)

    primary_h = max(1, y2  - y1)
    cont_h    = max(1, y2_2 - y1_2)
    total_h   = primary_h + cont_h

    # Fraction of the combined PNG occupied by whichever segment is on top
    if cont_is_top:
        split_frac = cont_h / total_h
    else:
        split_frac = primary_h / total_h

    combined = Image.open(edir / primary_img)
    w, h = combined.size
    split_y = max(1, min(h - 1, int(h * split_frac)))

    top_crop = combined.crop((0, 0, w, split_y))
    bot_crop = combined.crop((0, split_y, w, h))

    if cont_is_top:
        prim_pil = bot_crop
        cont_pil = top_crop
    else:
        prim_pil = top_crop
        cont_pil = bot_crop

    # ── Find the right insertion slot in col_stem_c ──────────────────────────
    # Look at existing OCR entries for col_stem_c and insert before the first
    # whose y1 exceeds y1_2 (i.e. comes after the continuation segment).
    insert_num = 1
    if ocr_csv.exists():
        df_snap = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        if "col_stem" in df_snap.columns:
            c_rows = df_snap[df_snap["col_stem"] == col_stem_c]
        else:
            c_rows = df_snap[
                df_snap["filename"].str.startswith(col_stem_c + "_E_", na=False)]
        if not c_rows.empty and "y1" in c_rows.columns and "entry_num" in c_rows.columns:
            try:
                c_rows = c_rows.sort_values("entry_num")
                later = c_rows[pd.to_numeric(c_rows["y1"], errors="coerce") > y1_2]
                if later.empty:
                    insert_num = int(c_rows["entry_num"].max()) + 1
                else:
                    insert_num = int(later.iloc[0]["entry_num"])
            except Exception as exc:
                log.warning("cascade_unstitch: could not determine insert_num: %s", exc)

    cont_fname = f"{col_stem_c}_E_{insert_num:05d}.png"

    # ── Renumber col_stem_c entries to make room ──────────────────────────────
    renames_c = _renumber_up(edir, col_stem_c, insert_num - 1)

    # ── Write the two segment PNGs ────────────────────────────────────────────
    prim_pil.save(edir / primary_img)
    cont_pil.save(edir / cont_fname)

    # ── Update OCR CSV ────────────────────────────────────────────────────────
    if ocr_csv.exists():
        _apply_renames_to_ocr(ocr_csv, renames_c, +1)
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")

        # Clear stitch metadata on the primary entry
        mask_p = df["filename"] == primary_img
        if mask_p.any():
            df.loc[mask_p, "is_stitched"] = False
            df.loc[mask_p, "col_stem_2"]  = ""
            df.loc[mask_p, "y1_2"]        = 0
            df.loc[mask_p, "y2_2"]        = 0
            df.loc[mask_p, "entry_type"]  = "normal"

        # Build a new row for the continuation segment.
        # Inherit page_num / page_side / column from existing col_stem_c rows
        # if available; otherwise parse from col_stem_c directly.
        if "col_stem" in df.columns:
            c_existing = df[df["col_stem"] == col_stem_c]
        else:
            c_existing = pd.DataFrame()

        if not c_existing.empty:
            cont_row = c_existing.iloc[0].to_dict()
        elif mask_p.any():
            cont_row = df[mask_p].iloc[0].to_dict()
        else:
            cont_row = {}

        # Parse page_num / page_side / column from col_stem_c name as fallback
        _parts = col_stem_c.split("_")
        try:
            _page_num = int(_parts[1][1:])
        except (IndexError, ValueError):
            _page_num = cont_row.get("page_num", 0)
        _page_side = _parts[2] if len(_parts) > 2 else cont_row.get("page_side", "")
        _column    = _parts[3] if len(_parts) > 3 else cont_row.get("column", "")

        cont_row.update({
            "filename":    cont_fname,
            "col_stem":    col_stem_c,
            "entry_num":   insert_num,
            "page_num":    _page_num,
            "page_side":   _page_side,
            "column":      _column,
            "y1":          y1_2,
            "y2":          y2_2,
            "col_stem_2":  "",
            "y1_2":        0,
            "y2_2":        0,
            "is_stitched": False,
            "entry_type":  "normal",
            "ocr_text":    "",
            "catalogue_id": "",
            "confidence":  "",
            "is_cross_reference": False,
        })
        df = pd.concat([df, pd.DataFrame([cont_row])], ignore_index=True)
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    # ── Update parsed corrected CSV ───────────────────────────────────────────
    _apply_renames_to_parsed(corrected_csv, renames_c)
    _rename_addendum_refs(renames_c, vol, _all_corrected_csvs())
    if corrected_csv.exists():
        cdf = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
        cdf = cdf[cdf["entry_img"] != primary_img]
        tmp = corrected_csv.with_suffix(".tmp")
        cdf.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(corrected_csv)

    # ── Re-parse both halves ──────────────────────────────────────────────────
    rows_prim = reparse_image(edir / primary_img, model, vol)
    rows_cont = reparse_image(edir / cont_fname,  model, vol)
    new_rows  = rows_prim + rows_cont
    update_corrected_csv(corrected_csv, set(), new_rows)

    log.info("Unstitch complete: %s → primary=%s  continuation=%s in %s",
             primary_img, primary_img, cont_fname, col_stem_c)
    return new_rows


def cascade_delete(
    edir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img: str, vol: int,
) -> None:
    col_stem, num, _ = parse_entry_filename(entry_img)

    # Break any active addendum link before the entry is removed
    _clear_addendum_link(entry_img, vol, corrected_csv, _all_corrected_csvs())

    (edir / entry_img).unlink(missing_ok=True)
    (edir / f"{col_stem}_E_{num:05d}.json").unlink(missing_ok=True)

    renames = _renumber_down(edir, col_stem, num)

    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        df = df[df["filename"] != entry_img]
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)
        _apply_renames_to_ocr(ocr_csv, renames, -1)

    if corrected_csv.exists():
        df = pd.read_csv(corrected_csv, encoding="utf-8-sig", dtype=str)
        df = df[df["entry_img"] != entry_img]
        tmp = corrected_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(corrected_csv)
        _apply_renames_to_parsed(corrected_csv, renames)
        _rename_addendum_refs(renames, vol, _all_corrected_csvs())

    log.info("Delete cascade complete: removed %s, renumbered %d entries",
             entry_img, len(renames))


def cascade_insert(
    edir: Path, col_dir: Path, ocr_csv: Path, corrected_csv: Path,
    col_stem: str, y1_col: int, y2_col: int, insert_after_num: int, vol: int,
) -> str:
    new_num  = insert_after_num + 1
    new_name = f"{col_stem}_E_{new_num:05d}.png"

    renames = _renumber_up(edir, col_stem, insert_after_num)
    _apply_renames_to_ocr(ocr_csv, renames, +1)
    _apply_renames_to_parsed(corrected_csv, renames)
    _rename_addendum_refs(renames, vol, _all_corrected_csvs())

    col_path = col_dir / f"{col_stem}.png"
    col_img  = Image.open(col_path)
    region   = col_img.crop((0, int(y1_col), col_img.width, int(y2_col)))
    region.save(edir / new_name)

    if ocr_csv.exists():
        df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        new_row: dict = {c: "" for c in df.columns}
        new_row["filename"]  = new_name
        new_row["y1"]        = y1_col
        new_row["y2"]        = y2_col
        if "col_stem"    in df.columns: new_row["col_stem"]    = col_stem
        if "entry_num"   in df.columns: new_row["entry_num"]   = new_num
        if "vol"         in df.columns: new_row["vol"]          = vol
        if "is_stitched" in df.columns: new_row["is_stitched"]  = False
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        sort_cols = [c for c in ("col_stem", "entry_num") if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, ignore_index=True)
        tmp = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

    placeholder = [{
        "volume":            vol,
        "entry_img":         new_name,
        "col_stem":          col_stem,
        "entry_type":        "normal",
        "is_stitched":       False,
        "catalogue_id":      "",
        "raw_ocr":           "",
        "parse_confidence":  "failed",
        "parse_notes":       "Manually inserted entry — needs reparse",
        "publication_index": 0,
    }]
    update_corrected_csv(corrected_csv, set(), placeholder)
    log.info("Insert cascade complete: %s (after #%d)", new_name, insert_after_num)
    return new_name


def cascade_recrop(
    edir: Path, col_dir: Path, ocr_csv: Path, corrected_csv: Path,
    entry_img: str, y1_new: int, y2_new: int, vol: int,
) -> None:
    col_stem, _, _ = parse_entry_filename(entry_img)
    col_path = col_dir / f"{col_stem}.png"
    if not col_path.exists():
        raise FileNotFoundError(f"Column image not found: {col_path}")

    col_img = Image.open(col_path)
    region  = col_img.crop((0, int(y1_new), col_img.width, int(y2_new)))
    region.save(edir / entry_img)

    if ocr_csv.exists():
        df   = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        mask = df["filename"] == entry_img
        df.loc[mask, "y1"] = y1_new
        df.loc[mask, "y2"] = y2_new
        tmp  = ocr_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(ocr_csv)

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

    log.info("Recrop complete: %s → y1=%d, y2=%d", entry_img, y1_new, y2_new)


# ── Issue classification ───────────────────────────────────────────────────────

def _cat_for_row(row: dict) -> str:
    conf  = str(row.get("parse_confidence", ""))
    if conf == "failed":
        return "failed"
    if conf == "low":
        return "low"
    # Addendum whose link to its primary entry has failed or is missing
    is_add = str(row.get("is_addendum", "")).lower() in ("true", "1", "yes")
    if is_add:
        merge_st = str(row.get("merge_status", "")).strip()
        add_id   = str(row.get("addendum_for_id", "")).strip()
        # Unlinked if: link explicitly failed, or ID is set but never attempted
        if merge_st == "link_failed" or (add_id and merge_st not in ("linked",)):
            return "unlinked_add"
        if not add_id and merge_st != "linked":
            return "unlinked_add"
    cid   = str(row.get("catalogue_id", "")).strip()
    empty = cid in ("", "nan", "NaN", "None")
    cross = str(row.get("is_cross_reference", "")).lower() in ("true", "1", "yes")
    if empty and not cross and conf not in ("failed", "low", "skip"):
        return "missing_id"
    if conf == "medium":
        return "medium"
    return "ok"


def build_issue_list(df: "pd.DataFrame") -> list[dict]:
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
    mod    = _load_parse_arc()
    parser = mod.ARCParser(model=model, max_tokens=max_tokens)
    col_stem, _, _ = parse_entry_filename(img_path.name)

    SCALES     = [1.0, 0.75, 0.5]
    result     = None
    used_scale = 1.0
    tmp_path: Optional[Path] = None

    for scale in SCALES:
        if scale < 1.0:
            pil    = Image.open(img_path)
            w, h   = pil.size
            scaled = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            tmp_path   = img_path.with_suffix(f"._tmp{int(scale*100)}.png")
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
            log.info("reparse_image: success at scale %.2f for %s",
                     scale, img_path.name)
            break
        else:
            log.warning("reparse_image: VLM empty at scale %.2f for %s",
                        scale, img_path.name)

    if result is None:
        return [{
            "volume":           vol,
            "entry_img":        img_path.name,
            "col_stem":         col_stem,
            "entry_type":       "normal",
            "parse_confidence": "failed",
            "parse_notes":      (
                "VLM returned empty at 100 %, 75 %, and 50 % scale "
                "(max_tokens=8192) — entry may need to be split."
            ),
        }]

    scale_note = f" [reparsed at {int(used_scale*100)}%]" if used_scale < 1.0 else ""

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
        row.update({**_EMPTY_PUB, **pub})
        rows.append(row)
    return rows


def reparse_image_addendum(img_path: Path, model: str, vol: int,
                           max_tokens: int = 8192,
                           hint: str = "") -> list[dict]:
    """
    Re-parse an entry image using the addendum-focused VLM prompt.

    Identical retry/scale logic as reparse_image, but calls
    ARCParser.parse_vision_addendum instead of parse_vision.
    hint  — optional free-text passed to the model (e.g. nearby catalogue IDs).
    """
    mod    = _load_parse_arc()
    parser = mod.ARCParser(model=model, max_tokens=max_tokens)
    col_stem, _, _ = parse_entry_filename(img_path.name)

    SCALES     = [1.0, 0.75, 0.5]
    result     = None
    used_scale = 1.0
    tmp_path: Optional[Path] = None

    for scale in SCALES:
        if scale < 1.0:
            pil    = Image.open(img_path)
            w, h   = pil.size
            scaled = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            tmp_path   = img_path.with_suffix(f"._tmp{int(scale*100)}.png")
            scaled.save(tmp_path)
            parse_path = tmp_path
        else:
            parse_path = img_path

        try:
            result = parser.parse_vision_addendum(parse_path, hint=hint)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
                tmp_path = None

        if result is not None:
            used_scale = scale
            break
        log.warning("reparse_image_addendum: VLM empty at scale %.2f for %s",
                    scale, img_path.name)

    if result is None:
        return [{
            "volume":           vol,
            "entry_img":        img_path.name,
            "col_stem":         col_stem,
            "entry_type":       "addendum",
            "is_addendum":      True,
            "addendum_for_id":  "",
            "parse_confidence": "failed",
            "parse_notes":      "VLM returned empty — entry may need to be split.",
        }]

    scale_note = f" [addendum reparse at {int(used_scale*100)}%]" if used_scale < 1.0 \
                 else " [addendum reparse]"

    # Re-use the full row-building logic from reparse_image by delegating
    # to the same _flatten_entry path — we just force is_addendum=True.
    result.setdefault("is_addendum", True)
    if not result.get("addendum_for_id"):
        result["addendum_for_id"] = ""

    # Build rows the same way reparse_image does (copy-construct from result dict)
    base = {
        "volume":                  vol,
        "entry_img":               img_path.name,
        "col_stem":                col_stem,
        "entry_type":              "addendum",
        "is_addendum":             True,
        "is_stitched":             False,
        "stitch_confidence":       "",
        "catalogue_id":            str(result.get("catalogue_id", "")),
        "addendum_for_id":         str(result.get("addendum_for_id", "")),
        "merge_status":            "",      # populated by link_addendum after parse
        "addendum_entry_img":      "",      # not applicable on the addendum itself
        "raw_ocr":                 result.get("raw_text", ""),
        "title_raw":               result.get("title_raw", ""),
        "subtitle_raw":            result.get("subtitle_raw", ""),
        "author_raw":              result.get("author_raw", ""),
        "translator_raw":          result.get("translator_raw", ""),
        "editor_raw":              result.get("editor_raw", ""),
        "other_contributors_raw":  result.get("other_contributors_raw", ""),
        "is_cross_reference":      False,
        "referenced_title_raw":    "",
        "referenced_catalogue_id": "",
        "notes_raw":               result.get("notes_raw", ""),
        "parse_confidence":        result.get("parse_confidence", "medium"),
        "parse_notes":             (result.get("parse_notes", "") + scale_note).strip(),
        "publication_index":       0,
    }
    pubs = result.get("publications") or [{}]
    rows = []
    for i, pub in enumerate(pubs):
        row = dict(base)
        row["publication_index"] = i
        row.update({
            "place_of_publication": pub.get("place_of_publication", ""),
            "publisher_raw":        pub.get("publisher_raw", ""),
            "date_raw":             pub.get("date_raw", ""),
            "date_gregorian":       pub.get("date_gregorian"),
            "edition_raw":          pub.get("edition_raw", ""),
            "physical_description": pub.get("physical_description", ""),
            "series_title_raw":     pub.get("series_title_raw", ""),
            "series_number_raw":    pub.get("series_number_raw", ""),
            "is_periodical":        bool(pub.get("is_periodical", False)),
            "periodical_type":      pub.get("periodical_type", ""),
            "frequency_raw":        pub.get("frequency_raw", ""),
            "language":             pub.get("language", ""),
            "script":               pub.get("script", ""),
        })
        rows.append(row)
    return rows if rows else [base]


# ── Addendum linking ───────────────────────────────────────────────────────────

def _update_csv_field(csv_path: Path, entry_img: str,
                      field: str, value: str) -> None:
    """Atomically set *field* = *value* for every row whose entry_img matches.

    If the column does not yet exist in the CSV it is created (empty for all
    other rows) so the schema grows gracefully the first time a new field is
    written.
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
    if field not in df.columns:
        df[field] = ""
    mask = df["entry_img"] == entry_img
    if not mask.any():
        log.warning("_update_csv_field: %r not found in %s", entry_img, csv_path)
        return
    df.loc[mask, field] = value
    tmp = csv_path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(csv_path)


def link_addendum(addendum_entry_img: str,
                  addendum_for_id: str,
                  addendum_csv: Path,
                  all_vol_csvs: "dict[int, Path]",
                  addendum_vol: Optional[int] = None) -> "tuple[bool, str]":
    """Attempt to link an addendum entry to its primary catalogue entry.

    Searches *all_vol_csvs* for a row whose ``catalogue_id`` matches
    *addendum_for_id*.  On success both CSVs are updated atomically:

    * addendum row  → ``merge_status = "linked"``
    * primary row   → ``addendum_entry_img = <addendum_entry_img>``,
                       ``addendum_entry_vol = <addendum_vol>`` (if supplied),
                       ``merge_status = "linked"``

    *addendum_vol* should always be supplied so that cascades can later filter
    ``addendum_entry_vol`` to avoid cross-volume false matches.

    On failure the addendum row is flagged ``merge_status = "link_failed"``
    so it shows as an issue in the GUI.

    Returns ``(success, human_readable_message)``.
    """
    target_id = str(addendum_for_id).strip()
    if not target_id or target_id in ("nan", "NaN", "None", ""):
        _update_csv_field(addendum_csv, addendum_entry_img,
                          "merge_status", "link_failed")
        return False, "No addendum_for_id to search for"

    # Search all available volume CSVs for the primary entry
    primary_img: Optional[str] = None
    primary_csv: Optional[Path] = None

    for vol in sorted(all_vol_csvs):
        csv_path = all_vol_csvs[vol]
        if not csv_path.exists():
            continue
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
        except Exception as exc:
            log.warning("link_addendum: cannot read %s — %s", csv_path, exc)
            continue
        if "catalogue_id" not in df.columns or "entry_img" not in df.columns:
            continue
        matches = df[df["catalogue_id"].str.strip() == target_id]
        if not matches.empty:
            primary_img = str(matches.iloc[0]["entry_img"]).strip()
            primary_csv = csv_path
            log.info("link_addendum: found %r → %r (vol %d)",
                     target_id, primary_img, vol)
            break

    if primary_img is None or primary_csv is None:
        _update_csv_field(addendum_csv, addendum_entry_img,
                          "merge_status", "link_failed")
        return False, f"No entry found with catalogue_id={target_id!r}"

    # Cross-link both CSVs
    _update_csv_field(addendum_csv, addendum_entry_img, "merge_status", "linked")
    _update_csv_field(primary_csv,  primary_img, "addendum_entry_img", addendum_entry_img)
    _update_csv_field(primary_csv,  primary_img, "merge_status",       "linked")
    if addendum_vol is not None:
        _update_csv_field(primary_csv, primary_img,
                          "addendum_entry_vol", str(addendum_vol))
    return True, f"Linked → {primary_img}"


# ── CSV management ─────────────────────────────────────────────────────────────

def read_corrected_csv(path: Path) -> "pd.DataFrame":
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    for col in ("is_cross_reference", "is_periodical", "is_addendum"):
        if col in df.columns:
            df[col] = df[col].isin({"True", "true", "1", "yes", "YES"})
    return df


def update_corrected_csv(path: Path, old_imgs: set[str],
                         new_rows: list[dict]) -> None:
    """Atomically replace rows for old_imgs with new_rows in the corrected CSV."""
    df   = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    cols = list(df.columns)
    mask = df["entry_img"].isin(old_imgs)

    if mask.any():
        first_pos = int(df.index[mask][0])
        before = df.iloc[:first_pos][
            ~df.iloc[:first_pos]["entry_img"].isin(old_imgs)]
        after  = df.iloc[first_pos:][
            ~df.iloc[first_pos:]["entry_img"].isin(old_imgs)]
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
