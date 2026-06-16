#!/usr/bin/env python3
"""
Stage 02b — Segment bibliographic entries from column OCR data.

Reads the per-column JSON files produced by ocr_columns.py and applies signals
to locate entry boundaries within each column.

Entry structure (every entry, including cross-references):
  Line 0:  ALL CAPS title             ← entry START
  Line 1:  "BAK. ..." (cross-ref only) or publication info
  ...
  Last:    catalogue number           ← entry END  (\\d{1,5}\\s*[A-Z]?)
           (absent for cross-refs and cross-column fragments)

Split signals (trigger a new entry boundary):
  1. ALL CAPS multi-word line   — strong entry START marker (formatting convention)
  2. Catalogue ID at line end   — entry END  (implies the next line starts a new entry)
  3. Relative whitespace        — gap > SPLIT_RATIO × median line gap (supporting)

Classification signals (applied after splitting):
  4. BAK[.:] anywhere in entry  — entry is a cross-reference (no catalogue ID expected)
  5. Sequence continuity        — post-hoc validation; flags but never auto-corrects

Entries split across columns (fragments) are detected and stitched.  All
stitched entries are flagged for human review.

Output (per volume):
  output/{vol}/entries/           — cropped entry PNG images
  output/ocr_vol{vol}.csv         — entry metadata (same schema as old ocr.py)
  output/review/stitched/{vol}/   — review cards for uncertain stitches

Usage:
    python 02_ocr/segment_entries.py --volumes 1 2 3 4 5
    python 02_ocr/segment_entries.py --volumes 1 2 3 4 5 --workers 5
    python 02_ocr/segment_entries.py --volumes 1 2 3 4 5 --workers 10 --parts 2
    python 02_ocr/segment_entries.py --volumes 1 2 3 4 5 --workers 10 --parts 2 --resume
    python 02_ocr/segment_entries.py --volumes 1 --split-ratio 1.3
    python 02_ocr/segment_entries.py --volumes 1 --dry-run
"""

import argparse
import concurrent.futures
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import pytesseract
import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

# ── Patterns ──────────────────────────────────────────────────────────────────

# Catalogue number line: the line STARTS with 1–5 digits, is short (≤25 chars),
# and does not contain patterns that indicate a physical description or dimensions.
# Handles OCR noise like "16 . NE. ii a," or "21 a," where the number is
# followed by junk characters.
# Rejection patterns: dimensions "20x14", page counts "302 S." or "34 - 2S."
# Letter suffix must NOT be immediately followed by another word character
# (prevents grabbing the first letter of a following word, e.g. "608 YAHUT" → "608Y")
_CATALOGUE_LINE_RE = re.compile(r'^\s*(\d{1,5})\s*([A-Z](?!\w))?')

# Patterns that disqualify a short numeric line from being a catalogue number:
#   \d x \d           — dimensions        e.g. "20x14"
#   \d S[,. ]         — page count        e.g. "302 S." or "2S."
#   ( or )            — parenthesised year e.g. "1307/ (1890)"
#   /                 — dual date slash    e.g. "1307/1890"
#   \d+\.\s+[A-Za-z]  — ordinal + word    e.g. "2. Bas." (2nd edition)
#   hicri/hijri etc.  — Ottoman/Islamic calendar era words
#                       e.g. "1289 Hicri Senesi", "1307 Hic."
_NOT_CATALOGUE_RE = re.compile(
    r'\d\s*[xX×]\s*\d'           # dimensions  e.g. "20x14"
    r'|\d\s*S[,.\s]'              # page count  e.g. "302 S."
    r'|\d+\s*s\.'                 # page count  e.g. "34s."
    r'|[/(]'                      # year parens e.g. "(1890)"
    r'|\d+\.\s+[A-Za-z]'         # ordinal     e.g. "2. Bas."
    r'|\b(hicri|hic\.|hijri|miladi|milad[iî]|senesi|tarih)\b'
    r'|\d+\s+\w{3,}',            # digit + real word e.g. "1 SÂL", "2 Cilt"
    re.IGNORECASE | re.UNICODE
)

# Edition-continuation marker: "2. BAS. TITLE", "3. BASKI ..." etc.
# These appear ALL-CAPS but are NOT new entries — they are additional editions
# of the same work listed within the same catalogue entry.
_EDITION_RE = re.compile(r'^\d+\.\s*BAS[KI.İ\s]', re.IGNORECASE)

# Cross-reference: line starts with BAK (case-insensitive; may be "BAK.", "BAK:")
_BAK_RE = re.compile(r'(?i)^BAK[.:\s]')

# Filename pattern for reading order sort: V_P{spread}_{side}_{col}
_COL_STEM_RE = re.compile(r'^V_P(\d+)_([LR])_([LR])$')

# Tesseract re-OCR config (for stitched entries)
_TESS_LANG   = "tur"
_TESS_CONFIG = "--psm 6 --oem 3"

PADDING = 5   # pixels added around each crop

# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class Line:
    bbox: list      # [x1, y1, x2, y2]
    text: str
    words: list

    @property
    def y1(self) -> int: return self.bbox[1]
    @property
    def y2(self) -> int: return self.bbox[3]


@dataclass
class Entry:
    # Source column(s)
    col_stem:   str
    col_stem_2: str = ""          # second column for stitched entries

    # Lines belonging to this entry
    lines:   list = field(default_factory=list)
    lines_2: list = field(default_factory=list)   # from col_stem_2

    # Classification
    entry_type:   str = "normal"  # normal | cross_ref | fragment | stitched
    catalogue_id: str = ""
    confidence:   str = "high"    # high | medium | low
    sequence_flag: str = ""       # set by validate_sequence()

    # Populated after cropping
    crop_path: str = ""

    @property
    def text(self) -> str:
        t1 = " ".join(l.text for l in self.lines)
        t2 = " ".join(l.text for l in self.lines_2)
        return (t1 + " " + t2).strip() if t2 else t1

    @property
    def y1(self) -> int:
        return self.lines[0].y1 if self.lines else 0

    @property
    def y2(self) -> int:
        return self.lines[-1].y2 if self.lines else 0

    @property
    def y1_2(self) -> int:
        return self.lines_2[0].y1 if self.lines_2 else 0

    @property
    def y2_2(self) -> int:
        return self.lines_2[-1].y2 if self.lines_2 else 0


# ── Signal helpers ────────────────────────────────────────────────────────────

def is_all_caps_title(text: str) -> bool:
    """
    Returns True if the line looks like an ALL CAPS entry title.

    Requires at least two words (to filter out stray uppercase abbreviations
    or single-word artefacts) and >85% uppercase alphabetic characters.
    Handles Turkish uppercase letters (ÜĞŞİÖÇ).
    """
    words = text.split()
    if len(words) < 2:
        return False
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 4:
        return False
    return sum(1 for c in letters if c.isupper()) / len(letters) > 0.85


def is_catalogue_line(text: str) -> tuple[bool, str]:
    """
    Return (True, catalogue_id) if the line is a standalone catalogue number.

    Criteria:
      - Line is short (≤ 25 characters after stripping)
      - Starts with 1–5 digits (the catalogue number)
      - Does not contain dimension or page-count patterns
        (e.g. "20x14", "302 S.", "2S.")

    Handles OCR noise after the number, e.g. "16 . NE. ii a," → "16",
    "21 a," → "21", "5 ." → "5".
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 25:
        return False, ""
    if _NOT_CATALOGUE_RE.search(stripped):
        return False, ""
    m = _CATALOGUE_LINE_RE.match(stripped)
    if not m:
        return False, ""
    num    = m.group(1)
    letter = m.group(2) or ""
    # Reject leading-zero numbers (e.g. "067" — OCR noise, not a catalogue ID)
    if len(num) > 1 and num[0] == "0":
        return False, ""
    # Reject if the tail after number+letter contains a real word (3+ letters).
    # Catches lines like "608 YAHUT ERLİH HATA" where "Y" was grabbed as suffix,
    # and lines like "3TS.IPL »" where the remaining text is meaningful content.
    tail = stripped[m.end():]
    if re.search(r'[A-Za-zÜĞŞİÖÇüğşiöç]{3,}', tail):
        return False, ""
    return True, f"{num}{letter}"


def find_catalogue_in_entry(lines: list) -> str:
    """
    Search all lines of an entry for a standalone catalogue number line.
    Returns the catalogue_id string, or "" if not found.
    Searches from the end since the catalogue number is always the last line.
    """
    for line in reversed(lines):
        found, cat_id = is_catalogue_line(line.text)
        if found:
            return cat_id
    return ""


def find_entry_splits(lines: list[Line], split_ratio: float) -> list[int]:
    """
    Return the indices of lines that START a new entry, using three signals.
    Index 0 is always included (first line of column = start of first entry).

    Entry structure:
        Line 0: ALL CAPS title          ← entry start
        Line 1: "BAK. ..." (optional)   ← cross-ref marker (classification only,
                                           not a split trigger)
        ...
        Last:   catalogue number        ← entry end

    BAK is therefore a classification signal only; it does NOT split entries.
    """
    if not lines:
        return []

    splits = {0}

    # Compute gaps between consecutive lines (clamp negative to 0)
    gaps = [max(0, lines[i].y1 - lines[i - 1].y2) for i in range(1, len(lines))]
    median_gap = float(np.median(gaps)) if gaps else 0.0

    for i, gap in enumerate(gaps):
        line_above = lines[i]       # line before the gap
        line_below = lines[i + 1]   # line after the gap

        # Signal 1: ALL CAPS title on the line below → new entry start (primary).
        # Guards:
        #   a) if line_above is ALSO all-caps, this is a multi-line title
        #      continuation — don't split.
        #   b) if line_below starts with an edition marker ("2. BAS. …",
        #      "3. BASKI …"), it is an additional-edition block within the
        #      same entry, not a new entry — don't split.
        caps_split = (is_all_caps_title(line_below.text) and
                      not is_all_caps_title(line_above.text) and
                      not _EDITION_RE.match(line_below.text))

        # Signal 2: Standalone catalogue number line above → previous entry ended.
        # Reinforces Signal 1 and catches entries where the next title's ALL CAPS
        # detection fails due to OCR noise.
        cat_split, _ = is_catalogue_line(line_above.text)

        # Whitespace is NOT used as a split signal: inter-entry gaps vary with
        # column density and printing quality, and the threshold reliably
        # produces false splits within entries.  ALL CAPS + catalogue line are
        # sufficient.

        if caps_split or cat_split:
            splits.add(i + 1)

    return sorted(splits)


# ── Segmentation ──────────────────────────────────────────────────────────────

def segment_column(col_data: dict, split_ratio: float) -> list[Entry]:
    """
    Segment one column's OCR data into Entry objects.
    """
    lines = [Line(l["bbox"], l["text"], l["words"]) for l in col_data["lines"]]
    if not lines:
        return []

    split_indices = find_entry_splits(lines, split_ratio)
    entries: list[Entry] = []

    for k, start in enumerate(split_indices):
        end = split_indices[k + 1] if k + 1 < len(split_indices) else len(lines)
        entry_lines = lines[start:end]
        if not entry_lines:
            continue

        first_text = entry_lines[0].text

        # BAK. appears on the second line (after the ALL CAPS title).
        # Check all lines for the BAK marker.
        is_bak = any(_BAK_RE.match(l.text) for l in entry_lines)

        # Catalogue number is a standalone line (typically the last line).
        cat_id = find_catalogue_in_entry(entry_lines)

        # A single-line entry whose only content IS the catalogue number is noise
        # (e.g. an isolated "10" OCR artifact with no title or publication data).
        # Real entries always have at least a title line plus the number line.
        if cat_id and len(entry_lines) == 1:
            cat_id = ""

        if is_bak:
            entry_type   = "cross_ref"
            catalogue_id = ""
            confidence   = "high"
        elif cat_id:
            entry_type   = "normal"
            catalogue_id = cat_id
            confidence   = "high"
        else:
            # No catalogue number found — likely a fragment continuing to next column
            entry_type   = "fragment"
            catalogue_id = ""
            confidence   = "medium"

        # Downgrade if entry doesn't start with ALL CAPS (OCR noise on title)
        if not is_all_caps_title(first_text) and not is_bak:
            confidence = "medium" if confidence == "high" else confidence

        entries.append(Entry(
            col_stem     = col_data["stem"],
            lines        = entry_lines,
            entry_type   = entry_type,
            catalogue_id = catalogue_id,
            confidence   = confidence,
        ))

    return entries


# ── Fragment stitching ────────────────────────────────────────────────────────

def make_stitched(frag: Entry, cont: Entry) -> Entry:
    """
    Combine a fragment (end of column N) with its continuation (start of column N+1).
    Try to extract a catalogue ID from the combined text.
    """
    stitched = Entry(
        col_stem     = frag.col_stem,
        col_stem_2   = cont.col_stem,
        lines        = frag.lines,
        lines_2      = cont.lines,
        entry_type   = "stitched",
        confidence   = "medium",
    )

    # If the continuation has a catalogue number, use it
    if cont.catalogue_id:
        stitched.catalogue_id = cont.catalogue_id
        stitched.confidence   = "high"
    else:
        # Try searching the combined lines for a standalone catalogue line
        cat_id = find_catalogue_in_entry(stitched.lines + stitched.lines_2)
        if cat_id:
            stitched.catalogue_id = cat_id
            stitched.confidence   = "high"

    return stitched


def _tok_starts_word(tok: str) -> bool:
    """
    Return True if a token looks like the start of a word rather than a number
    or dimension (e.g. "29", "5.2", "18x12").  Handles leading OCR punctuation
    (quotes, dashes) and hyphenated Ottoman compound words (AHD-İ, TALİ-İ).
    """
    return bool(re.search(r'[A-Za-zÜĞŞİÖÇüğşiöç]{2,}', tok))


def _parse_cat_int(cat_id: str) -> Optional[int]:
    """Parse a catalogue_id string to int, returning None for years or garbage."""
    try:
        n = int(re.match(r'\d+', cat_id).group())
        return None if 1200 <= n <= 2100 else n  # reject date-range values
    except (AttributeError, ValueError):
        return None


def stitch_fragments(
    ordered_columns: list[tuple[str, list[Entry]]]
) -> list[Entry]:
    """
    Walk columns in reading order.  When the last entry of column N is a
    fragment, stitch it with the first entry of column N+1 (unless that
    first entry is a BAK cross-reference, which is always a standalone entry).

    Sequence guard: tracks the last confirmed catalogue ID and skips a stitch
    when the continuation's ID would go backwards in the sequence (clear sign
    of a wrong stitch).  Suspicious forward jumps (> STITCH_SEQ_TOLERANCE)
    are kept but marked confidence="low" for review.
    """
    STITCH_SEQ_TOLERANCE = 5  # allow this many skipped IDs before flagging

    result: list[Entry] = []
    pending: Optional[Entry] = None
    last_int_id: Optional[int] = None   # last confirmed catalogue ID as int

    for _col_stem, entries in ordered_columns:
        if not entries:
            continue

        i = 0  # index into entries for this column

        if pending is not None:
            cont = entries[0] if entries else None

            # A column that opens with an ALL CAPS title is starting a brand-new
            # entry, not continuing the previous one — even if the previous column
            # left a fragment.  First token must contain 2+ consecutive letters so
            # dimension lines ("29 5.2 PL.") and OCR noise don't trigger a false
            # break.  Handles leading punctuation ('"AHKAM') and hyphenated words
            # (AHD-İ) that .isalpha() would wrongly reject.
            _cont_is_new_entry = (
                cont is not None
                and cont.lines
                and is_all_caps_title(cont.lines[0].text)
                and _tok_starts_word(cont.lines[0].text.split()[0])
            )

            # Sequence guard: if the continuation already has a catalogue ID and
            # that ID goes backwards relative to the running sequence, the
            # "fragment" was almost certainly a complete entry whose catalogue
            # number wasn't detected — don't stitch.
            _seq_blocks_stitch = False
            if cont is not None and cont.catalogue_id and last_int_id is not None:
                cont_int = _parse_cat_int(cont.catalogue_id)
                if cont_int is not None and cont_int < last_int_id - 1:
                    _seq_blocks_stitch = True

            if cont is not None and cont.entry_type != "cross_ref" \
                    and not _cont_is_new_entry and not _seq_blocks_stitch:
                # Normal continuation: stitch fragment with first entry of this column
                stitched = make_stitched(pending, cont)
                i = 1           # first entry consumed by stitching

                # Downgrade confidence when the stitch jumps further than expected
                if last_int_id is not None and stitched.catalogue_id:
                    stitch_int = _parse_cat_int(stitched.catalogue_id)
                    if stitch_int is not None and stitch_int > last_int_id + STITCH_SEQ_TOLERANCE:
                        stitched.confidence = "low"

                # Chain-stitch: if the stitched result still has no catalogue_id,
                # the continuation entry was itself just a fragment sliver (no
                # standalone number line).  Keep absorbing subsequent entries from
                # this column as long as they don't start a new ALL CAPS title —
                # those belong to the same cross-column entry.
                while not stitched.catalogue_id and i < len(entries):
                    nxt = entries[i]
                    # A genuine new entry always begins with an ALL CAPS title
                    # whose first token contains 2+ consecutive letters.
                    if nxt.lines and is_all_caps_title(nxt.lines[0].text):
                        if _tok_starts_word(nxt.lines[0].text.split()[0]):
                            break
                    # Absorb continuation lines
                    stitched.lines_2 = stitched.lines_2 + nxt.lines
                    if nxt.catalogue_id:
                        stitched.catalogue_id = nxt.catalogue_id
                        stitched.confidence   = "high"
                    i += 1

                # One final scan of all combined lines in case the number line
                # was absorbed but catalogue_id still not set
                if not stitched.catalogue_id:
                    cat_id = find_catalogue_in_entry(stitched.lines + stitched.lines_2)
                    if cat_id:
                        stitched.catalogue_id = cat_id
                        stitched.confidence   = "high"

                if stitched.catalogue_id:
                    n = _parse_cat_int(stitched.catalogue_id)
                    if n is not None:
                        last_int_id = n
                result.append(stitched)
                pending = None
            elif _cont_is_new_entry or _seq_blocks_stitch \
                    or (entries and cont.entry_type == "cross_ref"):
                # Next column opens with a brand-new entry, a sequence-blocked
                # stitch, or a BAK cross-reference — output the fragment as-is.
                result.append(pending)
                pending = None

        # All entries except the last — update running sequence as we go
        while i < len(entries) - 1:
            e = entries[i]
            if e.catalogue_id:
                n = _parse_cat_int(e.catalogue_id)
                if n is not None:
                    last_int_id = n
            result.append(e)
            i += 1

        # Last entry: hold as pending if it's a fragment
        if i < len(entries):
            last = entries[i]
            if last.entry_type == "fragment":
                pending = last
            else:
                if last.catalogue_id:
                    n = _parse_cat_int(last.catalogue_id)
                    if n is not None:
                        last_int_id = n
                result.append(last)

    if pending is not None:
        result.append(pending)

    return result


# ── Sequence validation ───────────────────────────────────────────────────────

def validate_sequence(entries: list[Entry]) -> None:
    """
    Check catalogue number sequence across entries (in order).
    Sets entry.sequence_flag; never modifies catalogue_id.

    Flags:
        duplicate     — exact same catalogue_id seen twice (e.g. two "101")
        out_of_order  — numeric position lower than previous
        large_gap     — jump > 20 (possible OCR misread or genuine skip)

    Letter-suffix entries (101A, 101B, …) are ordered as fractional positions:
        101  → 101.00
        101A → 101.01
        101B → 101.02
    This means 101 < 101A < 101B < 102, which is the correct reading order.
    """
    prev_id:  Optional[str]   = None
    prev_num: Optional[float] = None

    for entry in entries:
        if not entry.catalogue_id:
            continue
        m = re.match(r"(\d+)([A-Z])?", entry.catalogue_id)
        if not m:
            continue
        base   = int(m.group(1))
        letter = m.group(2) or ""
        num    = base + (ord(letter) - ord("A") + 1) * 0.01 if letter else float(base)

        if prev_num is not None:
            if entry.catalogue_id == prev_id:
                entry.sequence_flag = "duplicate"
            elif num < prev_num:
                entry.sequence_flag = "out_of_order"
            elif num - prev_num > 20:
                # Large gaps can be legitimate (skipped numbers exist) but
                # flag for awareness — could also be an OCR misread.
                entry.sequence_flag = "large_gap"

        prev_id  = entry.catalogue_id
        prev_num = num


# ── Diagnostics ───────────────────────────────────────────────────────────────

def write_diagnostics(entries: list[Entry], diag_dir: Path) -> None:
    """
    Write plain-text diagnostic files for dry-run inspection.
    Overwrites on each run (single-volume); call once per volume.
    """
    diag_dir.mkdir(parents=True, exist_ok=True)

    # ── seq flags ─────────────────────────────────────────────────────────────
    flagged = [e for e in entries if e.sequence_flag]
    if flagged:
        with open(diag_dir / "diag_seqflags.txt", "w", encoding="utf-8") as f:
            for e in flagged:
                preview = e.text[:100].replace("\n", " | ")
                f.write(f"{e.sequence_flag} | cat={e.catalogue_id} | {preview}\n")

    # ── fragments ─────────────────────────────────────────────────────────────
    frags = [e for e in entries if e.entry_type == "fragment"]
    if frags:
        with open(diag_dir / "diag_fragments.txt", "w", encoding="utf-8") as f:
            for e in frags:
                lines_text = "\n  ".join(l.text for l in e.lines)
                f.write(f"FRAGMENT [{e.col_stem}]\n  {lines_text}\n\n")

    # ── all entries (sample) ──────────────────────────────────────────────────
    with open(diag_dir / "diag_entries.txt", "w", encoding="utf-8") as f:
        for e in entries:
            flag_str = f" [{e.sequence_flag}]" if e.sequence_flag else ""
            f.write(f"{e.entry_type.upper()}{flag_str} [{e.col_stem}]"
                    f" cat={e.catalogue_id}\n")
            for l in e.lines:
                f.write(f"  {l.text}\n")
            f.write("\n")


# ── Image cropping and review cards ──────────────────────────────────────────

def _pad_to_width(img: np.ndarray, w: int) -> np.ndarray:
    if img.shape[1] < w:
        return cv2.copyMakeBorder(
            img, 0, 0, 0, w - img.shape[1],
            cv2.BORDER_CONSTANT, value=255,
        )
    return img


def _col_order_key(col_stem: str) -> tuple:
    """Sort key: left-to-right reading order across a spread.
    Stem format: V_P{page_num}_{page_side}_{col_side}"""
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


def stitch_images(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    w = max(img_a.shape[1], img_b.shape[1])
    return np.vstack([_pad_to_width(img_a, w), _pad_to_width(img_b, w)])


def save_review_card(
    img_a: np.ndarray, img_b: np.ndarray,
    stitched: np.ndarray, stem: str, review_dir: Path,
) -> None:
    """Save a three-panel review card: Fragment 1 | Fragment 2 / Stitched."""
    review_dir.mkdir(parents=True, exist_ok=True)
    W = 600

    def resize_w(img: np.ndarray) -> np.ndarray:
        h = int(img.shape[0] * W / img.shape[1])
        return cv2.resize(img, (W, h), interpolation=cv2.INTER_AREA)

    def label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        cv2.putText(out, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 180), 1, cv2.LINE_AA)
        return out

    pa = label(resize_w(img_a), "Fragment 1")
    pb = label(resize_w(img_b), "Fragment 2")
    ps = label(resize_w(stitched), "Stitched")

    sep = np.full((max(pa.shape[0], pb.shape[0]), 4, 3), 200, dtype=np.uint8)

    def pad_h(img: np.ndarray, h: int) -> np.ndarray:
        if img.shape[0] < h:
            return cv2.copyMakeBorder(
                img, 0, h - img.shape[0], 0, 0,
                cv2.BORDER_CONSTANT, value=255,
            )
        return img

    mh   = max(pa.shape[0], pb.shape[0])
    row1 = np.hstack([pad_h(pa, mh), sep, pad_h(pb, mh)])
    # Resize stitched panel to match row1 width (row1 = two 600px panels + sep)
    tw   = row1.shape[1]
    th   = int(ps.shape[0] * tw / ps.shape[1])
    ps   = cv2.resize(ps, (tw, th), interpolation=cv2.INTER_AREA)
    card = np.vstack([row1,
                      np.full((4, row1.shape[1], 3), 200, dtype=np.uint8),
                      ps])
    cv2.imwrite(str(review_dir / f"{stem}.png"), card)


def crop_entry(
    entry: Entry,
    col_images: dict[str, np.ndarray],
    out_dir: Path,
    entry_num: int,
    review_dir: Path,
    dry_run: bool,
) -> str:
    """
    Crop the entry image, save it, and (for stitched entries) save a review card.
    Returns the output filename (stem only) or "" on failure.
    """
    fname = f"{entry.col_stem}_E_{entry_num:05d}.png"

    if dry_run:
        return fname

    out_dir.mkdir(parents=True, exist_ok=True)

    img1 = col_images.get(entry.col_stem)

    if entry.entry_type == "stitched":
        img2 = col_images.get(entry.col_stem_2)

        crop1 = None
        if img1 is not None and entry.lines:
            y1 = max(0, entry.y1 - PADDING)
            y2 = min(img1.shape[0], entry.y2 + PADDING)
            crop1 = img1[y1:y2, :]

        crop2 = None
        if img2 is not None and entry.lines_2:
            y1 = max(0, entry.y1_2 - PADDING)
            y2 = min(img2.shape[0], entry.y2_2 + PADDING)
            crop2 = img2[y1:y2, :]

        if crop1 is None and crop2 is None:
            return ""
        elif crop1 is None:
            crop = crop2
        elif crop2 is None:
            crop = crop1
        else:
            # Ensure left-to-right reading order: swap if col_stem_2 sorts earlier
            if _col_order_key(entry.col_stem_2) < _col_order_key(entry.col_stem):
                crop1, crop2 = crop2, crop1
            crop = stitch_images(crop1, crop2)
            stem = fname.replace(".png", "")
            save_review_card(crop1, crop2, crop, stem, review_dir)
    else:
        if img1 is None or not entry.lines:
            return ""
        y1   = max(0, entry.y1 - PADDING)
        y2   = min(img1.shape[0], entry.y2 + PADDING)
        crop = img1[y1:y2, :]

    if crop is None or crop.size == 0:
        return ""

    cv2.imwrite(str(out_dir / fname), crop)

    # Sidecar JSON — stores raw OCR lines with bboxes so the entry can be
    # re-segmented later without re-running Tesseract.
    sidecar = {
        "col_stem":   entry.col_stem,
        "col_stem_2": entry.col_stem_2,
        "entry_type": entry.entry_type,
        "catalogue_id": entry.catalogue_id,
        "lines": [{"bbox": l.bbox, "text": l.text} for l in entry.lines],
        "lines_2": [{"bbox": l.bbox, "text": l.text} for l in entry.lines_2],
    }
    sidecar_path = out_dir / fname.replace(".png", ".json")
    sidecar_path.write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return fname


# ── Reading order ─────────────────────────────────────────────────────────────

def column_sort_key(stem: str) -> tuple:
    """
    Return a sort key for reading order.
    V_P001_L_L → (1, 0, 0)   (spread 1, left page, left column)
    V_P001_R_R → (1, 1, 1)   (spread 1, right page, right column)
    """
    m = _COL_STEM_RE.match(stem)
    if not m:
        return (0, 0, 0)
    spread = int(m.group(1))
    side   = 0 if m.group(2) == "L" else 1
    col    = 0 if m.group(3) == "L" else 1
    return (spread, side, col)


def stem_to_location(stem: str) -> dict:
    """Extract page_num, page_side, column from a column stem."""
    m = _COL_STEM_RE.match(stem)
    if not m:
        return {}
    return {
        "page_num":  int(m.group(1)),
        "page_side": m.group(2),
        "column":    m.group(3),
    }


# ── Volume processing ─────────────────────────────────────────────────────────

def process_volume(
    vol: int,
    output_base: Path,
    ocr_dir: Path,
    split_ratio: float,
    dry_run: bool,
    col_start: int = 0,
    col_end: int | None = None,
    resume: bool = False,
    use_corrections: bool = False,
    force_override: bool = False,
) -> pd.DataFrame:
    col_dir    = output_base / str(vol) / "columns"
    entries_dir = output_base / str(vol) / "entries"
    review_dir  = output_base / "review" / "stitched" / str(vol)
    vol_ocr_dir = ocr_dir / str(vol)

    if not vol_ocr_dir.exists():
        log.warning(f"Volume {vol}: OCR data not found at {vol_ocr_dir} — "
                    f"run ocr_columns.py first")
        return pd.DataFrame()

    # Correction guard
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT))
        from lib.corrections import guard_column as _guard
    except ImportError:
        _guard = None

    # Discover and sort column JSON files, then apply slice
    json_files = sorted(vol_ocr_dir.glob("*.json"),
                        key=lambda p: column_sort_key(p.stem))
    json_files = json_files[col_start:col_end]
    if not json_files:
        log.warning(f"Volume {vol}: no OCR JSON files found in {vol_ocr_dir}")
        return pd.DataFrame()

    slice_desc = f" cols {col_start}–{col_start + len(json_files) - 1}" if (col_start or col_end) else ""
    log.info(f"  Volume {vol}: {len(json_files)} columns{slice_desc}")

    # ── Pass 1: segment each column ──────────────────────────────────────────
    per_column: list[tuple[str, list[Entry]]] = []
    for jf in tqdm(json_files, desc=f"  Vol {vol} segment", leave=False):
        # Apply correction guard
        if _guard is not None and not dry_run:
            action = _guard(jf.stem, vol, use_corrections, force_override)
            if action == "skip":
                log.info(f"  Skipping corrected column: {jf.stem}")
                continue
        try:
            with open(jf, encoding="utf-8-sig") as f:
                col_data = json.load(f)
        except (json.JSONDecodeError, ValueError):
            log.warning(f"  Skipping corrupt/empty JSON: {jf.name} "
                        f"— re-run ocr_columns.py to regenerate")
            continue
        entries = segment_column(col_data, split_ratio)
        per_column.append((jf.stem, entries))

    # ── Pass 2: stitch fragments ──────────────────────────────────────────────
    all_entries = stitch_fragments(per_column)

    # ── Pass 3: sequence validation ───────────────────────────────────────────
    validate_sequence(all_entries)

    # ── Pass 4: crop and save ─────────────────────────────────────────────────
    # Determine which column images are needed.
    # In resume mode, skip loading images for columns whose entries are all done.
    if resume and not dry_run:
        _pre: dict[str, int] = {}
        needed_stems: set[str] = set()
        for e in all_entries:
            _pre[e.col_stem] = _pre.get(e.col_stem, 0) + 1
            expected = entries_dir / f"{e.col_stem}_E_{_pre[e.col_stem]:05d}.png"
            if not expected.exists():
                needed_stems.add(e.col_stem)
                if e.col_stem_2:
                    needed_stems.add(e.col_stem_2)
        skipped_up_front = sum(1 for e in all_entries
                                if f"{e.col_stem}_E_" not in str(needed_stems))
    else:
        needed_stems = {e.col_stem for e in all_entries}
        needed_stems.update(e.col_stem_2 for e in all_entries if e.col_stem_2)

    col_images: dict[str, np.ndarray] = {}
    if not dry_run:
        for stem in needed_stems:
            img_path = col_dir / f"{stem}.png"
            img = cv2.imread(str(img_path))
            if img is not None:
                col_images[stem] = img
            else:
                log.warning(f"  Could not load column image: {img_path.name}")

    # Counter per column stem for entry numbering
    col_counters: dict[str, int] = {}
    rows = []

    for entry in tqdm(all_entries, desc=f"  Vol {vol} crop", leave=False):
        col_counters[entry.col_stem] = col_counters.get(entry.col_stem, 0) + 1
        entry_num = col_counters[entry.col_stem]

        expected_fname = f"{entry.col_stem}_E_{entry_num:05d}.png"
        if resume and not dry_run and (entries_dir / expected_fname).exists():
            fname = expected_fname
        else:
            fname = crop_entry(
                entry, col_images, entries_dir, entry_num, review_dir, dry_run
            )

        loc = stem_to_location(entry.col_stem)
        rows.append({
            # ── Identity ─────────────────────────────────────────────────────
            "filename":               fname,
            "volume":                 vol,
            "page_num":               loc.get("page_num"),
            "page_side":              loc.get("page_side"),
            "column":                 loc.get("column"),
            "col_stem":               entry.col_stem,
            "entry_num":              entry_num,
            # ── Pixel bounds (primary column) — needed for re-crop/review ───
            "y1":                     entry.y1,
            "y2":                     entry.y2,
            # ── Pixel bounds (second column, stitched entries only) ──────────
            "col_stem_2":             entry.col_stem_2,
            "y1_2":                   entry.y1_2,
            "y2_2":                   entry.y2_2,
            # ── OCR content ─────────────────────────────────────────────────
            "ocr_text":               entry.text,
            "ocr_length":             len(entry.text),
            "line_count":             len(entry.lines) + len(entry.lines_2),
            # ── Classification ───────────────────────────────────────────────
            "catalogue_id":           entry.catalogue_id,
            "entry_type":             entry.entry_type,
            "confidence":             entry.confidence,
            "sequence_flag":          entry.sequence_flag,
            "is_stitched":            entry.entry_type == "stitched",
            "source_col_2":           entry.col_stem_2,   # kept for back-compat
            "is_cross_reference":     entry.entry_type == "cross_ref",
        })

    df = pd.DataFrame(rows)
    log.info(f"  Volume {vol}: {len(df)} entries detected")
    if not df.empty:
        log.info(f"    normal:      {(df['entry_type'] == 'normal').sum()}")
        log.info(f"    cross_ref:   {(df['entry_type'] == 'cross_ref').sum()}")
        log.info(f"    stitched:    {(df['entry_type'] == 'stitched').sum()}")
        log.info(f"    fragment:    {(df['entry_type'] == 'fragment').sum()}")
        flagged = df[df['sequence_flag'] != '']
        if not flagged.empty:
            log.info(f"    seq flags:   {len(flagged)}")
            for ftype in ("duplicate", "out_of_order", "large_gap"):
                n = (flagged['sequence_flag'] == ftype).sum()
                if n:
                    log.info(f"      {ftype}: {n}")
        review = (df['is_stitched']).sum()
        if review and not dry_run:
            log.info(f"    review cards → {review_dir}")

    if dry_run and not df.empty:
        diag_dir = ROOT / "data"
        write_diagnostics(all_entries, diag_dir)
        log.info(f"    diagnostics  → {diag_dir}")

    return df


def _vol_worker(args: tuple) -> int:
    """Process one volume (or slice) and write its CSV. Returns entry count."""
    vol, output_base, ocr_dir, split_ratio, dry_run, tess_cmd, tessdata, \
        col_start, col_end, part, n_parts, resume, use_corrections, force_override = args
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
    df = process_volume(vol, Path(output_base), Path(ocr_dir), split_ratio, dry_run,
                        col_start=col_start, col_end=col_end, resume=resume,
                        use_corrections=use_corrections, force_override=force_override)
    if not df.empty and not dry_run:
        suffix = f"_p{part:02d}" if n_parts > 1 else ""
        csv_path = Path(output_base) / f"ocr_vol{vol}{suffix}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        log.info(f"  CSV → {csv_path.name}")
    return len(df)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Segment bibliographic entries from column OCR data"
    )
    parser.add_argument("--volumes", type=int, nargs="+", default=None)
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--split-ratio", type=float, default=None,
                        help="Gap threshold as multiple of median line gap "
                             "(default from config or 1.5)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Detect entries but do not write crops or CSV")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel jobs (default: 1; --dry-run always uses 1)")
    parser.add_argument("--parts", type=int, default=1,
                        help="Split each volume into N column-slices "
                             "(e.g. --parts 2 --workers 10 gives 10 parallel jobs across 5 volumes)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip entry images that already exist on disk")
    parser.add_argument("--use-corrections", action="store_true",
                        help="Skip columns that have applied human corrections")
    parser.add_argument("--force-override", action="store_true",
                        help="Overwrite columns even if they have applied corrections")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    tessdata = cfg.get("tessdata_prefix", "")
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata
    tess_cmd = cfg.get("tesseract_cmd", "")
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd

    output_base = ROOT / cfg["output_base_dir"]
    ocr_dir     = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")
    volumes     = args.volumes or cfg.get("volumes", [1, 2, 3, 4, 5])
    split_ratio = (args.split_ratio
                   if args.split_ratio is not None
                   else cfg.get("entry_split_ratio", 1.5))

    workers = 1 if args.dry_run else args.workers
    parts   = 1 if args.dry_run else args.parts

    log.info("=" * 60)
    log.info("SEGMENT ENTRIES")
    log.info(f"  Volumes:     {volumes}")
    log.info(f"  Workers:     {workers}  |  Parts per volume: {parts}")
    log.info(f"  Split ratio: {split_ratio}")
    if args.resume:
        log.info("  RESUME — existing entry images will be skipped")
    if args.dry_run:
        log.info("  DRY RUN — no files will be written")
    log.info("=" * 60)

    # Clear stale review cards before starting (not in dry-run or resume mode)
    if not args.dry_run and not args.resume:
        for vol in volumes:
            review_dir = output_base / "review" / "stitched" / str(vol)
            if review_dir.exists():
                shutil.rmtree(review_dir)
                log.info(f"  Cleared stale review cards: {review_dir}")

    # Build one args-tuple per (volume, part), discovering column counts upfront
    vol_args = []
    for vol in volumes:
        vol_ocr_dir = ocr_dir / str(vol)
        n_cols = len(sorted(vol_ocr_dir.glob("*.json"))) if vol_ocr_dir.exists() else 0
        slice_size = max(1, n_cols // parts)
        for part in range(parts):
            col_start = part * slice_size
            col_end   = col_start + slice_size if part < parts - 1 else n_cols
            vol_args.append((
                vol, str(output_base), str(ocr_dir), split_ratio, args.dry_run,
                tess_cmd, tessdata, col_start, col_end, part, parts, args.resume,
                args.use_corrections, args.force_override,
            ))

    if workers == 1:
        for va in vol_args:
            label = f"Volume {va[0]}" + (f" part {va[9]}" if parts > 1 else "")
            log.info(f"\n{label}")
            _vol_worker(va)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_vol_worker, va): (va[0], va[9]) for va in vol_args}
            for future in concurrent.futures.as_completed(futures):
                vol, part = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    log.error(f"  Volume {vol} part {part} failed: {exc}")

    # Merge per-part CSVs into final per-volume CSV
    if parts > 1 and not args.dry_run:
        log.info("\nMerging part CSVs…")
        for vol in volumes:
            part_paths = sorted(output_base.glob(f"ocr_vol{vol}_p*.csv"))
            if not part_paths:
                continue
            merged = pd.concat(
                [pd.read_csv(p, encoding="utf-8-sig") for p in part_paths],
                ignore_index=True,
            )
            merged.sort_values(
                ["page_num", "page_side", "column", "entry_num"],
                inplace=True, ignore_index=True,
            )
            final = output_base / f"ocr_vol{vol}.csv"
            merged.to_csv(final, index=False, encoding="utf-8-sig")
            log.info(f"  Vol {vol}: {len(part_paths)} parts → {final.name} ({len(merged)} rows)")
            for p in part_paths:
                p.unlink()

    log.info("\n" + "=" * 60)
    log.info("SEGMENT ENTRIES complete")
    log.info("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
