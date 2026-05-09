#!/usr/bin/env python3
"""
Stage 02 — Reconstruct: stitch cross-segment entries and flag cross-references.

Reads the OCR CSV produced by ocr.py and addresses two problems:

1. Cross-segment entries — bibliographic records split across a column or
   page boundary. Detected because every complete entry ends with a
   catalogue ID: a standalone number with optional letter suffix.
   Fragments are stitched into a single image and re-OCR'd.

2. Cross-references — entries whose text is only "BAK. <title>" with no
   publication block. Flagged with is_cross_reference = True.

Entries that were stitched with lower confidence are written to
output/review/stitched/ as image cards for human approval before parsing.

Usage:
    python 02_ocr/reconstruct.py --volumes 1 2 3 4 5
    python 02_ocr/reconstruct.py --volumes 1 --dry-run
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract
import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent

# ── Patterns ──────────────────────────────────────────────────────────────────

# Catalogue ID at end of text: standalone number, optional letter suffix
# e.g. "1234", "1234 A", "1234/M."
_CATALOGUE_ID_END = re.compile(
    r'\b(\d{1,5})\s*([A-Z])?\s*(?:/[A-Z]\.?)?\s*$',
    re.MULTILINE,
)

# Cross-reference: "BAK." or "BAK " near the start of the OCR text
_CROSSREF = re.compile(r'(?i)^\s*(?:\S+\s+)?BAK[\.\s]')

# Rough publication-block presence: a 4-digit year
_HAS_DATE = re.compile(r'\b1[0-9]{3}\b')


# ── Helpers ───────────────────────────────────────────────────────────────────

def has_catalogue_id_end(text: str) -> bool:
    """Return True if the OCR text ends with a catalogue ID pattern."""
    if not text:
        return False
    # Look in the last 30 characters only
    return bool(_CATALOGUE_ID_END.search(text[-30:]))


def is_pure_crossref(text: str) -> bool:
    """Return True if the entry is a BAK. cross-reference with no publication data."""
    if not text:
        return False
    return bool(_CROSSREF.match(text)) and not bool(_HAS_DATE.search(text))


def extract_referenced_title(text: str) -> str:
    """Extract the title being referenced in a BAK. entry."""
    # Strip the leading BAK. and any preceding word (e.g. an alternate title)
    m = re.search(r'(?i)BAK[\.\s]+(.+?)(?:\n|$)', text)
    if m:
        return m.group(1).strip()
    return ""


def stitch_images(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Stack two images vertically, padding widths to match."""
    w = max(img_a.shape[1], img_b.shape[1])

    def pad(img):
        if img.shape[1] < w:
            pad_w = w - img.shape[1]
            return cv2.copyMakeBorder(img, 0, 0, 0, pad_w,
                                      cv2.BORDER_CONSTANT, value=255)
        return img

    return np.vstack([pad(img_a), pad(img_b)])


def ocr_image(img: np.ndarray) -> str:
    try:
        return pytesseract.image_to_string(img, lang="tur", config="--psm 6").strip()
    except Exception as e:
        log.error(f"OCR error: {e}")
        return ""


def save_review_card(img_a: np.ndarray, img_b: np.ndarray,
                     stitched: np.ndarray, stem: str, review_dir: Path):
    """Save a three-panel image card for human review."""
    review_dir.mkdir(parents=True, exist_ok=True)

    # Resize all to same width for display
    w = 600
    def resize_w(img):
        h = int(img.shape[0] * w / img.shape[1])
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    panel_a = resize_w(img_a)
    panel_b = resize_w(img_b)
    panel_s = resize_w(stitched)

    # Labels
    def label(img, text):
        out = img.copy()
        cv2.putText(out, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 180), 1, cv2.LINE_AA)
        return out

    panel_a = label(panel_a, "Fragment 1")
    panel_b = label(panel_b, "Fragment 2")
    panel_s = label(panel_s, "Stitched (re-OCR'd)")

    # Separator
    sep = np.full((max(panel_a.shape[0], panel_b.shape[0]), 4, 3), 200, dtype=np.uint8)

    # Pad to same height before hstack
    max_h = max(panel_a.shape[0], panel_b.shape[0])
    def pad_h(img, h):
        if img.shape[0] < h:
            return cv2.copyMakeBorder(img, 0, h - img.shape[0], 0, 0,
                                      cv2.BORDER_CONSTANT, value=255)
        return img

    row1 = np.hstack([pad_h(panel_a, max_h), sep, pad_h(panel_b, max_h)])
    card = np.vstack([row1, np.full((4, row1.shape[1], 3), 200, dtype=np.uint8), panel_s])

    cv2.imwrite(str(review_dir / f"{stem}.png"), card)


# ── Core logic ────────────────────────────────────────────────────────────────

def reconstruct_volume(volume: int, output_base: Path, dry_run: bool) -> dict:
    csv_path   = output_base / f"ocr_vol{volume}.csv"
    review_dir = output_base / "review" / "stitched" / str(volume)
    entries_dir = output_base / str(volume) / "entries"

    if not csv_path.exists():
        log.warning(f"Volume {volume}: OCR CSV not found: {csv_path} — run ocr.py first")
        return {}

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    # Add new columns if absent
    for col, default in [
        ("is_stitched",          False),
        ("source_images",        ""),
        ("stitch_confidence",    ""),
        ("is_cross_reference",   False),
        ("referenced_title",     ""),
        ("referenced_catalogue_id", ""),
    ]:
        if col not in df.columns:
            df[col] = default

    # Sort into reading order
    df = df.sort_values(
        ["page_num", "page_side", "column", "entry_num"],
        na_position="last"
    ).reset_index(drop=True)

    stats = dict(fragments=0, stitched=0, review_needed=0, crossrefs=0)

    # ── Cross-reference detection ─────────────────────────────────────────────
    log.info(f"  Volume {volume}: detecting cross-references …")
    for idx, row in df.iterrows():
        text = str(row.get("ocr_text", "") or "")
        if is_pure_crossref(text):
            df.at[idx, "is_cross_reference"] = True
            df.at[idx, "referenced_title"]   = extract_referenced_title(text)
            stats["crossrefs"] += 1

    # ── Cross-segment detection and stitching ─────────────────────────────────
    log.info(f"  Volume {volume}: detecting cross-segment fragments …")

    rows_to_drop = set()
    rows_to_add  = []

    i = 0
    while i < len(df):
        row = df.iloc[i]
        text = str(row.get("ocr_text", "") or "")

        if has_catalogue_id_end(text) or row.get("is_cross_reference"):
            i += 1
            continue

        # This row looks like a fragment — try to pair with the next row
        if i + 1 >= len(df):
            i += 1
            continue

        next_row = df.iloc[i + 1]
        next_text = str(next_row.get("ocr_text", "") or "")

        # Heuristic: next entry also lacks a title-opening pattern
        # (doesn't start with 2+ consecutive uppercase words)
        next_starts_new = bool(re.match(r'^[A-ZÜĞŞIÖ]{2,}', next_text.strip()))

        if next_starts_new:
            # Next row looks like a new entry, not a continuation
            i += 1
            continue

        stats["fragments"] += 1

        # Load both images
        img_path_a = entries_dir / row["filename"]
        img_path_b = entries_dir / next_row["filename"]

        img_a = cv2.imread(str(img_path_a)) if img_path_a.exists() else None
        img_b = cv2.imread(str(img_path_b)) if img_path_b.exists() else None

        if img_a is None or img_b is None:
            log.warning(f"    Could not load images for stitching: "
                        f"{row['filename']} + {next_row['filename']}")
            i += 1
            continue

        if dry_run:
            log.info(f"    [DRY RUN] Would stitch: {row['filename']} + {next_row['filename']}")
            i += 2
            stats["stitched"] += 1
            continue

        # Stitch and re-OCR
        stitched_img = stitch_images(img_a, img_b)
        stitched_text = ocr_image(stitched_img)

        # Confidence: high if stitched text now ends with catalogue ID
        confidence = "auto" if has_catalogue_id_end(stitched_text) else "review"

        stem = f"{row['filename'].replace('.png', '')}__stitched"

        # Save stitched image alongside entries for downstream use
        stitched_path = entries_dir / f"{stem}.png"
        cv2.imwrite(str(stitched_path), stitched_img)

        if confidence == "review":
            save_review_card(img_a, img_b, stitched_img, stem, review_dir)
            stats["review_needed"] += 1

        # Build merged row from the first fragment, update fields
        merged = row.to_dict()
        merged["filename"]           = f"{stem}.png"
        merged["ocr_text"]           = stitched_text
        merged["ocr_length"]         = len(stitched_text)
        merged["is_stitched"]        = True
        merged["source_images"]      = json.dumps([row["filename"], next_row["filename"]])
        merged["stitch_confidence"]  = confidence

        rows_to_drop.add(i)
        rows_to_drop.add(i + 1)
        rows_to_add.append(merged)

        stats["stitched"] += 1
        i += 2

    # Apply changes
    if rows_to_drop:
        df = df.drop(index=list(rows_to_drop))

    if rows_to_add:
        df = pd.concat([df, pd.DataFrame(rows_to_add)], ignore_index=True)

    # Re-sort
    df = df.sort_values(
        ["page_num", "page_side", "column", "entry_num"],
        na_position="last"
    ).reset_index(drop=True)

    if not dry_run:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        log.info(f"  Volume {volume}: CSV updated → {csv_path}")

    return stats


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stitch cross-segment entries and flag cross-references"
    )
    parser.add_argument("--volumes", type=int, nargs="+", required=True)
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be stitched without modifying files")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_base = ROOT / cfg["output_base_dir"]

    tessdata = cfg.get("tessdata_prefix", "")
    if tessdata:
        import os
        os.environ["TESSDATA_PREFIX"] = tessdata

    log.info("=" * 60)
    log.info("RECONSTRUCT — cross-segment stitching + cross-reference detection")
    if args.dry_run:
        log.info("  DRY RUN — no files will be modified")
    log.info(f"  Volumes: {args.volumes}")
    log.info("=" * 60)

    total = dict(fragments=0, stitched=0, review_needed=0, crossrefs=0)

    for vol in args.volumes:
        log.info(f"\nVolume {vol}")
        stats = reconstruct_volume(vol, output_base, args.dry_run)
        for k in total:
            total[k] += stats.get(k, 0)
        log.info(f"  Fragments detected: {stats.get('fragments', 0)}")
        log.info(f"  Stitched:           {stats.get('stitched', 0)}")
        log.info(f"  Needs review:       {stats.get('review_needed', 0)}")
        log.info(f"  Cross-references:   {stats.get('crossrefs', 0)}")

    log.info("\n" + "=" * 60)
    log.info("RECONSTRUCT complete")
    log.info(f"  Total fragments:     {total['fragments']}")
    log.info(f"  Total stitched:      {total['stitched']}")
    log.info(f"  Needs human review:  {total['review_needed']}")
    log.info(f"  Cross-references:    {total['crossrefs']}")
    if total["review_needed"]:
        review_dir = output_base / "review" / "stitched"
        log.info(f"\n  Review cards: {review_dir}")
        log.info("  Inspect these before running the parse stage.")
    log.info("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
