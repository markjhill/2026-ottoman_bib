#!/usr/bin/env python3
"""
Detect poorly-cropped column images by scanning OCR word bboxes for
edge clipping, then produce a re-crop worklist.

A "clipped" column is one where OCR words touch or overflow the image
boundary — the YOLO crop sliced through text rather than white margin.

Detection signals (per column):
  • right_clip  — word x2 ≥ column_width  - EDGE_PX
  • left_clip   — word x1 ≤ EDGE_PX
  • Only words with confidence ≥ MIN_CONF are counted (filters noise).

A column is flagged when the clip ratio (clipped high-conf words /
total high-conf words) exceeds CLIP_THRESHOLD on either side.

Usage:
    python 02_ocr/check_column_clips.py --volumes 1 2 3 4 5
    python 02_ocr/check_column_clips.py --volumes 2 --threshold 0.03

Output:
    data/clip_report.csv       — all columns with clip scores
    data/clip_worklist.txt     — one col_stem per line, flagged columns only
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT     = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

EDGE_PX        = 3     # pixels from edge counted as "touching"
MIN_CONF       = 40    # minimum Tesseract word confidence to count
CLIP_THRESHOLD = 0.04  # >4 % of qualified words clipped → flag column


def score_column(col_json: dict) -> dict:
    """
    Return clip statistics for one column OCR JSON.
    """
    w = col_json["width"]
    right_clip = left_clip = total_qual = 0

    for line in col_json.get("lines", []):
        for word in line.get("words", []):
            if word.get("conf", -1) < MIN_CONF:
                continue
            total_qual += 1
            bx1, _, bx2, _ = word["bbox"]
            if bx2 >= w - EDGE_PX:
                right_clip += 1
            if bx1 <= EDGE_PX:
                left_clip += 1

    denom = max(total_qual, 1)
    return {
        "total_qual_words": total_qual,
        "right_clips":      right_clip,
        "left_clips":       left_clip,
        "right_ratio":      round(right_clip / denom, 4),
        "left_ratio":       round(left_clip  / denom, 4),
        # Only flag on right_ratio.  Left-ratio is unreliable: the right
        # column (_R) of any page is cropped right at the column boundary,
        # so its text legitimately starts at x≈0 — not a crop error.
        "flagged":          right_clip / denom > CLIP_THRESHOLD,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Detect clipped column images from OCR word bboxes"
    )
    parser.add_argument("--volumes",   type=int, nargs="+", default=None)
    parser.add_argument("--threshold", type=float, default=CLIP_THRESHOLD,
                        help=f"Clip ratio threshold (default {CLIP_THRESHOLD})")
    parser.add_argument("--config",    default=str(ROOT / "config/pipeline_config.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ocr_dir = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")
    volumes = args.volumes or cfg.get("volumes", [1, 2, 3, 4, 5])
    threshold = args.threshold

    report_path   = ROOT / "data" / "clip_report.csv"
    worklist_path = ROOT / "data" / "clip_worklist.txt"
    (ROOT / "data").mkdir(parents=True, exist_ok=True)

    csv_rows  = []
    worklist  = []

    for vol in volumes:
        vol_dir = ocr_dir / str(vol)
        if not vol_dir.exists():
            log.warning(f"Volume {vol}: OCR directory not found: {vol_dir}")
            continue

        jsons = sorted(vol_dir.glob("*.json"))
        log.info(f"Volume {vol}: {len(jsons)} columns")

        flagged = 0
        for jpath in jsons:
            try:
                col = json.loads(jpath.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning(f"  Could not read {jpath.name}: {e}")
                continue

            stats = score_column(col)
            stem  = jpath.stem

            if stats["right_ratio"] > threshold:
                stats["flagged"] = True
                worklist.append(f"{vol}:{stem}")
                flagged += 1

            csv_rows.append({
                "volume":       vol,
                "col_stem":     stem,
                "total_words":  stats["total_qual_words"],
                "right_clips":  stats["right_clips"],
                "left_clips":   stats["left_clips"],
                "right_ratio":  stats["right_ratio"],
                "left_ratio":   stats["left_ratio"],
                "flagged":      stats["flagged"],
            })

        log.info(f"  Volume {vol}: {flagged} columns flagged")

    # Write CSV report
    fieldnames = ["volume","col_stem","total_words","right_clips","left_clips",
                  "right_ratio","left_ratio","flagged"]
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write plain worklist (one stem per line)
    with open(worklist_path, "w", encoding="utf-8") as f:
        f.write("\n".join(worklist) + "\n")

    log.info("=" * 60)
    log.info(f"Total flagged: {len(worklist)} columns across volumes {volumes}")
    log.info(f"Report:    {report_path}")
    log.info(f"Worklist:  {worklist_path}")
    log.info("=" * 60)
    log.info("Next steps:")
    log.info("  1. Review flagged crops in output/{vol}/columns/")
    log.info("  2. Manually re-crop bad columns (replace the PNG)")
    log.info("  3. python 02_ocr/recrop_flagged.py --worklist data/clip_worklist.txt")


if __name__ == "__main__":
    sys.exit(main())
