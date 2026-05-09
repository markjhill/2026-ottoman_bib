#!/usr/bin/env python3
"""
Validate page segmentation output and flag suspect images.

Two modes:
  --level pages   — flags size outliers and extra detections per spread
  --level columns — flags pages that produced only 0 or 1 column image(s)

Writes (or updates) data/page_review/suspects.json.
Existing resolved entries (status != 'pending') are never overwritten —
only new suspects are appended.

Usage:
    python 01_segment/validate_pages.py --level pages   --volumes 1 2 3 4 5
    python 01_segment/validate_pages.py --level columns --volumes 1 2 3 4 5
    python 01_segment/validate_pages.py --level pages   --threshold 0.70
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
REPORT_PATH = ROOT / "data" / "page_review" / "suspects.json"

# Default threshold: flag pages whose width OR height is below this
# fraction of the volume median.
DEFAULT_THRESHOLD = 0.75

# Page filenames: V_P{spread}_{label}.png  where label is normally L or R
PAGE_RE       = re.compile(r"^V_P(\d{3})_(.+)\.png$")
VALID_LABELS  = {"L", "R"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def image_wh(path: Path):
    """Return (width, height) of a PNG, or (None, None) on error."""
    img = cv2.imread(str(path))
    if img is None:
        return None, None
    h, w = img.shape[:2]
    return w, h


def load_report():
    if REPORT_PATH.exists():
        with open(REPORT_PATH) as f:
            return json.load(f)
    return []


def save_report(suspects: list):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(suspects, f, indent=2)
    log.info(f"Report → {REPORT_PATH}")


def merge(existing: list, new: list):
    """
    Append new suspects that aren't already in the report.
    Never overwrites resolved (non-pending) entries.
    Returns (merged list, count of newly added items).
    """
    seen_paths = {s["path"] for s in existing}
    added = 0
    for s in new:
        if s["path"] not in seen_paths:
            existing.append(s)
            seen_paths.add(s["path"])
            added += 1
    return existing, added


# ── Level: pages ─────────────────────────────────────────────────────────────

def check_pages(volumes: list, output_base: Path, threshold: float) -> list:
    """
    Scan pages/ for:
      - extra_detection : label is not L or R (YOLO found a 3rd+ box)
      - size_outlier    : width or height < threshold × volume median
    """
    suspects = []

    for vol in volumes:
        pages_dir   = output_base / str(vol) / "pages"
        spreads_dir = output_base / str(vol) / "spreads"

        if not pages_dir.exists():
            log.warning(f"Vol {vol}: pages/ not found — skipping")
            continue

        page_files = sorted(pages_dir.glob("*.png"))
        if not page_files:
            log.warning(f"Vol {vol}: no page images found")
            continue

        # Measure all pages to compute median dimensions
        sizes = {}
        for p in page_files:
            w, h = image_wh(p)
            if w:
                sizes[p] = (w, h)

        if not sizes:
            continue

        all_w = [w for w, _ in sizes.values()]
        all_h = [h for _, h in sizes.values()]
        med_w = int(np.median(all_w))
        med_h = int(np.median(all_h))
        log.info(f"Vol {vol}: {len(page_files)} pages  |  median {med_w}×{med_h}px")

        # Group by spread number to detect extra detections
        by_spread: dict[str, list] = {}
        for p in page_files:
            m = PAGE_RE.match(p.name)
            if m:
                by_spread.setdefault(m.group(1), []).append((m.group(2), p))

        for spread_num, pages in sorted(by_spread.items()):
            spread_path = spreads_dir / f"S{spread_num}.png"
            spread_str  = str(spread_path) if spread_path.exists() else None

            for label, p in pages:
                w, h = sizes.get(p, (None, None))

                # ── Extra detection ──────────────────────────────────────
                if label not in VALID_LABELS:
                    suspects.append({
                        "vol":           vol,
                        "path":          str(p),
                        "spread":        f"S{spread_num}",
                        "spread_path":   spread_str,
                        "reason":        "extra_detection",
                        "reason_detail": (
                            f"Label '{label}' (expected L or R). "
                            f"Spread produced {len(pages)} page image(s)."
                        ),
                        "width":         w,
                        "height":        h,
                        "median_width":  med_w,
                        "median_height": med_h,
                        "status":        "pending",
                    })
                    continue

                # ── Size outlier ─────────────────────────────────────────
                if w is None:
                    continue
                details = []
                if w < threshold * med_w:
                    details.append(
                        f"width {w}px < {threshold:.0%} of median {med_w}px"
                    )
                if h < threshold * med_h:
                    details.append(
                        f"height {h}px < {threshold:.0%} of median {med_h}px"
                    )
                if details:
                    suspects.append({
                        "vol":           vol,
                        "path":          str(p),
                        "spread":        f"S{spread_num}",
                        "spread_path":   spread_str,
                        "reason":        "size_outlier",
                        "reason_detail": "; ".join(details),
                        "width":         w,
                        "height":        h,
                        "median_width":  med_w,
                        "median_height": med_h,
                        "status":        "pending",
                    })

    return suspects


# ── Level: columns ────────────────────────────────────────────────────────────

def check_columns(volumes: list, output_base: Path) -> list:
    """
    After running segment --level columns, flag any page image that produced
    fewer than 2 column images.
    """
    suspects = []

    for vol in volumes:
        pages_dir   = output_base / str(vol) / "pages"
        columns_dir = output_base / str(vol) / "columns"
        spreads_dir = output_base / str(vol) / "spreads"

        if not columns_dir.exists():
            log.warning(
                f"Vol {vol}: columns/ not found — "
                "run 'segment.py --level columns' first"
            )
            continue

        if not pages_dir.exists():
            log.warning(f"Vol {vol}: pages/ not found — skipping")
            continue

        page_files = sorted(pages_dir.glob("*.png"))
        log.info(f"Vol {vol}: checking {len(page_files)} pages for column count")

        for page_path in page_files:
            stem      = page_path.stem               # e.g. V_P001_L
            col_files = sorted(columns_dir.glob(f"{stem}_*.png"))
            n_cols    = len(col_files)

            if n_cols >= 2:
                continue  # normal — two columns found

            m          = PAGE_RE.match(page_path.name)
            spread_num = m.group(1) if m else "000"
            spread_path = spreads_dir / f"S{spread_num}.png"
            w, h = image_wh(page_path)

            reason = "single_column" if n_cols == 1 else "no_columns"
            detail = (
                f"{n_cols} column(s) detected for {page_path.name}. "
                f"Found: {[f.name for f in col_files] or 'none'}"
            )

            suspects.append({
                "vol":           vol,
                "path":          str(page_path),
                "spread":        f"S{spread_num}",
                "spread_path":   str(spread_path) if spread_path.exists() else None,
                "reason":        reason,
                "reason_detail": detail,
                "columns_found": [str(f) for f in col_files],
                "width":         w,
                "height":        h,
                "status":        "pending",
            })

    return suspects


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate segmentation output and write a suspect report"
    )
    parser.add_argument("--level", required=True, choices=["pages", "columns"],
                        help="Which output level to validate")
    parser.add_argument("--volumes", type=int, nargs="+", default=None,
                        help="Volumes to check (default: all from config)")
    parser.add_argument("--config",  default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Size outlier threshold, fraction of median "
                             f"(default {DEFAULT_THRESHOLD})")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_base = ROOT / cfg["output_base_dir"]
    volumes     = args.volumes or cfg.get("volumes", [1, 2, 3, 4, 5])

    log.info("=" * 60)
    log.info(f"VALIDATE PAGES — level: {args.level}  volumes: {volumes}")
    log.info("=" * 60)

    if args.level == "pages":
        new_suspects = check_pages(volumes, output_base, args.threshold)
    else:
        new_suspects = check_columns(volumes, output_base)

    existing          = load_report()
    merged, n_added   = merge(existing, new_suspects)
    n_pending         = sum(1 for s in merged if s["status"] == "pending")

    log.info(f"Found {len(new_suspects)} issue(s)  |  "
             f"{n_added} new  |  {n_pending} pending review")
    save_report(merged)

    if n_pending:
        log.info("Run 'python 01_segment/review_pages.py' to inspect and resolve.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
