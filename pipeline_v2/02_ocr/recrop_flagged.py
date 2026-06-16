#!/usr/bin/env python3
"""
After manually re-cropping flagged column images, re-run OCR and
re-segment entries for the affected volumes.

Workflow:
  1. Run check_column_clips.py  → data/clip_worklist.txt
  2. Review data/clip_report.csv; optionally edit worklist to remove false positives
  3. Manually replace bad column PNG(s) in output/{vol}/columns/
  4. python 02_ocr/recrop_flagged.py --worklist data/clip_worklist.txt

What this script does:
  • Deletes the OCR JSON for each flagged column (forces re-OCR)
  • Re-runs ocr_columns.py for the affected volumes
  • Re-runs segment_entries.py for the affected volumes (rewrites CSV + crops)

Usage:
    python 02_ocr/recrop_flagged.py --worklist data/clip_worklist.txt
    python 02_ocr/recrop_flagged.py --worklist data/clip_worklist.txt --dry-run
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT     = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

# Filename pattern: V_P{spread}_{side}_{col}  → volume inferred from directory
# OCR JSONs live at:  data/ocr_columns/{vol}/{stem}.json
_COL_STEM_RE_STR = r'^V_P\d+_[LR]_[LR]$'


def stems_to_volumes(stems: list[str], ocr_dir: Path) -> dict[int, list[str]]:
    """Map each stem to its volume by scanning ocr_columns subdirectories."""
    vol_map: dict[int, list[str]] = {}
    for stem in stems:
        found = False
        for vol_dir in sorted(ocr_dir.iterdir()):
            if not vol_dir.is_dir():
                continue
            jpath = vol_dir / f"{stem}.json"
            if jpath.exists():
                vol = int(vol_dir.name)
                vol_map.setdefault(vol, []).append(stem)
                found = True
                break
        if not found:
            # Try column PNG to find volume even if JSON is already gone
            log.warning(f"  Could not locate OCR JSON for {stem} — skipping JSON delete")
    return vol_map


def main():
    parser = argparse.ArgumentParser(
        description="Re-OCR and re-segment flagged columns after manual re-crop"
    )
    parser.add_argument("--worklist", required=True,
                        help="Path to clip_worklist.txt (one col_stem per line)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without executing")
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ocr_dir = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")

    worklist_path = Path(args.worklist)
    if not worklist_path.exists():
        log.error(f"Worklist not found: {worklist_path}")
        return 1

    raw_lines = [s.strip() for s in worklist_path.read_text(encoding="utf-8").splitlines()
                 if s.strip()]
    if not raw_lines:
        log.info("Worklist is empty — nothing to do.")
        return 0

    log.info(f"Worklist: {len(raw_lines)} columns")

    # Parse "vol:stem" (new format) or plain "stem" (legacy fallback)
    vol_map: dict[int, list[str]] = {}
    unresolved: list[str] = []
    for entry in raw_lines:
        if ":" in entry:
            vol_str, stem = entry.split(":", 1)
            try:
                vol_map.setdefault(int(vol_str), []).append(stem)
            except ValueError:
                unresolved.append(stem)
        else:
            unresolved.append(entry)

    if unresolved:
        log.warning(f"{len(unresolved)} stems have no volume prefix — scanning OCR dirs (may be wrong)")
        resolved = stems_to_volumes(unresolved, ocr_dir)
        for vol, stems_list in resolved.items():
            vol_map.setdefault(vol, []).extend(stems_list)

    # Flatten for logging
    stems = [s for sl in vol_map.values() for s in sl]

    # --- Step 1: delete OCR JSONs ---
    log.info("Step 1: Deleting OCR JSONs for flagged columns...")

    deleted = 0
    for vol, vol_stems in sorted(vol_map.items()):
        for stem in vol_stems:
            jpath = ocr_dir / str(vol) / f"{stem}.json"
            if jpath.exists():
                log.info(f"  DELETE {jpath.relative_to(ROOT)}")
                if not args.dry_run:
                    jpath.unlink()
                deleted += 1
            else:
                log.info(f"  SKIP {stem} (JSON already absent)")

    log.info(f"  {deleted} JSON(s) {'would be ' if args.dry_run else ''}deleted")

    if not vol_map:
        log.warning("No volumes identified from worklist — cannot re-run.")
        return 1

    volumes_affected = sorted(vol_map.keys())
    vol_args = " ".join(str(v) for v in volumes_affected)

    # --- Step 2: re-run OCR ---
    ocr_cmd = [sys.executable,
               str(ROOT / "02_ocr" / "ocr_columns.py"),
               "--volumes"] + [str(v) for v in volumes_affected]
    log.info(f"Step 2: Re-running OCR for volumes {volumes_affected}...")
    log.info(f"  {' '.join(ocr_cmd)}")
    if not args.dry_run:
        result = subprocess.run(ocr_cmd)
        if result.returncode != 0:
            log.error("OCR step failed — aborting.")
            return result.returncode

    # --- Step 3: re-run segmentation ---
    seg_cmd = [sys.executable,
               str(ROOT / "02_ocr" / "segment_entries.py"),
               "--volumes"] + [str(v) for v in volumes_affected]
    log.info(f"Step 3: Re-segmenting entries for volumes {volumes_affected}...")
    log.info(f"  {' '.join(seg_cmd)}")
    if not args.dry_run:
        result = subprocess.run(seg_cmd)
        if result.returncode != 0:
            log.error("Segmentation step failed.")
            return result.returncode

    if args.dry_run:
        log.info("[DRY RUN] No changes made.")
    else:
        log.info("Done. Review updated CSVs and entry crops.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
