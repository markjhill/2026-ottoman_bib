#!/usr/bin/env python3
"""
repair_parsed_csv.py — Audit and repair parsed_corrected_vol{n}.csv

Identifies rows in the parse-review corrected CSV whose entry PNG no longer
exists on disk.  These "ghost rows" accumulate when segmentation corrections
(pipeline_runner.py) replace entries without scrubbing the parse-review CSV.

Two repair modes
----------------
--mode ghost-only   (default)
    Remove only the rows whose PNG is missing.  Rows whose PNG exists but
    whose content may have drifted due to renumbering are left in place for
    manual review.

--mode full-column
    For every column that has *any* ghost row, remove ALL rows for that
    column from the corrected CSV.  Safer if renumbering has corrupted the
    mapping between entry content and VLM parse data.  Affected entries will
    show as "unparsed" in the review tool and can be re-queued for VLM.

Usage
-----
    python tools/repair_parsed_csv.py --volumes 2
    python tools/repair_parsed_csv.py --volumes 1 2 3 4 5 --mode full-column
    python tools/repair_parsed_csv.py --volumes 2 --dry-run
    python tools/repair_parsed_csv.py --volumes 2 --report-only
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def _entries_dir(vol: int) -> Path:
    return ROOT / "output" / str(vol) / "entries"


def _corrected_csv_path(vol: int) -> Path:
    return ROOT / "output" / f"parsed_corrected_vol{vol}.csv"


# ── Core audit ─────────────────────────────────────────────────────────────────

def audit_volume(vol: int) -> dict:
    """
    Scan parsed_corrected_vol{vol}.csv for rows whose entry PNG is missing.

    Returns a dict with keys:
        total_rows       — total rows in the CSV
        ghost_rows       — list of (row_index, entry_img) for missing PNGs
        ghost_col_stems  — set of col_stems that have at least one ghost row
        df               — the full DataFrame (for repair use)
        csv_path         — Path to the CSV
        edir             — Path to the entries directory
    """
    csv_path = _corrected_csv_path(vol)
    edir     = _entries_dir(vol)

    result = {
        "total_rows":      0,
        "ghost_rows":      [],
        "ghost_col_stems": set(),
        "df":              None,
        "csv_path":        csv_path,
        "edir":            edir,
    }

    if not csv_path.exists():
        log.warning(f"Vol {vol}: corrected CSV not found at {csv_path}")
        return result

    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str)
    result["total_rows"] = len(df)
    result["df"] = df

    if "entry_img" not in df.columns:
        log.warning(f"Vol {vol}: 'entry_img' column missing from {csv_path.name}")
        return result

    for idx, row in df.iterrows():
        img = str(row.get("entry_img", "")).strip()
        if not img or img in ("nan", "NaN", ""):
            continue
        if not (edir / img).exists():
            # Parse the col_stem from the filename (everything before _E_)
            col_stem = img.rsplit("_E_", 1)[0] if "_E_" in img else "UNKNOWN"
            result["ghost_rows"].append((idx, img, col_stem))
            result["ghost_col_stems"].add(col_stem)

    return result


def print_report(vol: int, audit: dict) -> None:
    """Print a human-readable audit report for one volume."""
    n_ghost = len(audit["ghost_rows"])
    n_cols  = len(audit["ghost_col_stems"])

    print(f"\n{'='*60}")
    print(f"Vol {vol}  —  {audit['csv_path'].name}")
    print(f"  Total rows in corrected CSV : {audit['total_rows']}")
    print(f"  Ghost rows (no PNG on disk) : {n_ghost}")
    print(f"  Columns affected            : {n_cols}")

    if not audit["ghost_rows"]:
        print("  ✓ No ghost rows found.")
        return

    # Group ghosts by col_stem
    by_col: dict[str, list[str]] = {}
    for _idx, img, col_stem in audit["ghost_rows"]:
        by_col.setdefault(col_stem, []).append(img)

    print(f"\n  Ghost rows by column:")
    for col_stem in sorted(by_col):
        imgs = by_col[col_stem]

        # Also count how many rows the column has TOTAL in the corrected CSV
        df = audit["df"]
        if df is not None and "entry_img" in df.columns:
            col_total = df["entry_img"].str.startswith(col_stem + "_E_", na=False).sum()
        else:
            col_total = "?"

        print(f"    {col_stem}  ({len(imgs)} ghost / {col_total} total)")
        for img in sorted(imgs):
            print(f"      ✗  {img}")


# ── Repair ─────────────────────────────────────────────────────────────────────

def repair_volume(vol: int, mode: str, dry_run: bool) -> int:
    """
    Repair the corrected CSV for one volume.

    Returns the number of rows removed.
    """
    audit = audit_volume(vol)
    print_report(vol, audit)

    if not audit["ghost_rows"]:
        return 0

    df       = audit["df"]
    csv_path = audit["csv_path"]

    if mode == "ghost-only":
        ghost_imgs = {img for _, img, _ in audit["ghost_rows"]}
        mask = df["entry_img"].isin(ghost_imgs)
        n_drop = int(mask.sum())
        clean_df = df[~mask].copy()
        label = "ghost-only"

    elif mode == "full-column":
        ghost_stems = audit["ghost_col_stems"]
        prefixes = tuple(f"{cs}_E_" for cs in ghost_stems)
        mask = df["entry_img"].str.startswith(prefixes, na=False)
        n_drop = int(mask.sum())
        clean_df = df[~mask].copy()
        label = f"full-column ({len(ghost_stems)} col(s) scrubbed)"

    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    print(f"\n  Mode: {label}")
    print(f"  Rows to remove : {n_drop}")

    if dry_run:
        print("  [DRY RUN — no files written]")
        return n_drop

    # Write cleaned CSV atomically
    tmp = csv_path.with_suffix(".tmp")
    clean_df.reset_index(drop=True).to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(csv_path)
    print(f"  ✓ Written: {csv_path.name}  ({len(clean_df)} rows remaining)")

    # Also write a backup of what was removed, for reference
    removed_df = df[df["entry_img"].isin(
        {img for _, img, _ in audit["ghost_rows"]}
        if mode == "ghost-only"
        else set(df.loc[mask, "entry_img"])
    )]
    backup = csv_path.parent / f"_repair_removed_vol{vol}.csv"
    removed_df.to_csv(backup, index=False, encoding="utf-8-sig")
    print(f"  ✓ Backup of removed rows → {backup.name}")

    return n_drop


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and repair parsed_corrected_vol{n}.csv ghost rows",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--volumes", "-v", type=int, nargs="+", required=True,
        help="Volume number(s) to process (e.g. 1 2 3)",
    )
    parser.add_argument(
        "--mode", choices=["ghost-only", "full-column"], default="ghost-only",
        help=(
            "ghost-only: remove only rows with missing PNGs (default). "
            "full-column: remove ALL rows for any column that has a ghost row "
            "(safer if renumbering has drifted the remaining rows)."
        ),
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be removed without writing anything.",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="Print the audit report and exit without making any changes.",
    )
    args = parser.parse_args()

    total_removed = 0
    for vol in args.volumes:
        if args.report_only:
            audit = audit_volume(vol)
            print_report(vol, audit)
        else:
            n = repair_volume(vol, args.mode, dry_run=args.dry_run)
            total_removed += n

    if not args.report_only:
        print(f"\nTotal rows removed across all volumes: {total_removed}")
        if args.dry_run:
            print("(DRY RUN — run without --dry-run to apply)")


if __name__ == "__main__":
    main()
