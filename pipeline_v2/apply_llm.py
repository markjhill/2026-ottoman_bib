#!/usr/bin/env python3
"""
Re-parse affected entries with the LLM after human corrections.

Reads corrections.db to find which col_stems have applied corrections,
looks up those entries in the OCR CSV, and re-runs the Qwen model on them.
Updated rows are written back into the parsed_vol{N}.csv.

Usage:
    python apply_llm.py --vol 1
    python apply_llm.py --vol 1 --model Qwen/Qwen3-8B --device cuda
    python apply_llm.py --vol 1 2 3 4 5 --device cuda
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent

sys.path.insert(0, str(ROOT))

from lib.corrections import affected_col_stems, DB_PATH


def _load_parse_module():
    path = ROOT / "03_parse" / "parse.py"
    spec = importlib.util.spec_from_file_location("parse", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reparse_volume(vol: int, model: str, device: str, db_path=DB_PATH) -> int:
    """
    Re-parse affected entries for one volume.
    Returns the number of rows re-parsed.
    """
    stems = affected_col_stems(vol, db_path)
    if not stems:
        log.info(f"Vol {vol}: no applied corrections — nothing to re-parse.")
        return 0

    log.info(f"Vol {vol}: {len(stems)} corrected column(s): {sorted(stems)}")

    ocr_csv = ROOT / "output" / f"ocr_vol{vol}.csv"
    if not ocr_csv.exists():
        log.error(f"OCR CSV not found: {ocr_csv}")
        return 0

    df_ocr = pd.read_csv(ocr_csv, encoding="utf-8-sig")
    affected = df_ocr[df_ocr["col_stem"].isin(stems)]

    if affected.empty:
        log.info(f"Vol {vol}: no OCR rows match corrected columns.")
        return 0

    log.info(f"Vol {vol}: {len(affected)} entries to re-parse.")

    parse_mod = _load_parse_module()

    # Load model once
    log.info(f"Loading model {model} on {device} …")
    tokenizer = parse_mod.AutoTokenizer.from_pretrained(model)
    llm_model = parse_mod.AutoModelForCausalLM.from_pretrained(
        model,
        torch_dtype=parse_mod.torch.bfloat16,
        device_map=device,
    )
    llm_model.eval()

    # Re-parse
    new_rows = []
    for _, row in affected.iterrows():
        ocr_text = str(row.get("ocr_text", ""))
        if not ocr_text.strip():
            continue
        try:
            result = parse_mod.parse_entry(
                row, tokenizer, llm_model, device=device
            )
            new_rows.extend(result)
        except Exception as exc:
            log.warning(f"  Failed to parse {row.get('filename')}: {exc}")

    if not new_rows:
        log.info(f"Vol {vol}: no results to write.")
        return 0

    # Merge into existing parsed CSV
    parsed_csv = ROOT / "output" / f"parsed_vol{vol}.csv"
    if parsed_csv.exists():
        df_parsed = pd.read_csv(parsed_csv, encoding="utf-8-sig")
        # Drop old rows for the affected col_stems
        df_parsed = df_parsed[~df_parsed["col_stem"].isin(stems)]
    else:
        df_parsed = pd.DataFrame(columns=parse_mod.OUTPUT_COLUMNS)

    df_new    = pd.DataFrame(new_rows)
    df_merged = pd.concat([df_parsed, df_new], ignore_index=True)
    df_merged.to_csv(parsed_csv, index=False, encoding="utf-8-sig")
    log.info(f"Vol {vol}: wrote {len(new_rows)} re-parsed rows → {parsed_csv.name}")
    return len(new_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Re-parse LLM fields for entries affected by human corrections"
    )
    parser.add_argument("--vol", "--volumes", dest="volumes",
                        type=int, nargs="+", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--device", default="cuda",
                        help="'cuda', 'mps', or 'cpu'")
    parser.add_argument("--db", default=str(DB_PATH))
    args = parser.parse_args()

    db_path = Path(args.db)
    total = 0
    for vol in args.volumes:
        total += reparse_volume(vol, args.model, args.device, db_path)

    log.info(f"Done — {total} rows re-parsed across {len(args.volumes)} volume(s).")


if __name__ == "__main__":
    sys.exit(main())
