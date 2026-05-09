#!/usr/bin/env python3
"""
Extract raw spread images from PDF files.

Each PDF page is a two-page spread (open book scan). This script saves them
as-is — no splitting — so YOLO can learn to detect page boundaries accurately.

Output: output/{vol}/spreads/S{spread:03d}.png

Usage:
    python 01_segment/extract_spreads.py --volumes 1 2 3 4 5
    python 01_segment/extract_spreads.py --volumes 1 --dpi 300
"""

import argparse
import logging
import sys
import yaml
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent


def extract_spreads(pdf_path: Path, output_dir: Path, dpi: int) -> int:
    from pdf2image import convert_from_path
    import cv2
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"  Converting {pdf_path.name} at {dpi} DPI ...")
    pages = convert_from_path(str(pdf_path), dpi=dpi)

    count = 0
    for spread_idx, pil_img in enumerate(tqdm(pages, desc="  Spreads", leave=False), start=1):
        out_path = output_dir / f"S{spread_idx:03d}.png"
        if out_path.exists():
            continue
        arr = cv2.cvtColor(__import__("numpy").array(pil_img), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), arr)
        count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description="Extract raw spread images from PDFs")
    parser.add_argument("--volumes", type=int, nargs="+", required=True)
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--dpi", type=int, default=None,
                        help="Override DPI from config")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    pdfs_dir    = ROOT / cfg["input_pdfs_dir"]
    output_base = ROOT / cfg["output_base_dir"]
    dpi         = args.dpi or cfg.get("dpi", 300)

    log.info("=" * 60)
    log.info("EXTRACT SPREADS")
    log.info(f"  PDFs:    {pdfs_dir}")
    log.info(f"  Output:  {output_base}")
    log.info(f"  DPI:     {dpi}")
    log.info(f"  Volumes: {args.volumes}")
    log.info("=" * 60)

    pdf_patterns = ["volume_{v}.pdf", "V{v}.pdf", "vol{v}.pdf", "ozege_v{v}.pdf"]

    total = 0
    for vol in args.volumes:
        pdf_path = None
        for pat in pdf_patterns:
            candidate = pdfs_dir / pat.format(v=vol)
            if candidate.exists():
                pdf_path = candidate
                break

        if pdf_path is None:
            log.warning(f"Volume {vol}: PDF not found in {pdfs_dir} — skipping")
            continue

        out_dir = output_base / str(vol) / "spreads"
        log.info(f"Volume {vol} → {out_dir}")
        n = extract_spreads(pdf_path, out_dir, dpi)
        log.info(f"  {n} new spread(s) written")
        total += n

    log.info("=" * 60)
    log.info(f"Done — {total} spread image(s) written total")
    log.info("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
