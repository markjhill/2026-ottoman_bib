#!/usr/bin/env python3
"""
Stage 02 — OCR: Extract text from entry images.

Runs Tesseract (Turkish language model) on every entry image produced by
Stage 01 and saves the results to a per-volume CSV.  Fully resumable.

Usage:
    python 02_ocr/ocr.py --volumes 1 2 3 4 5
    python 02_ocr/ocr.py --volumes 1               # single volume
    python 02_ocr/ocr.py --volumes 1 --workers 4   # parallel workers
"""

import argparse
import logging
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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

# Filename pattern: V_P{spread}_{side}_{col}_E_{entry}.png
# Also matches stitched variants: …_E_{entry}_split{n}.png
_FNAME_RE = re.compile(
    r"V_P(\d+)_([LR])_([LR])_E_(\d+)"
)


def parse_filename(name: str) -> dict:
    m = _FNAME_RE.search(name)
    if not m:
        return dict(page_num=None, page_side=None, column=None, entry_num=None)
    return dict(
        page_num  = int(m.group(1)),
        page_side = m.group(2),
        column    = m.group(3),
        entry_num = int(m.group(4)),
    )


def _preprocess(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1050:
        scale = 1050 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    return gray


def ocr_image(img_path: Path) -> str:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return ""
    img = _preprocess(img_bgr)
    try:
        return pytesseract.image_to_string(img, lang="tur", config="--psm 6").strip()
    except Exception as e:
        log.error(f"OCR failed on {img_path.name}: {e}")
        return ""


def _worker(args):
    """Top-level function required for multiprocessing pickling."""
    img_path, volume = args
    info = parse_filename(img_path.name)
    text = ocr_image(img_path)
    return dict(
        filename   = img_path.name,
        volume     = volume,
        page_num   = info["page_num"],
        page_side  = info["page_side"],
        column     = info["column"],
        entry_num  = info["entry_num"],
        ocr_text   = text,
        ocr_length = len(text),
    )


def process_volume(volume: int, output_base: Path, output_csv: Path,
                   workers: int, save_every: int) -> pd.DataFrame:
    entries_dir = output_base / str(volume) / "entries"
    if not entries_dir.exists():
        log.warning(f"Volume {volume}: entries directory not found: {entries_dir}")
        return pd.DataFrame()

    images = sorted(entries_dir.glob("*.png"))
    if not images:
        log.warning(f"Volume {volume}: no PNG files found")
        return pd.DataFrame()

    # Resume: load existing results and skip already processed
    if output_csv.exists():
        existing = pd.read_csv(output_csv, encoding="utf-8-sig")
        done = set(existing["filename"])
        log.info(f"Volume {volume}: {len(done)} already processed, "
                 f"{len(images) - len(done)} remaining")
    else:
        existing = pd.DataFrame()
        done = set()

    todo = [(p, volume) for p in images if p.name not in done]
    if not todo:
        log.info(f"Volume {volume}: nothing to do ✓")
        return existing

    new_rows = []
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, t): t for t in todo}
        for i, fut in enumerate(tqdm(
                as_completed(futures), total=len(futures),
                desc=f"  Vol {volume}", leave=False), start=1):
            try:
                new_rows.append(fut.result())
            except Exception as e:
                log.error(f"Worker error: {e}")

            if i % save_every == 0 and new_rows:
                combined = pd.concat(
                    [existing, pd.DataFrame(new_rows)], ignore_index=True)
                combined.to_csv(output_csv, index=False, encoding="utf-8-sig")
                existing = combined
                new_rows = []

    if new_rows:
        existing = pd.concat(
            [existing, pd.DataFrame(new_rows)], ignore_index=True)

    existing.to_csv(output_csv, index=False, encoding="utf-8-sig")
    log.info(f"Volume {volume}: {len(existing)} total entries → {output_csv}")
    return existing


def main():
    parser = argparse.ArgumentParser(description="Stage 02: OCR extraction")
    parser.add_argument("--volumes", type=int, nargs="+", required=True)
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel workers (default: from config)")
    parser.add_argument("--save-every", type=int, default=100,
                        help="Incremental save frequency (default: 100)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_base = ROOT / cfg["output_base_dir"]
    workers     = args.workers or cfg.get("max_workers", 4)

    # Tesseract path (HPC may need this set)
    tessdata = cfg.get("tessdata_prefix", "")
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata

    log.info("=" * 60)
    log.info("OCR — Tesseract / Turkish")
    log.info(f"  Output: {output_base}")
    log.info(f"  Workers: {workers}")
    log.info(f"  Volumes: {args.volumes}")
    log.info("=" * 60)

    for vol in args.volumes:
        output_csv = output_base / f"ocr_vol{vol}.csv"
        log.info(f"\nVolume {vol}")
        df = process_volume(vol, output_base, output_csv, workers, args.save_every)
        if len(df):
            log.info(f"  With text:  {(df['ocr_length'] > 0).sum()}")
            log.info(f"  Empty OCR:  {(df['ocr_length'] == 0).sum()}")

    log.info("\n" + "=" * 60)
    log.info("OCR complete")
    log.info("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
