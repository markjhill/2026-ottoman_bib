#!/usr/bin/env python3
"""
Stage 02a — OCR column images and save per-column line data as JSON.

Runs Tesseract on each column image and saves structured line data
(bounding boxes, text, word-level detail) for use by segment_entries.py.

Fully resumable: columns already processed are skipped.

Usage:
    python 02_ocr/ocr_columns.py --volumes 1 2 3 4 5
    python 02_ocr/ocr_columns.py --volumes 1          # single volume
    python 02_ocr/ocr_columns.py --workers 4          # limit parallelism
"""

import argparse
import concurrent.futures
import json
import logging
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract
import yaml
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

# Primary pass: uniform text block — good for dense body text.
TESS_CONFIG_BLOCK  = "--psm 6 --oem 3"
# Supplemental pass: sparse text — catches isolated large elements
# (e.g. catalogue numbers printed in a larger font below a whitespace gap)
# that PSM 6 misses because they fall outside the detected text block.
TESS_CONFIG_SPARSE = "--psm 11 --oem 3"
TESS_LANG          = "tur"


def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    """
    Upscale narrow column images before passing to Tesseract.

    Vol 5 columns are ~730 px wide vs ~1050 px for Vols 1-4 (the source PDF
    was scanned on a smaller bed).  Tesseract accuracy degrades when characters
    are only 20-25 px tall; scaling to a minimum of 1050 px wide normalises
    character height across all volumes without touching the pixel values.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1050:
        scale = 1050 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    return gray


def _words_to_lines(data: dict, img_w: int, img_h: int) -> list[dict]:
    """
    Group Tesseract word-level data into line records sorted top-to-bottom.
    Returns a list of dicts: {bbox, text, words}.
    """
    n = len(data["text"])
    lines_map: dict[tuple, dict] = {}

    for i in range(n):
        if int(data["conf"][i]) == -1:      # Tesseract structural placeholder
            continue
        text = data["text"][i].strip()
        if not text:
            continue

        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if key not in lines_map:
            lines_map[key] = {"words": [],
                               "x1": img_w, "y1": img_h, "x2": 0, "y2": 0}

        wx1 = data["left"][i]
        wy1 = data["top"][i]
        wx2 = wx1 + data["width"][i]
        wy2 = wy1 + data["height"][i]

        lines_map[key]["words"].append(
            {"text": text, "bbox": [wx1, wy1, wx2, wy2], "conf": int(data["conf"][i])}
        )
        lines_map[key]["x1"] = min(lines_map[key]["x1"], wx1)
        lines_map[key]["y1"] = min(lines_map[key]["y1"], wy1)
        lines_map[key]["x2"] = max(lines_map[key]["x2"], wx2)
        lines_map[key]["y2"] = max(lines_map[key]["y2"], wy2)

    return sorted(lines_map.values(), key=lambda l: (l["y1"], l["x1"]))


def _y_overlaps(line: dict, existing: list[dict], margin: int = 5) -> bool:
    """Return True if line's y-range overlaps (with margin) any existing line."""
    ly1, ly2 = line["y1"] - margin, line["y2"] + margin
    return any(not (ly2 < e["y1"] or ly1 > e["y2"]) for e in existing)


def ocr_column(img_path: Path) -> dict | None:
    """
    Run Tesseract on a single column image using two passes:

      Pass 1 — PSM 6 (uniform block): accurate for the dense body text that
               makes up most of each column.
      Pass 2 — PSM 11 (sparse text): catches isolated elements that PSM 6
               misses, particularly catalogue numbers printed in a larger font
               below a whitespace gap at the end of an entry.

    Lines found only in pass 2 (no y-overlap with any pass-1 line) are merged
    into the final output and sorted by vertical position.

    Returns a dict:
        stem    : image stem
        width / height : image dimensions
        lines   : list of {bbox [x1,y1,x2,y2], text, words [{text,bbox,conf}]}
    """
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None

    orig_h, orig_w = img_bgr.shape[:2]
    img = preprocess_for_ocr(img_bgr)
    h, w = img.shape[:2]

    # If preprocess_for_ocr upscaled the image, bounding boxes from Tesseract
    # will be in the upscaled coordinate space.  segment_entries.py crops the
    # *original* column image using these coordinates, so we must scale them
    # back.  Scale factor may differ in x and y if aspect ratio isn't perfectly
    # preserved, so compute both independently.
    scale_x = orig_w / w
    scale_y = orig_h / h

    def _run(config: str) -> list[dict]:
        try:
            data = pytesseract.image_to_data(
                img, lang=TESS_LANG, config=config,
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractError:
            data = pytesseract.image_to_data(
                img, config=config,
                output_type=pytesseract.Output.DICT,
            )
        return _words_to_lines(data, w, h)

    # Pass 1: block OCR
    lines_block  = _run(TESS_CONFIG_BLOCK)

    # Pass 2: sparse OCR — keep only lines not already covered by pass 1.
    # Extra filters reject the noise artefacts that PSM 11 picks up in
    # whitespace gaps (thin horizontal rules, pixel-level bleed-through, etc.):
    #   • minimum line height: real text is at least 10 px tall
    #   • minimum alphanumeric content: at least 1 real character
    #   • minimum average confidence: discard very uncertain detections
    lines_sparse = _run(TESS_CONFIG_SPARSE)

    def _sparse_useful(line: dict) -> bool:
        """
        PSM-11's only job is to recover isolated catalogue-number lines that
        PSM-6 misses (typically a large-font standalone number below a gap).
        Reject everything else to avoid phantom entry splits.

        Criteria for a plausible catalogue-number line:
          • short (≤ 20 chars stripped)
          • starts with 1–5 digits
          • no dimension / page-count patterns  (e.g. "x", "S.", "/")
          • reasonable per-word confidence
        """
        text = " ".join(wd["text"] for wd in line["words"]).strip()
        if len(text) > 20:
            return False
        if not re.match(r'^\d{1,5}', text):
            return False
        # Reject dimension / page-count noise: "x", "S.", "s.", "/"
        if re.search(r'[xX×/]|\d\s*[Ss]\.', text):
            return False
        confs = [wd["conf"] for wd in line["words"] if wd["conf"] >= 0]
        if confs and (sum(confs) / len(confs)) < 30:
            return False
        return True

    extras = [l for l in lines_sparse
              if not _y_overlaps(l, lines_block) and _sparse_useful(l)]

    # Merge, sort, and scale all bounding boxes back to original image space.
    all_lines = sorted(lines_block + extras, key=lambda l: (l["y1"], l["x1"]))

    def _scale_bbox(x1, y1, x2, y2):
        return [
            round(x1 * scale_x), round(y1 * scale_y),
            round(x2 * scale_x), round(y2 * scale_y),
        ]

    lines = [
        {"bbox":  _scale_bbox(l["x1"], l["y1"], l["x2"], l["y2"]),
         "text":  " ".join(wd["text"] for wd in l["words"]),
         "words": [{"text": wd["text"],
                    "bbox": _scale_bbox(*wd["bbox"]),
                    "conf": wd["conf"]}
                   for wd in l["words"]]}
        for l in all_lines
    ]

    return {"stem": img_path.stem, "width": orig_w, "height": orig_h, "lines": lines}


def _ocr_worker(args: tuple) -> tuple[str, str]:
    """Process one column image. Returns (status, filename) where status is 'done' or 'error'."""
    img_path, out_path, tess_cmd, tessdata = args
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
    result = ocr_column(Path(img_path))
    if result is None:
        return "error", img_path
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return "done", img_path


def process_volume(vol: int, output_base: Path, ocr_dir: Path,
                   workers: int = 1, tess_cmd: str = "", tessdata: str = "",
                   use_corrections: bool = False,
                   force_override: bool = False) -> tuple[int, int]:
    col_dir = output_base / str(vol) / "columns"
    if not col_dir.exists():
        log.warning(f"Volume {vol}: columns directory not found: {col_dir}")
        return 0, 0

    images = sorted(col_dir.glob("*.png"))
    if not images:
        log.warning(f"Volume {vol}: no PNG files in {col_dir}")
        return 0, 0

    vol_ocr_dir = ocr_dir / str(vol)
    vol_ocr_dir.mkdir(parents=True, exist_ok=True)

    # Lazy-import correction guard (no hard dependency at module level)
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT))
        from lib.corrections import guard_column as _guard
    except ImportError:
        _guard = None

    tasks = []
    skipped = 0
    for img_path in images:
        out_path = vol_ocr_dir / f"{img_path.stem}.json"
        if out_path.exists():
            # Apply correction guard before deciding to skip
            if _guard is not None:
                action = _guard(img_path.stem, vol, use_corrections, force_override)
                if action == "skip":
                    log.info(f"  Skipping corrected column: {img_path.stem}")
                    skipped += 1
                    continue
                # 'ok' or 'override' — fall through to re-process
            else:
                skipped += 1
                continue
        else:
            if _guard is not None:
                action = _guard(img_path.stem, vol, use_corrections, force_override)
                if action == "skip":
                    log.info(f"  Skipping corrected column: {img_path.stem}")
                    skipped += 1
                    continue
        tasks.append((str(img_path), str(out_path), tess_cmd, tessdata))

    done = errors = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_ocr_worker, t): t[0] for t in tasks}
        for future in tqdm(concurrent.futures.as_completed(futures),
                           total=len(tasks), desc=f"  Vol {vol}", leave=False):
            status, name = future.result()
            if status == "done":
                done += 1
            else:
                errors += 1
                log.warning(f"  Could not read {os.path.basename(name)} — skipping")

    if errors:
        log.warning(f"  Volume {vol}: {errors} images could not be read")
    return done, skipped


def main():
    parser = argparse.ArgumentParser(
        description="OCR column images → per-column JSON line data"
    )
    parser.add_argument("--volumes", type=int, nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="Parallel worker processes (default: all cores)")
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--use-corrections", action="store_true",
                        help="Skip columns that have applied human corrections")
    parser.add_argument("--force-override", action="store_true",
                        help="Overwrite columns even if they have applied corrections")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_base = ROOT / cfg["output_base_dir"]
    ocr_dir     = ROOT / cfg.get("ocr_columns_dir", "data/ocr_columns")
    volumes     = args.volumes or cfg.get("volumes", [1, 2, 3, 4, 5])

    tessdata = cfg.get("tessdata_prefix", "")
    if tessdata:
        os.environ["TESSDATA_PREFIX"] = tessdata
    tess_cmd = cfg.get("tesseract_cmd", "")
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd

    log.info("=" * 60)
    log.info("OCR COLUMNS")
    log.info(f"  Volumes:  {volumes}")
    log.info(f"  Workers:  {args.workers}")
    log.info(f"  OCR dir:  {ocr_dir}")
    log.info(f"  Lang:     {TESS_LANG}  |  Pass 1: {TESS_CONFIG_BLOCK}  |  Pass 2: {TESS_CONFIG_SPARSE}")
    log.info("=" * 60)

    total_done = total_skipped = 0
    for vol in volumes:
        done, skipped = process_volume(
            vol, output_base, ocr_dir,
            workers=args.workers, tess_cmd=tess_cmd, tessdata=tessdata,
            use_corrections=args.use_corrections,
            force_override=args.force_override,
        )
        log.info(f"  Volume {vol}: {done} processed, {skipped} already done")
        total_done    += done
        total_skipped += skipped

    log.info("=" * 60)
    log.info(f"Done — {total_done} new, {total_skipped} already done")
    log.info("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
