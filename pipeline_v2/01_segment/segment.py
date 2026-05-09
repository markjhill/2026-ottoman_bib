#!/usr/bin/env python3
"""
Run YOLO segmentation at one of three levels.

  pages   — spread images  → individual page images
  columns — page images    → column images
  entries — column images  → entry images

Each level reads from the previous level's output directory and writes
to the next. Existing output files are skipped (resumable).

Usage:
    python 01_segment/segment.py --level pages   --volumes 1 2 3 4 5
    python 01_segment/segment.py --level columns --volumes 1 2 3 4 5
    python 01_segment/segment.py --level entries --volumes 1 2 3 4 5
"""

import argparse
import logging
import sys
import yaml
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# Use symlink path to avoid apostrophe in OneDrive path, which YOLO strips internally
_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

# ── Level configuration ───────────────────────────────────────────────────────

LEVELS = {
    "pages": {
        "model_key":      "yolo_page_model",
        "source_sub":     "spreads",
        "output_sub":     "pages",
        "sort_axis":      "x",      # left-to-right: determines L / R
        "labels":         ["L", "R"],
        "name_fn":        "page",
        "max_det":        4,        # spreads almost never have more than 2 pages
        "full_height":    False,
    },
    "columns": {
        "model_key":      "yolo_column_model",
        "source_sub":     "pages",
        "output_sub":     "columns",
        "sort_axis":      "x",      # left-to-right: determines L / R
        "labels":         ["L", "R"],
        "name_fn":        "column",
        "max_det":        2,        # exactly 2 columns per page (or 1 on title pages)
        "full_height":    True,     # columns always run full page height; use YOLO
                                    # only for x-position, not y-extent
    },
    "entries": {
        "model_key":      "yolo_entry_model",
        "source_sub":     "columns",
        "output_sub":     "entries",
        "sort_axis":      "y",      # top-to-bottom: entry order within column
        "labels":         None,     # numbered E_00001, E_00002, …
        "name_fn":        "entry",
        "max_det":        50,       # generous upper bound for entries per column
        "full_height":    False,
    },
}

PADDING = 5   # pixels of padding added around each crop


# ── Filename parsing / construction ───────────────────────────────────────────

def page_name(spread_stem: str, label: str) -> str:
    """S001 → V_P001_L or V_P001_R"""
    num = spread_stem.lstrip("S")
    return f"V_P{num}_{label}"


def column_name(page_stem: str, label: str) -> str:
    """V_P001_L → V_P001_L_L or V_P001_L_R"""
    return f"{page_stem}_{label}"


def entry_name(column_stem: str, idx: int) -> str:
    """V_P001_L_L → V_P001_L_L_E_00001"""
    return f"{column_stem}_E_{idx:05d}"


NAME_FN = {
    "page":   page_name,
    "column": column_name,
    "entry":  entry_name,
}


# ── Column overlap correction ─────────────────────────────────────────────────

def fix_overlapping_columns(boxes: np.ndarray, w_img: int,
                             overlap_threshold: float = 0.5) -> np.ndarray:
    """
    When YOLO detects two columns that heavily overlap in x (i.e. it fired twice
    on the same column and missed the other one), infer the correct pair by
    reflecting the detected column across the page centre-line.

    This assumes a roughly symmetric two-column layout, which is true for the
    Ottoman bibliography volumes.  Only applied when exactly two boxes are
    present and their x-IoU exceeds `overlap_threshold`.

    Returns the original boxes unchanged if no overlap is detected.
    """
    if len(boxes) != 2:
        return boxes

    b1, b2 = boxes[0], boxes[1]
    inter_x  = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    union_x  = max(b1[2], b2[2]) - min(b1[0], b2[0])
    x_iou    = inter_x / union_x if union_x > 0 else 0.0

    if x_iou < overlap_threshold:
        return boxes   # two distinct columns — nothing to do

    # One column was detected twice: take the union as the "anchor" column,
    # then mirror it to produce the partner column.
    ax1 = int(min(b1[0], b2[0]))
    ax2 = int(max(b1[2], b2[2]))
    rx1 = w_img - ax2
    rx2 = w_img - ax1

    # Determine which side the anchor is on; put left first.
    anchor_centre = (ax1 + ax2) / 2
    if anchor_centre <= w_img / 2:
        left_box  = [ax1, b1[1], ax2, b1[3]]
        right_box = [rx1, b1[1], rx2, b1[3]]
    else:
        left_box  = [rx1, b1[1], rx2, b1[3]]
        right_box = [ax1, b1[1], ax2, b1[3]]

    log.warning(
        f"    Columns overlap (x_IoU={x_iou:.2f}) — YOLO doubled one column. "
        f"Inferring pair by reflection: "
        f"L=[{left_box[0]},{left_box[2]}] R=[{right_box[0]},{right_box[2]}]"
    )
    return np.array([left_box, right_box], dtype=float)


# ── Core segmentation ─────────────────────────────────────────────────────────

def segment_image(img_path: Path, model, output_dir: Path,
                  sort_axis: str, labels, name_fn_key: str,
                  conf: float, iou: float, max_det: int,
                  full_height: bool, padding: int) -> int:
    img = cv2.imread(str(img_path))
    if img is None:
        log.warning(f"Could not read {img_path.name} — skipping")
        return 0

    results = model.predict(img, conf=conf, iou=iou, max_det=max_det, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return 0

    xyxy        = results[0].boxes.xyxy.cpu().numpy()
    h_img, w_img = img.shape[:2]

    # Sort boxes
    axis = 0 if sort_axis == "x" else 1          # x1 or y1
    order = np.argsort(xyxy[:, axis])
    xyxy  = xyxy[order]

    # For columns: correct the common failure mode where YOLO fires twice on
    # the same column and misses the other.
    if full_height:
        xyxy = fix_overlapping_columns(xyxy, w_img)

    name_fn = NAME_FN[name_fn_key]
    stem    = img_path.stem
    count   = 0

    for idx, box in enumerate(xyxy, start=1):
        x1, y1, x2, y2 = map(int, box)
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w_img, x2 + padding)
        y2 = min(h_img, y2 + padding)

        # For columns: YOLO identifies x-positions only; always crop full height.
        # This makes detection robust to partial-height columns (end-of-chapter
        # pages where text fills only the top half).
        if full_height:
            y1 = 0
            y2 = h_img

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # Build output filename
        if labels is not None:
            label = labels[idx - 1] if idx - 1 < len(labels) else str(idx)
            out_name = name_fn(stem, label) + ".png"
        else:
            out_name = name_fn(stem, idx) + ".png"

        out_path = output_dir / out_name
        if not out_path.exists():
            cv2.imwrite(str(out_path), crop)
            count += 1

    return count


# ── Volume processing ─────────────────────────────────────────────────────────

def process_volume(vol: int, cfg: dict, level_cfg: dict,
                   model, output_base: Path, conf: float, iou: float):
    src_dir = output_base / str(vol) / level_cfg["source_sub"]
    out_dir = output_base / str(vol) / level_cfg["output_sub"]

    if not src_dir.exists():
        log.warning(f"Volume {vol}: source directory not found: {src_dir}")
        return 0

    images = sorted(src_dir.glob("*.png"))
    if not images:
        log.warning(f"Volume {vol}: no PNG files in {src_dir}")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"  Volume {vol}: {len(images)} source images → {out_dir}")

    total = 0
    for img_path in tqdm(images, desc=f"  Vol {vol}", leave=False):
        total += segment_image(
            img_path     = img_path,
            model        = model,
            output_dir   = out_dir,
            sort_axis    = level_cfg["sort_axis"],
            labels       = level_cfg["labels"],
            name_fn_key  = level_cfg["name_fn"],
            conf         = conf,
            iou          = iou,
            max_det      = level_cfg["max_det"],
            full_height  = level_cfg["full_height"],
            padding      = PADDING,
        )

    return total


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run YOLO segmentation")
    parser.add_argument("--level", required=True, choices=list(LEVELS),
                        help="Segmentation level to run")
    parser.add_argument("--volumes", type=int, nargs="+", default=None)
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--conf", type=float, default=None,
                        help="YOLO confidence threshold (overrides config, default 0.25)")
    parser.add_argument("--iou", type=float, default=None,
                        help="NMS IoU threshold — lower = more aggressive merging of "
                             "overlapping boxes (overrides config, default 0.45)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    from ultralytics import YOLO

    output_base = ROOT / cfg["output_base_dir"]
    volumes     = args.volumes or cfg.get("volumes", [1, 2, 3, 4, 5])
    conf        = args.conf if args.conf is not None else cfg.get("yolo_confidence", 0.25)
    iou         = args.iou  if args.iou  is not None else cfg.get("yolo_iou",        0.45)
    level_cfg   = LEVELS[args.level]
    model_path  = ROOT / cfg[level_cfg["model_key"]]

    if not model_path.exists():
        log.error(f"Model not found: {model_path}")
        log.error(f"Train it first:  python 01_segment/train.py "
                  f"--annotations data/annotations/... --model {model_path}")
        return 1

    log.info("=" * 60)
    log.info(f"SEGMENT — level: {args.level}")
    log.info(f"  Model:   {model_path}")
    log.info(f"  Conf:    {conf}  |  IoU: {iou}  |  max_det: {level_cfg['max_det']}")
    log.info(f"  Volumes: {volumes}")
    log.info("=" * 60)

    model = YOLO(str(model_path))
    total = 0

    for vol in volumes:
        n = process_volume(vol, cfg, level_cfg, model, output_base, conf, iou)
        log.info(f"  Volume {vol}: {n} new image(s) written")
        total += n

    log.info("=" * 60)
    log.info(f"Done — {total} image(s) written total")
    log.info("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
