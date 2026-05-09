#!/usr/bin/env python3
"""
Train a YOLO detector from annotated data.

If the target model file already exists it is used as the starting point
(fine-tuning), otherwise training starts from the YOLOv8n base weights.

Usage:
    python 01_segment/train.py \\
        --annotations data/annotations/pages \\
        --model models/page_detector.pt \\
        --epochs 50

    python 01_segment/train.py \\
        --annotations data/annotations/entries \\
        --model models/entry_detector.pt \\
        --epochs 100
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import logging
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# Use symlink path to avoid apostrophe in OneDrive path, which YOLO strips internally
_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(description="Train a YOLO segmentation model")
    parser.add_argument("--annotations", required=True,
                        help="YOLO dataset directory (must contain data.yaml)")
    parser.add_argument("--model", required=True,
                        help="Path to save the trained model weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0,
                        help="Dataloader workers (default 0 — required on Windows "
                             "to avoid multiprocessing handle errors)")
    args = parser.parse_args()

    from ultralytics import YOLO

    annotations = Path(args.annotations)
    model_path  = ROOT / args.model
    data_yaml   = annotations / "data.yaml"

    if not data_yaml.exists():
        log.error(f"data.yaml not found in {annotations}")
        log.error("Run annotate.py first to create the dataset.")
        return 1

    model_path.parent.mkdir(parents=True, exist_ok=True)

    if model_path.exists():
        log.info(f"Fine-tuning from existing model: {model_path}")
        model = YOLO(str(model_path))
    else:
        log.info("Starting from base YOLOv8n weights")
        model = YOLO("yolov8n.pt")

    log.info("=" * 60)
    log.info("TRAINING")
    log.info(f"  Data:   {data_yaml}")
    log.info(f"  Model:  {model_path}")
    log.info(f"  Epochs: {args.epochs}  |  imgsz: {args.imgsz}  |  workers: {args.workers}")
    log.info("=" * 60)

    run_dir  = model_path.parent / "runs"
    run_name = model_path.stem

    try:
        model.train(
            data       = str(data_yaml),
            epochs     = args.epochs,
            imgsz      = args.imgsz,
            patience   = 15,
            save       = True,
            project    = str(run_dir),
            name       = run_name,
            exist_ok   = True,
            verbose    = True,
            workers    = args.workers,
        )
    except FileNotFoundError as e:
        # YOLO's final_eval strips apostrophes from paths (e.g. OneDrive-King's →
        # OneDrive-Kings), causing a spurious FileNotFoundError even though
        # training and weight-saving succeeded. Ignore and proceed to copy best.pt.
        if "best.pt" not in str(e):
            raise
        log.warning("YOLO path-sanitisation bug hit during final eval — training weights are intact")

    best = run_dir / run_name / "weights" / "best.pt"
    if best.exists():
        shutil.copy(best, model_path)
        log.info(f"✓ Best weights saved to {model_path}")
    else:
        log.error("Training finished but best.pt not found")
        return 1


if __name__ == "__main__":
    sys.exit(main())
