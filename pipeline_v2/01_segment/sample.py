#!/usr/bin/env python3
"""
Sample images from pipeline output directories for YOLO annotation.

Randomly picks N images per volume from the specified level's output
directory and copies them into a flat samples folder ready for annotate.py.

Usage:
    python 01_segment/sample.py --level spreads  --n 50
    python 01_segment/sample.py --level pages    --n 50
    python 01_segment/sample.py --level columns  --n 50
"""

import argparse
import logging
import random
import shutil
import sys
import yaml
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent

LEVEL_DIR = {
    "spreads": "spreads",
    "pages":   "pages",
    "columns": "columns",
}


def main():
    parser = argparse.ArgumentParser(description="Sample images for annotation")
    parser.add_argument("--level", required=True, choices=list(LEVEL_DIR),
                        help="Which level to sample from")
    parser.add_argument("--n", type=int, default=50,
                        help="Images to sample per volume (default: 50)")
    parser.add_argument("--volumes", type=int, nargs="+", default=None,
                        help="Volumes to sample from (default: all in config)")
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_base = ROOT / cfg["output_base_dir"]
    volumes     = args.volumes or cfg.get("volumes", [1, 2, 3, 4, 5])

    out_dir = output_base / "samples" / args.level
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)

    log.info("=" * 60)
    log.info(f"SAMPLE — level: {args.level}, n={args.n} per volume")
    log.info(f"  Output: {out_dir}")
    log.info("=" * 60)

    total = 0
    for vol in volumes:
        src_dir = output_base / str(vol) / LEVEL_DIR[args.level]
        if not src_dir.exists():
            log.warning(f"Volume {vol}: {src_dir} not found — skipping")
            continue

        images = sorted(src_dir.glob("*.png"))
        if not images:
            log.warning(f"Volume {vol}: no PNG files in {src_dir}")
            continue

        k = min(args.n, len(images))
        sampled = random.sample(images, k)
        log.info(f"  Volume {vol}: {k}/{len(images)} images sampled")

        for img in sampled:
            dest = out_dir / f"V{vol}_{img.name}"
            if not dest.exists():
                shutil.copy(img, dest)
                total += 1

    log.info(f"Done — {total} new image(s) copied to {out_dir}")
    log.info(f"Next: python 01_segment/annotate.py --images {out_dir} "
             f"--output data/annotations/{args.level[:-1]}s "
             f"--class-name {'page' if args.level == 'spreads' else args.level[:-1]}")


if __name__ == "__main__":
    sys.exit(main())
