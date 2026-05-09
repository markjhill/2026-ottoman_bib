#!/usr/bin/env python3
"""
Interactive YOLO annotation tool.

Draw bounding boxes on images to create training data for the page,
column, and entry detectors.

Controls:
    click-drag  draw a bounding box
    d           delete the last box
    n           save and move to next image
    q           save progress and quit

Usage:
    # Annotate page boundaries in spread images
    python 01_segment/annotate.py \\
        --images output/samples/spreads \\
        --output data/annotations/pages \\
        --class-name page

    # Annotate column boundaries in page images
    python 01_segment/annotate.py \\
        --images output/samples/pages \\
        --output data/annotations/columns \\
        --class-name column

    # Annotate entry boundaries in column images
    python 01_segment/annotate.py \\
        --images output/samples/columns \\
        --output data/annotations/entries \\
        --class-name entry
"""

import argparse
import hashlib
import json
import sys
import yaml
from pathlib import Path

import cv2

CLASS_ID  = 0
VAL_RATIO = 0.2

HELP_LINES = [
    "click-drag : draw box",
    "d          : delete last",
    "n          : save + next",
    "q          : save + quit",
]


class Annotator:
    def __init__(self, image_dir: Path, output_dir: Path,
                 class_name: str, max_height: int):
        self.image_dir  = image_dir
        self.output_dir = output_dir
        self.class_name = class_name
        self.max_height = max_height

        for sub in ("train/images", "train/labels", "val/images", "val/labels"):
            (output_dir / sub).mkdir(parents=True, exist_ok=True)

        self.progress_file = output_dir / "progress.json"
        self.progress = json.loads(self.progress_file.read_text()) \
            if self.progress_file.exists() else {}

        self._write_data_yaml()

        self.images      = sorted(image_dir.glob("*.png"))
        self.boxes       = []
        self.drag_start  = None
        self.drag_cur    = None
        self.scale       = 1.0

    # ── YOLO data.yaml ────────────────────────────────────────────────────────

    def _write_data_yaml(self):
        cfg = {
            "path":  str(self.output_dir.absolute()),
            "train": "train/images",
            "val":   "val/images",
            "nc":    1,
            "names": [self.class_name],
        }
        data_yaml = self.output_dir / "data.yaml"
        with open(data_yaml, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"✓ data.yaml → {data_yaml}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _is_val(self, name: str) -> bool:
        h = hashlib.md5(name.encode()).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF < VAL_RATIO

    def _yolo_line(self, box, w, h) -> str:
        x1, y1, x2, y2 = box
        # Clamp edges to image bounds before normalising
        x1 = max(0, min(w, x1));  x2 = max(0, min(w, x2))
        y1 = max(0, min(h, y1));  y2 = max(0, min(h, y2))
        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = abs(x2 - x1) / w
        bh = abs(y2 - y1) / h
        return f"{CLASS_ID} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"

    # ── Mouse callback ────────────────────────────────────────────────────────

    def _mouse(self, event, x, y, flags, _):
        # Clamp display coordinates to the visible image area
        dw = int(self._cur_w * self.scale)
        dh = int(self._cur_h * self.scale)
        x  = max(0, min(dw - 1, x))
        y  = max(0, min(dh - 1, y))

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_cur   = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
            self.drag_cur = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
            s = self.scale
            self.boxes.append((
                int(self.drag_start[0] / s), int(self.drag_start[1] / s),
                int(x / s),                  int(y / s),
            ))
            self.drag_start = self.drag_cur = None

    # ── Save ──────────────────────────────────────────────────────────────────

    def _save(self, img_path: Path, img, w, h):
        is_val  = self._is_val(img_path.name)
        img_sub = "val/images" if is_val else "train/images"
        lbl_sub = "val/labels" if is_val else "train/labels"

        cv2.imwrite(str(self.output_dir / img_sub / img_path.name), img)

        lbl_path = self.output_dir / lbl_sub / (img_path.stem + ".txt")
        with open(lbl_path, "w") as f:
            for box in self.boxes:
                f.write(self._yolo_line(box, w, h) + "\n")

        self.progress[img_path.name] = True
        self.progress_file.write_text(json.dumps(self.progress, indent=2))

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        pending = [p for p in self.images if p.name not in self.progress]
        print(f"Images to annotate: {len(pending)}  (already done: "
              f"{len(self.progress)})")

        # Create the window once and pin it to the top-left of the screen.
        # Re-using the same window means the OS never repositions it between
        # images, so it stays wherever the user last moved it.
        WIN = "annotate"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WIN, 50, 30)
        cv2.setMouseCallback(WIN, self._mouse)

        for img_path in pending:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  ⚠ Could not read {img_path.name} — skipping")
                continue

            h, w = img.shape[:2]
            self._cur_w = w
            self._cur_h = h
            self.scale = min(1.0, self.max_height / h)
            dw = int(w * self.scale)
            dh = int(h * self.scale)
            base_disp = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)

            self.boxes      = []
            self.drag_start = None
            self.drag_cur   = None

            # Resize to match this image; don't move (preserve user's position)
            cv2.resizeWindow(WIN, dw, dh)
            cv2.imshow(WIN, base_disp)
            cv2.waitKey(1)

            while True:
                disp = base_disp.copy()
                s = self.scale

                # Draw committed boxes
                for x1, y1, x2, y2 in self.boxes:
                    cv2.rectangle(disp,
                                  (int(x1*s), int(y1*s)),
                                  (int(x2*s), int(y2*s)),
                                  (0, 200, 0), 2)

                # Draw rubber-band box
                if self.drag_start and self.drag_cur:
                    cv2.rectangle(disp, self.drag_start, self.drag_cur,
                                  (0, 0, 0), 1)

                # Help overlay
                for i, line in enumerate(HELP_LINES):
                    cv2.putText(disp, line, (10, 20 + i * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 0, 180), 1, cv2.LINE_AA)

                # Status
                cv2.putText(disp,
                            f"{img_path.name}  [{len(self.boxes)} box(es)]",
                            (10, dh - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (180, 180, 0), 1, cv2.LINE_AA)

                cv2.imshow(WIN, disp)
                key = cv2.waitKey(20) & 0xFF

                if key == ord("d") and self.boxes:
                    self.boxes.pop()
                elif key == ord("n"):
                    self._save(img_path, img, w, h)
                    break
                elif key == ord("q"):
                    cv2.destroyAllWindows()
                    print("✓ Progress saved — resume by re-running annotate.py")
                    return

        cv2.destroyAllWindows()
        print("✓ All images annotated")


def reset_image(output_dir: Path, image_name: str):
    """
    Remove all annotation artefacts for one image so annotate.py will
    present it again fresh.  Use this after replacing a bad sample.

    Removes (if present):
      train/images/{name}   or   val/images/{name}
      train/labels/{stem}.txt  or  val/labels/{stem}.txt
      the entry in progress.json
    """
    progress_file = output_dir / "progress.json"
    progress = json.loads(progress_file.read_text()) \
        if progress_file.exists() else {}

    stem = Path(image_name).stem
    removed = []

    for split in ("train", "val"):
        img = output_dir / split / "images" / image_name
        lbl = output_dir / split / "labels" / f"{stem}.txt"
        for p in (img, lbl):
            if p.exists():
                p.unlink()
                removed.append(str(p))

    if image_name in progress:
        del progress[image_name]
        progress_file.write_text(json.dumps(progress, indent=2))
        removed.append("progress.json entry")

    if removed:
        print(f"Cleared: {', '.join(removed)}")
        print(f"Re-run annotate.py — {image_name} will appear again.")
    else:
        print(f"{image_name} was not yet annotated — nothing to clear.")


def main():
    parser = argparse.ArgumentParser(description="Interactive YOLO annotation tool")
    parser.add_argument("--images", required=True,
                        help="Directory of images to annotate")
    parser.add_argument("--output", required=True,
                        help="Output directory for YOLO dataset")
    parser.add_argument("--class-name", default="entry",
                        choices=["page", "column", "entry"],
                        help="Object class being annotated (default: entry)")
    parser.add_argument("--max-height", type=int, default=900,
                        help="Max display window height in pixels (default: 900)")
    parser.add_argument("--reset", metavar="IMAGE",
                        help="Remove annotation artefacts for one image so it "
                             "can be re-annotated (use after replacing a bad sample)")
    args = parser.parse_args()

    if args.reset:
        reset_image(Path(args.output), args.reset)
        return

    Annotator(
        image_dir  = Path(args.images),
        output_dir = Path(args.output),
        class_name = args.class_name,
        max_height = args.max_height,
    ).run()


if __name__ == "__main__":
    sys.exit(main())
