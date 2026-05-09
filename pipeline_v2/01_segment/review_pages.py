#!/usr/bin/env python3
"""
Interactive review tool for suspect page/column images.

Reads the report produced by validate_pages.py and presents each pending
item for manual review.  Actions:

  Delete              -- move the file to trash/ (recoverable), mark resolved
  Split from Spread   -- draw bounding boxes around L and R pages on the spread
                         image; crops are written to pages/, bad file trashed
  Split Page -> Cols  -- drag a vertical line on the page image to define the
                         column boundary; L/R crops written to columns/
  Keep                -- mark as a false positive and skip

Image panels (main window and both dialogs):
  Scroll wheel        -- zoom in / out centred on cursor
  Right-click drag    -- pan
  Double-click        -- reset zoom to fit

Box-crop dialog (Split from Spread):
  Click "Draw L page" or "Draw R page", then left-click drag to draw a box.
  Boxes can be redrawn as many times as needed before confirming.

Progress is auto-saved after every action so the session can be resumed.

Usage:
    python 01_segment/review_pages.py
    python 01_segment/review_pages.py --report path/to/suspects.json
"""

import argparse
import json
import logging
import re
import shutil
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import yaml
from PIL import Image, ImageTk

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

ROOT        = Path(__file__).parent.parent
REPORT_PATH = ROOT / "data" / "page_review" / "suspects.json"
TRASH_DIR   = ROOT / "data" / "page_review" / "trash"

PAGE_RE = re.compile(r"^V_P(\d{3})_(.+)\.png$")

MIN_ZOOM = 0.05
MAX_ZOOM = 20.0


# ── Utilities ─────────────────────────────────────────────────────────────────

def trash_file(path: Path, vol: int):
    """Move a file to the trash directory with a vol-prefixed name."""
    TRASH_DIR.mkdir(parents=True, exist_ok=True)
    dest = TRASH_DIR / f"vol{vol}_{path.name}"
    if dest.exists():
        dest = TRASH_DIR / f"vol{vol}_{path.stem}_1{path.suffix}"
    shutil.move(str(path), str(dest))
    log.info(f"Trashed: {path.name} -> {dest.name}")


# ── Zoomable image canvas ─────────────────────────────────────────────────────

class ZoomableCanvas(tk.Canvas):
    """
    Canvas that displays a PIL image with:
      - scroll-wheel zoom centred on the cursor
      - left-click drag to pan
      - double-click to reset to fit-in-window

    Call load(path) to display an image, or clear(msg) for a placeholder.
    """

    DEBOUNCE_MS = 40   # redraw debounce on window resize

    def __init__(self, parent, bg="#1e1e1e", **kwargs):
        super().__init__(parent, bg=bg, highlightthickness=0, **kwargs)
        self._pil   = None        # full-resolution PIL Image
        self._photo = None        # current ImageTk.PhotoImage (keep ref)
        self._zoom  = 1.0         # relative to fit-in-canvas scale
        self._pan   = [0, 0]      # image origin in canvas coords (px)
        self._drag  = None        # drag start state
        self._after = None        # debounce handle

        self.bind("<Configure>",       self._on_resize)
        self.bind("<MouseWheel>",      self._on_scroll_win)   # Windows / macOS
        self.bind("<Button-4>",        self._on_scroll_up)    # Linux
        self.bind("<Button-5>",        self._on_scroll_down)  # Linux
        self.bind("<ButtonPress-1>",   self._on_drag_start)
        self.bind("<B1-Motion>",       self._on_drag)
        self.bind("<Double-Button-1>", self._reset_zoom)

    # ── Public API ────────────────────────────────────────────────────────

    def load(self, path: Path):
        """Load and display an image from disk, resetting zoom/pan."""
        if path and path.exists():
            try:
                self._pil = Image.open(str(path))
            except Exception as exc:
                self._pil = None
                self._show_text(f"Error loading image:\n{exc}", "#cc4444")
                return
        else:
            self._pil = None
        self._zoom = 1.0
        self._pan  = [0, 0]
        self._redraw()

    def load_pil(self, pil_image: Image.Image):
        """Display a pre-built PIL image (e.g. a composite), resetting zoom/pan."""
        self._pil  = pil_image
        self._zoom = 1.0
        self._pan  = [0, 0]
        self._redraw()

    def clear(self, msg=""):
        """Remove the image and show a placeholder message."""
        self._pil = None
        self.delete("all")
        if msg:
            cw = self.winfo_width()  or int(self.cget("width"))
            ch = self.winfo_height() or int(self.cget("height"))
            self.create_text(cw // 2, ch // 2, text=msg,
                             fill="#555555", font=("Helvetica", 12),
                             justify="center")

    # ── Zoom / pan internals ──────────────────────────────────────────────

    def _fit_scale(self):
        """Scale factor to fit the image inside the current canvas."""
        if self._pil is None:
            return 1.0
        cw = max(self.winfo_width(),  1)
        ch = max(self.winfo_height(), 1)
        iw, ih = self._pil.size
        return min(cw / iw, ch / ih)

    def _total_scale(self):
        return self._fit_scale() * self._zoom

    def _redraw(self):
        self.delete("all")
        if self._pil is None:
            return

        ts    = self._total_scale()
        iw, ih = self._pil.size
        dw    = max(1, int(iw * ts))
        dh    = max(1, int(ih * ts))

        # Centre when zoom == 1 (i.e. fit-to-window)
        if abs(self._zoom - 1.0) < 1e-6:
            cw = max(self.winfo_width(),  1)
            ch = max(self.winfo_height(), 1)
            self._pan = [(cw - dw) // 2, (ch - dh) // 2]

        resized     = self._pil.resize((dw, dh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self.create_image(self._pan[0], self._pan[1],
                          anchor="nw", image=self._photo)

    def _apply_zoom(self, factor: float, cx: int, cy: int):
        old = self._zoom
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, old * factor))
        actual = self._zoom / old
        self._pan[0] = int(cx - actual * (cx - self._pan[0]))
        self._pan[1] = int(cy - actual * (cy - self._pan[1]))
        self._redraw()

    def _reset_zoom(self, _event=None):
        self._zoom = 1.0
        self._redraw()

    # ── Event handlers ────────────────────────────────────────────────────

    def _on_resize(self, _event):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(self.DEBOUNCE_MS, self._redraw)

    def _on_scroll_win(self, event):
        f = 1.15 if event.delta > 0 else 1 / 1.15
        self._apply_zoom(f, event.x, event.y)

    def _on_scroll_up(self, event):
        self._apply_zoom(1.15, event.x, event.y)

    def _on_scroll_down(self, event):
        self._apply_zoom(1 / 1.15, event.x, event.y)

    def _on_drag_start(self, event):
        self._drag = (event.x, event.y, self._pan[0], self._pan[1])

    def _on_drag(self, event):
        if self._drag is None:
            return
        sx, sy, spx, spy = self._drag
        self._pan[0] = spx + (event.x - sx)
        self._pan[1] = spy + (event.y - sy)
        self._redraw()

    def _show_text(self, msg, colour="#555555"):
        self.delete("all")
        cw = self.winfo_width()  or int(self.cget("width"))
        ch = self.winfo_height() or int(self.cget("height"))
        self.create_text(cw // 2, ch // 2, text=msg, fill=colour,
                         font=("Helvetica", 12), justify="center")


# ── Shared zoom/pan mixin for dialogs ────────────────────────────────────────

class _ZoomPanMixin:
    """
    Adds scroll-to-zoom and right-click-drag-to-pan to a tk.Toplevel that
    owns self.canvas, self.orig_w, self.orig_h, self._pil_orig, self._zoom,
    self._pan, and self._photo.  Subclass must implement _redraw().
    """

    DEBOUNCE_MS = 40

    def _zp_bind(self):
        self.canvas.bind("<MouseWheel>",      self._zp_scroll_win)
        self.canvas.bind("<Button-4>",        lambda e: self._zp_zoom(1.15, e.x, e.y))
        self.canvas.bind("<Button-5>",        lambda e: self._zp_zoom(1/1.15, e.x, e.y))
        self.canvas.bind("<Double-Button-1>", self._zp_reset)
        self.canvas.bind("<ButtonPress-3>",   self._zp_pan_start)
        self.canvas.bind("<B3-Motion>",       self._zp_pan_drag)
        self.canvas.bind("<Configure>",       self._zp_resize)
        self._zp_after    = None
        self._zp_pan_drag_state = None

    def _fit_scale(self):
        cw = max(self.canvas.winfo_width(),  1)
        ch = max(self.canvas.winfo_height(), 1)
        return min(cw / self.orig_w, ch / self.orig_h)

    def _total_scale(self):
        return self._fit_scale() * self._zoom

    def _canvas_to_orig(self, cx, cy):
        ts = self._total_scale()
        ox = (cx - self._pan[0]) / ts
        oy = (cy - self._pan[1]) / ts
        return (int(max(0, min(self.orig_w, ox))),
                int(max(0, min(self.orig_h, oy))))

    def _orig_to_canvas(self, ox, oy):
        ts = self._total_scale()
        return int(ox * ts + self._pan[0]), int(oy * ts + self._pan[1])

    def _centre_pan(self):
        """Set pan so the image is centred in the canvas (used at zoom==1)."""
        cw = max(self.canvas.winfo_width(),  1)
        ch = max(self.canvas.winfo_height(), 1)
        ts = self._total_scale()
        dw = max(1, int(self.orig_w * ts))
        dh = max(1, int(self.orig_h * ts))
        self._pan = [(cw - dw) // 2, (ch - dh) // 2]

    def _render_base(self):
        """Render the base image at current zoom/pan. Returns (dw, dh)."""
        ts = self._total_scale()
        dw = max(1, int(self.orig_w * ts))
        dh = max(1, int(self.orig_h * ts))
        if abs(self._zoom - 1.0) < 1e-6:
            self._centre_pan()
        resized     = self._pil_orig.resize((dw, dh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(self._pan[0], self._pan[1],
                                 anchor="nw", image=self._photo)
        return dw, dh

    def _zp_scroll_win(self, event):
        f = 1.15 if event.delta > 0 else 1 / 1.15
        self._zp_zoom(f, event.x, event.y)

    def _zp_zoom(self, factor, cx, cy):
        old        = self._zoom
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, old * factor))
        actual     = self._zoom / old
        self._pan[0] = int(cx - actual * (cx - self._pan[0]))
        self._pan[1] = int(cy - actual * (cy - self._pan[1]))
        self._redraw()

    def _zp_reset(self, _=None):
        self._zoom = 1.0
        self._redraw()

    def _zp_pan_start(self, event):
        self._zp_pan_drag_state = (event.x, event.y,
                                   self._pan[0], self._pan[1])

    def _zp_pan_drag(self, event):
        if self._zp_pan_drag_state is None:
            return
        sx, sy, spx, spy = self._zp_pan_drag_state
        self._pan[0] = spx + (event.x - sx)
        self._pan[1] = spy + (event.y - sy)
        self._redraw()

    def _zp_resize(self, _event):
        if self._zp_after:
            self.after_cancel(self._zp_after)
        self._zp_after = self.after(self.DEBOUNCE_MS, self._redraw)


# ── Box-crop dialog (Split from Spread) ──────────────────────────────────────

class BoxCropDialog(_ZoomPanMixin, tk.Toplevel):
    """
    Resizable modal dialog for defining two bounding boxes on a spread image.

    The user draws a box around the left page (L) and the right page (R).
    Boxes are stored in original image coordinates so they survive resize/zoom.

    Controls:
      Click a mode button, then left-click drag on the image to draw the box.
      Redraw at any time by clicking the mode button again and dragging.
      Right-click drag -- pan    |    Scroll -- zoom    |    Double-click -- reset

    Callback: on_confirm(boxes, img_path)
      boxes -- {"L": (x1,y1,x2,y2), "R": (x1,y1,x2,y2)}  in original px
    """

    BOX_COLOURS = {"L": "#4a9eff", "R": "#ff6b6b"}
    MIN_BOX_PX  = 10   # ignore boxes smaller than this

    def __init__(self, parent, img_path: Path, on_confirm,
                 title="Define page crops",
                 instruction=(
                     "Click a mode button, then drag to draw a box around each page."
                     "  Right-drag: pan   Scroll: zoom   Dbl-click: reset zoom"
                 )):
        tk.Toplevel.__init__(self, parent)
        self.title(title)
        self.grab_set()
        self.resizable(True, True)
        self.minsize(700, 500)
        self.configure(bg="#2b2b2b")

        self.img_path   = img_path
        self.on_confirm = on_confirm
        self._photo     = None
        self._zoom      = 1.0
        self._pan       = [0, 0]

        self._pil_orig           = Image.open(str(img_path))
        self.orig_w, self.orig_h = self._pil_orig.size

        # Boxes in original image coords; None until drawn
        self.boxes = {"L": None, "R": None}
        self.mode  = "L"

        # Live drawing state
        self._drawing      = False
        self._draw_anchor  = None   # (orig_x, orig_y) where drag started
        self._draw_current = None   # (orig_x, orig_y) current mouse position

        self._build_ui(instruction)
        self._zp_bind()
        # Rebind left-click for drawing (overrides any zp defaults)
        self.canvas.bind("<ButtonPress-1>",   self._draw_start)
        self.canvas.bind("<B1-Motion>",       self._draw_drag)
        self.canvas.bind("<ButtonRelease-1>", self._draw_end)

        self.after(50, self._redraw)

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self, instruction):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Row 0: instruction
        tk.Label(self, text=instruction, fg="white", bg="#2b2b2b",
                 font=("Helvetica", 10), wraplength=900, justify="left"
                 ).grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 2))

        # Row 1: canvas
        self.canvas = tk.Canvas(self, bg="black",
                                cursor="crosshair", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=10, pady=4)

        # Row 2: status + mode buttons + confirm/cancel
        bot = tk.Frame(self, bg="#2b2b2b")
        bot.grid(row=2, column=0, pady=(2, 10), padx=10, sticky="ew")
        bot.columnconfigure(0, weight=1)

        self.status_var = tk.StringVar()
        tk.Label(bot, textvariable=self.status_var,
                 fg="#aaaaaa", bg="#2b2b2b",
                 font=("Courier", 9), anchor="w"
                 ).grid(row=0, column=0, sticky="w")

        btn_frame = tk.Frame(bot, bg="#2b2b2b")
        btn_frame.grid(row=0, column=1)

        self.mode_btns = {}
        for i, side in enumerate(("L", "R")):
            b = tk.Button(
                btn_frame,
                text=f"Draw {side} page",
                command=lambda s=side: self._set_mode(s),
                bg=self.BOX_COLOURS[side] if side == self.mode else "#444444",
                fg="white", font=("Helvetica", 10), width=13, pady=3,
            )
            b.grid(row=0, column=i, padx=3)
            self.mode_btns[side] = b

        tk.Frame(btn_frame, bg="#2b2b2b", width=15).grid(row=0, column=2)

        self.btn_confirm = tk.Button(
            btn_frame, text="Confirm",
            command=self._confirm,
            bg="#27ae60", fg="white",
            font=("Helvetica", 10), width=10, pady=3, state="disabled",
        )
        self.btn_confirm.grid(row=0, column=3, padx=3)

        tk.Button(btn_frame, text="Cancel",
                  command=self.destroy,
                  bg="#c0392b", fg="white",
                  font=("Helvetica", 10), width=8, pady=3
                  ).grid(row=0, column=4, padx=3)

        self._update_status()

    # ── Mode ──────────────────────────────────────────────────────────────

    def _set_mode(self, side: str):
        self.mode = side
        for s, btn in self.mode_btns.items():
            btn.config(bg=self.BOX_COLOURS[s] if s == side else "#444444")

    # ── Drawing ───────────────────────────────────────────────────────────

    def _draw_start(self, event):
        self._drawing     = True
        self._draw_anchor  = self._canvas_to_orig(event.x, event.y)
        self._draw_current = self._draw_anchor

    def _draw_drag(self, event):
        if self._drawing:
            self._draw_current = self._canvas_to_orig(event.x, event.y)
            self._redraw()

    def _draw_end(self, event):
        if not self._drawing:
            return
        self._drawing = False
        x1, y1 = self._draw_anchor
        x2, y2 = self._canvas_to_orig(event.x, event.y)
        bx1, bx2 = sorted((x1, x2))
        by1, by2 = sorted((y1, y2))
        if (bx2 - bx1) >= self.MIN_BOX_PX and (by2 - by1) >= self.MIN_BOX_PX:
            self.boxes[self.mode] = (bx1, by1, bx2, by2)
            # Auto-advance to the other side if it hasn't been drawn yet
            other = "R" if self.mode == "L" else "L"
            if self.boxes[other] is None:
                self._set_mode(other)
        self._draw_anchor  = None
        self._draw_current = None
        self._update_confirm()
        self._update_status()
        self._redraw()

    # ── Redraw ────────────────────────────────────────────────────────────

    def _redraw(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return

        self._render_base()

        # Committed boxes
        for side, box in self.boxes.items():
            if box:
                self._draw_box(box, self.BOX_COLOURS[side], label=side)

        # In-progress box
        if self._drawing and self._draw_anchor and self._draw_current:
            x1, y1 = self._draw_anchor
            x2, y2 = self._draw_current
            live_box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            self._draw_box(live_box, self.BOX_COLOURS[self.mode],
                           label=None, dashed=True)

    def _draw_box(self, box, colour, label=None, dashed=False):
        x1, y1, x2, y2 = box
        cx1, cy1 = self._orig_to_canvas(x1, y1)
        cx2, cy2 = self._orig_to_canvas(x2, y2)
        dash = (6, 3) if dashed else ()
        self.canvas.create_rectangle(cx1, cy1, cx2, cy2,
                                     outline=colour, width=2, dash=dash)
        if label:
            self.canvas.create_text(
                cx1 + 6, cy1 + 5, anchor="nw",
                text=label, fill=colour, font=("Helvetica", 14, "bold"),
            )

    # ── Status / confirm ──────────────────────────────────────────────────

    def _update_status(self):
        parts = []
        for side in ("L", "R"):
            b = self.boxes[side]
            if b:
                parts.append(
                    f"{side}: ({b[0]},{b[1]})-({b[2]},{b[3]})  "
                    f"[{b[2]-b[0]}x{b[3]-b[1]}px]"
                )
            else:
                parts.append(f"{side}: not drawn")
        self.status_var.set("   ".join(parts))

    def _update_confirm(self):
        ok = all(self.boxes[s] is not None for s in ("L", "R"))
        self.btn_confirm.config(state="normal" if ok else "disabled")

    def _confirm(self):
        boxes = dict(self.boxes)
        self.destroy()
        self.on_confirm(boxes, self.img_path)


# ── Column split dialog (line-based) ─────────────────────────────────────────

class SplitDialog(_ZoomPanMixin, tk.Toplevel):
    """
    Resizable modal window with a draggable vertical split line.

    Split position is stored in original-image pixel coordinates so it
    survives resize and zoom.  Callback: on_confirm(x_orig, img_path).

    Controls: left-click drag -- move line  |  right-drag -- pan  |  scroll -- zoom
    """

    def __init__(self, parent, img_path: Path, on_confirm,
                 title="Split Image",
                 instruction="Left-drag: move split line   Right-drag: pan   Scroll: zoom"):
        tk.Toplevel.__init__(self, parent)
        self.title(title)
        self.grab_set()
        self.resizable(True, True)
        self.minsize(600, 400)
        self.configure(bg="#2b2b2b")

        self.img_path    = img_path
        self.on_confirm  = on_confirm
        self._photo      = None
        self._zoom       = 1.0
        self._pan        = [0, 0]

        self._pil_orig           = Image.open(str(img_path))
        self.orig_w, self.orig_h = self._pil_orig.size
        self.split_x_orig        = self.orig_w // 2

        self._build_ui(instruction)
        self._zp_bind()
        self.canvas.bind("<ButtonPress-1>",   self._on_move)
        self.canvas.bind("<B1-Motion>",       self._on_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_move)

        self.after(50, self._redraw)

    def _build_ui(self, instruction):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        tk.Label(self, text=instruction, fg="white", bg="#2b2b2b",
                 font=("Helvetica", 10)
                 ).grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 0))

        self.coord_var = tk.StringVar()
        tk.Label(self, textvariable=self.coord_var, fg="#aaaaaa", bg="#2b2b2b",
                 font=("Courier", 9)
                 ).grid(row=0, column=0, pady=(26, 0))

        self.canvas = tk.Canvas(self, bg="black",
                                cursor="sb_h_double_arrow",
                                highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=10, pady=6)

        btn_frame = tk.Frame(self, bg="#2b2b2b")
        btn_frame.grid(row=2, column=0, pady=(0, 10))
        tk.Button(btn_frame, text="Confirm Split",
                  command=self._confirm, bg="#27ae60", fg="white",
                  font=("Helvetica", 11), width=16, pady=4
                  ).grid(row=0, column=0, padx=6)
        tk.Button(btn_frame, text="Cancel",
                  command=self.destroy, bg="#c0392b", fg="white",
                  font=("Helvetica", 11), width=12, pady=4
                  ).grid(row=0, column=1, padx=6)

    def _redraw(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        self._render_base()
        lx, _ = self._orig_to_canvas(self.split_x_orig, 0)
        self.canvas.create_line(lx, 0, lx, ch,
                                fill="red", width=2, dash=(8, 4))
        self._update_label()

    def _on_move(self, event):
        ox, _ = self._canvas_to_orig(event.x, event.y)
        self.split_x_orig = max(1, min(self.orig_w - 1, ox))
        self._redraw()

    def _update_label(self):
        pct = 100.0 * self.split_x_orig / self.orig_w
        self.coord_var.set(
            f"x = {self.split_x_orig}px  ({pct:.1f}% from left)   "
            f"Left: {self.split_x_orig}px   Right: {self.orig_w - self.split_x_orig}px"
        )

    def _confirm(self):
        x = self.split_x_orig
        self.destroy()
        self.on_confirm(x, self.img_path)


# ── Main review app ───────────────────────────────────────────────────────────

class ReviewApp(tk.Tk):

    COLOURS = {
        "bg":      "#2b2b2b",
        "info_bg": "#333333",
        "fg":      "#dddddd",
        "white":   "#ffffff",
    }

    def __init__(self, report_path: Path):
        super().__init__()
        self.report_path = report_path
        self.items       = self._load_report()
        self.idx         = self._first_pending()

        self.title("Page Review — Ottoman Bibliography Pipeline v2")
        self.resizable(True, True)
        self.minsize(900, 600)
        self.configure(bg=self.COLOURS["bg"])

        self._build_ui()
        self._show_current()

    # ── Report I/O ────────────────────────────────────────────────────────

    def _load_report(self):
        if not self.report_path.exists():
            log.error(f"Report not found: {self.report_path}")
            log.error("Run validate_pages.py first.")
            sys.exit(1)
        with open(self.report_path) as f:
            data = json.load(f)
        if not data:
            log.info("Report is empty — nothing to review.")
            sys.exit(0)
        return data

    def _save_report(self):
        with open(self.report_path, "w") as f:
            json.dump(self.items, f, indent=2)

    def _first_pending(self):
        for i, s in enumerate(self.items):
            if s["status"] == "pending":
                return i
        return len(self.items)

    # ── UI construction ───────────────────────────────────────────────────

    def _build_ui(self):
        C = self.COLOURS

        # ── Grid weights: row 1 (image panels) expands ───────────────────
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Row 0 — progress label
        top = tk.Frame(self, bg=C["bg"])
        top.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 0))
        self.progress_var = tk.StringVar()
        tk.Label(top, textvariable=self.progress_var,
                 fg=C["white"], bg=C["bg"],
                 font=("Helvetica", 12, "bold")).pack(side="left")
        tk.Label(top, text="  Scroll: zoom   Drag: pan   Double-click: reset zoom",
                 fg="#666666", bg=C["bg"],
                 font=("Helvetica", 9)).pack(side="left")

        # Row 1 — image panels (expand with window)
        mid = tk.Frame(self, bg=C["bg"])
        mid.grid(row=1, column=0, sticky="nsew", padx=12, pady=8)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=1)
        mid.rowconfigure(0, weight=1)

        def panel(label_text, col):
            frame = tk.LabelFrame(mid, text=label_text,
                                  fg=C["fg"], bg=C["bg"],
                                  font=("Helvetica", 10))
            frame.grid(row=0, column=col, sticky="nsew",
                       padx=(0, 6) if col == 0 else (6, 0))
            frame.columnconfigure(0, weight=1)
            frame.rowconfigure(0, weight=1)
            canvas = ZoomableCanvas(frame)
            canvas.grid(row=0, column=0, sticky="nsew")
            return frame, canvas

        self._suspect_frame, self.suspect_canvas = panel("Flagged image", 0)
        self._spread_frame,  self.spread_canvas  = panel("Source spread",  1)

        # Row 2 — info panel
        info_frame = tk.Frame(self, bg=C["info_bg"])
        info_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 4))
        self.info_var = tk.StringVar()
        tk.Label(info_frame, textvariable=self.info_var,
                 fg=C["fg"], bg=C["info_bg"],
                 font=("Courier", 9), justify="left", anchor="w"
                 ).pack(fill="x", padx=10, pady=4)

        # Row 3 — action buttons
        btn_frame = tk.Frame(self, bg=C["bg"])
        btn_frame.grid(row=3, column=0, pady=(2, 4))
        kw = dict(font=("Helvetica", 11), width=20, pady=4)

        self.btn_delete = tk.Button(
            btn_frame, text="Delete", command=self._action_delete,
            bg="#c0392b", fg="white", **kw)
        self.btn_delete.grid(row=0, column=0, padx=4)

        self.btn_split_spread = tk.Button(
            btn_frame, text="Split from Spread",
            command=self._action_split_spread, bg="#2980b9", fg="white", **kw)
        self.btn_split_spread.grid(row=0, column=1, padx=4)

        self.btn_split_page = tk.Button(
            btn_frame, text="Split Page -> Cols",
            command=self._action_split_page, bg="#8e44ad", fg="white", **kw)
        self.btn_split_page.grid(row=0, column=2, padx=4)

        self.btn_keep = tk.Button(
            btn_frame, text="Keep", command=self._action_keep,
            bg="#27ae60", fg="white", **kw)
        self.btn_keep.grid(row=0, column=3, padx=4)

        # Row 4 — navigation
        nav = tk.Frame(self, bg=C["bg"])
        nav.grid(row=4, column=0, pady=(0, 10))
        tk.Button(nav, text="<- Back", command=self._go_back,
                  bg="#555555", fg="white",
                  font=("Helvetica", 10), width=10, pady=3
                  ).pack(side="left", padx=4)

    # ── Display ───────────────────────────────────────────────────────────

    def _show_current(self):
        while self.idx < len(self.items) and self.items[self.idx]["status"] != "pending":
            self.idx += 1

        if self.idx >= len(self.items):
            self._show_done()
            return

        s       = self.items[self.idx]
        total   = len(self.items)
        pending = sum(1 for x in self.items if x["status"] == "pending")
        self.progress_var.set(
            f"Item {self.idx + 1} of {total}   ({pending} pending)"
        )

        self.suspect_canvas.load(Path(s["path"]))

        # For extra detections, prefer showing the existing L + R siblings so
        # the user can judge whether the extra image is already covered.
        # If neither sibling exists (YOLO only produced this one box for the
        # spread) fall back to the source spread.
        if s.get("reason") == "extra_detection":
            composite, found = self._sibling_composite(Path(s["path"]))
            if composite:
                self.spread_canvas.load_pil(composite)
                self._spread_frame.config(
                    text=f"Existing pages for this spread ({found})"
                )
            else:
                # No siblings — show the spread so the user sees the full context
                spread_p = Path(s["spread_path"]) if s.get("spread_path") else None
                if spread_p and spread_p.exists():
                    self.spread_canvas.load(spread_p)
                    self._spread_frame.config(
                        text="Source spread  (no L/R siblings found)"
                    )
                else:
                    self.spread_canvas.clear("No siblings or spread available")
                    self._spread_frame.config(
                        text="Source spread  (no L/R siblings found)"
                    )
        else:
            spread_p = Path(s["spread_path"]) if s.get("spread_path") else None
            if spread_p and spread_p.exists():
                self.spread_canvas.load(spread_p)
            else:
                self.spread_canvas.clear("Spread image not available")
            self._spread_frame.config(text="Source spread")

        w  = s.get("width",  "?")
        h  = s.get("height", "?")
        mw = s.get("median_width",  "")
        mh = s.get("median_height", "")
        median_str = f"    Median: {mw}x{mh}px" if mw else ""
        self.info_var.set(
            f"File:    {Path(s['path']).name}   Vol: {s['vol']}\n"
            f"Size:    {w}x{h}px{median_str}\n"
            f"Spread:  {s['spread']}\n"
            f"Reason:  [{s['reason']}]  {s['reason_detail']}"
        )

        col_reasons = {"single_column", "no_columns"}
        self.btn_split_page.config(
            state="normal" if s.get("reason") in col_reasons else "disabled"
        )

    def _sibling_composite(self, flagged_path: Path):
        """
        For an extra-detection page (e.g. V_P003_3.png), locate the siblings
        V_P003_L.png and V_P003_R.png and return them composited side-by-side.

        Returns (composite_PIL_image, label_string) if at least one sibling
        exists, or (None, "") if neither is found (e.g. YOLO only produced
        the extra box for this spread and L/R were never written).
        """
        m = PAGE_RE.match(flagged_path.name)
        if not m:
            return None, ""
        spread_num = m.group(1)
        pages_dir  = flagged_path.parent

        sibling_paths = [
            pages_dir / f"V_P{spread_num}_L.png",
            pages_dir / f"V_P{spread_num}_R.png",
        ]
        imgs = []
        for p in sibling_paths:
            if p.exists():
                try:
                    imgs.append((p.stem[-1], Image.open(str(p))))
                except Exception:
                    pass

        if not imgs:
            return None, ""

        found_labels = " + ".join(label for label, _ in imgs)

        GAP     = 6
        LABEL_H = 28

        max_h   = max(img.height for _, img in imgs)
        total_w = sum(img.width  for _, img in imgs) + GAP * (len(imgs) - 1)
        comp    = Image.new("RGB", (total_w, max_h + LABEL_H), (30, 30, 30))

        from PIL import ImageDraw
        draw = ImageDraw.Draw(comp)
        x = 0
        for label, img in imgs:
            comp.paste(img, (x, LABEL_H))
            draw.rectangle([x, 0, x + img.width, LABEL_H - 1], fill=(50, 50, 50))
            draw.text((x + img.width // 2, LABEL_H // 2), label,
                      fill="#ffffff", anchor="mm")
            x += img.width + GAP

        return comp, found_labels

    def _show_done(self):
        self.suspect_canvas.clear("All done!")
        self.spread_canvas.clear("")
        self.progress_var.set("Review complete")
        self.info_var.set("All pending items have been reviewed.")
        for btn in (self.btn_delete, self.btn_split_spread,
                    self.btn_split_page, self.btn_keep):
            btn.config(state="disabled")

    # ── Resolution helpers ────────────────────────────────────────────────

    def _resolve(self, status: str):
        self.items[self.idx]["status"] = status
        self._save_report()
        self.idx += 1
        self._show_current()

    def _go_back(self):
        if self.idx > 0:
            self.idx -= 1
            self._show_current()

    # ── Actions ───────────────────────────────────────────────────────────

    def _action_delete(self):
        s = self.items[self.idx]
        p = Path(s["path"])
        if p.exists():
            trash_file(p, s["vol"])
        else:
            log.warning(f"File already gone: {p.name}")
        self._resolve("deleted")

    def _action_keep(self):
        log.info(f"Kept (false positive): {Path(self.items[self.idx]['path']).name}")
        self._resolve("kept")

    def _action_split_spread(self):
        """
        Show the source spread; user draws bounding boxes around the L and R
        pages to produce fresh V_P{n}_L.png and V_P{n}_R.png in pages/.
        The bad file is trashed.  Boxes can exclude page numbers / margins,
        matching what the YOLO model was trained to detect.
        """
        s  = self.items[self.idx]
        sp = Path(s["spread_path"]) if s.get("spread_path") else None
        if not sp or not sp.exists():
            messagebox.showerror("No spread", "Source spread image not found.")
            return

        pages_dir  = Path(s["path"]).parent
        spread_num = s["spread"].lstrip("S")
        out_L      = pages_dir / f"V_P{spread_num}_L.png"
        out_R      = pages_dir / f"V_P{spread_num}_R.png"

        def on_confirm(boxes: dict, img_path: Path):
            img = cv2.imread(str(img_path))
            if img is None:
                messagebox.showerror("Read error", f"Cannot read {img_path.name}")
                return
            h, w = img.shape[:2]

            outputs = {"L": out_L, "R": out_R}
            for side, box in boxes.items():
                x1, y1, x2, y2 = box
                x1 = max(0, min(w, x1));  x2 = max(0, min(w, x2))
                y1 = max(0, min(h, y1));  y2 = max(0, min(h, y2))
                crop = img[y1:y2, x1:x2]
                cv2.imwrite(str(outputs[side]), crop)
                log.info(f"Wrote {outputs[side].name}  "
                         f"({x2-x1}x{y2-y1}px  from ({x1},{y1}))")

            bad = Path(s["path"])
            if bad.exists() and bad not in (out_L, out_R):
                trash_file(bad, s["vol"])
            self._resolve("split_spread")

        BoxCropDialog(
            self, sp, on_confirm,
            title="Define page crops from spread",
        )

    def _action_split_page(self):
        """
        Show the page image; user drags a split line to produce
        {stem}_L.png and {stem}_R.png in columns/.
        """
        s         = self.items[self.idx]
        page_path = Path(s["path"])
        if not page_path.exists():
            messagebox.showerror("No page", "Page image not found.")
            return

        vol_dir     = page_path.parent.parent
        columns_dir = vol_dir / "columns"
        columns_dir.mkdir(parents=True, exist_ok=True)

        stem  = page_path.stem
        out_L = columns_dir / f"{stem}_L.png"
        out_R = columns_dir / f"{stem}_R.png"
        existing_cols = [Path(p) for p in s.get("columns_found", [])]

        def on_confirm(x_orig: int, img_path: Path):
            img = cv2.imread(str(img_path))
            if img is None:
                messagebox.showerror("Read error", f"Cannot read {img_path.name}")
                return
            h, w = img.shape[:2]
            x = max(1, min(w - 1, x_orig))
            cv2.imwrite(str(out_L), img[:, :x])
            cv2.imwrite(str(out_R), img[:, x:])
            log.info(f"Wrote column {out_L.name} ({x}px wide)")
            log.info(f"Wrote column {out_R.name} ({w - x}px wide)")
            for col_path in existing_cols:
                if col_path.exists() and col_path not in (out_L, out_R):
                    trash_file(col_path, s["vol"])
            self._resolve("split_columns")

        SplitDialog(
            self, page_path, on_confirm,
            title="Split Page -> Columns",
            instruction="Drag the red line to the column boundary  (Left col | Right col)",
        )


# ── Direct fix (bypass suspects list) ────────────────────────────────────────

def _run_fix(vol: int, spread_arg: str, config_path: Path):
    """
    Open the box-crop dialog directly for a single spread and write the
    resulting L/R page crops.  Existing L/R files are overwritten.

    Intended for use when a bad segmentation is spotted during annotation
    without having to run validate_pages.py first.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    spread_num  = spread_arg.lstrip("Ss").zfill(3)
    output_base = ROOT / cfg["output_base_dir"]
    spread_path = output_base / str(vol) / "spreads" / f"S{spread_num}.png"
    pages_dir   = output_base / str(vol) / "pages"

    if not spread_path.exists():
        log.error(f"Spread not found: {spread_path}")
        sys.exit(1)

    out_L = pages_dir / f"V_P{spread_num}_L.png"
    out_R = pages_dir / f"V_P{spread_num}_R.png"
    for p in (out_L, out_R):
        if p.exists():
            log.warning(f"Will overwrite existing file: {p.name}")

    log.info(f"Opening spread S{spread_num} (vol {vol}) for manual crop ...")

    root = tk.Tk()
    root.withdraw()   # no main window — just the dialog

    confirmed = []

    def on_confirm(boxes, img_path):
        confirmed.append(boxes)
        root.quit()

    dialog = BoxCropDialog(
        root, spread_path, on_confirm,
        title=f"Manual fix — Vol {vol} / S{spread_num}",
    )
    # Treat window-close (X button) the same as Cancel
    dialog.protocol("WM_DELETE_WINDOW",
                    lambda: (dialog.destroy(), root.quit()))
    root.mainloop()

    if not confirmed:
        log.info("Cancelled — no changes made.")
        return 0

    img = cv2.imread(str(spread_path))
    if img is None:
        log.error(f"Cannot read spread image: {spread_path}")
        return 1
    h_img, w_img = img.shape[:2]
    pages_dir.mkdir(parents=True, exist_ok=True)

    outputs = {"L": out_L, "R": out_R}
    for side, box in confirmed[0].items():
        x1, y1, x2, y2 = box
        x1, x2 = sorted([max(0, min(w_img, x1)), max(0, min(w_img, x2))])
        y1, y2 = sorted([max(0, min(h_img, y1)), max(0, min(h_img, y2))])
        crop = img[y1:y2, x1:x2]
        cv2.imwrite(str(outputs[side]), crop)
        log.info(f"Wrote {outputs[side].name}  "
                 f"({x2 - x1}x{y2 - y1}px  from ({x1},{y1}))")

    log.info("Done.")
    return 0


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Review flagged page images, or manually fix a single spread."
    )
    parser.add_argument("--report", default=str(REPORT_PATH),
                        help="Path to suspects.json "
                             "(default: data/page_review/suspects.json)")

    # Direct fix mode — bypasses suspects.json
    parser.add_argument("--fix", action="store_true",
                        help="Directly re-crop a specific spread without going "
                             "through the suspects report")
    parser.add_argument("--vol", type=int,
                        help="Volume number (required with --fix)")
    parser.add_argument("--spread",
                        help="Spread identifier, e.g. 42 or S042 (required with --fix)")
    parser.add_argument("--config", default=str(ROOT / "config/pipeline_config.yaml"),
                        help="Pipeline config (used by --fix to locate spread images)")

    args = parser.parse_args()

    if args.fix:
        if not args.vol or not args.spread:
            parser.error("--fix requires both --vol and --spread")
        return _run_fix(args.vol, args.spread, Path(args.config))

    app = ReviewApp(Path(args.report))
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
