#!/usr/bin/env python3
"""
Interactive column re-crop tool.

Reads the worklist produced by check_column_clips.py (one col_stem per line),
shows each flagged column alongside its source page, and lets you fix the crop.

Two fix modes
─────────────
Column issue   The column was cropped from the page with wrong boundaries.
               Draw a new box on the source page → saves replacement column PNG.

Page issue     The page itself was cropped poorly from the spread, making both
               columns on that page wrong.  Two-step fix:
                 Step 1 — Draw a box on the spread to produce a new page PNG.
                 Step 2 — Drag a vertical split line on the new page to produce
                          replacement L and R column PNGs.
               All sibling columns of the affected page are auto-marked fixed.

Controls (all panels)
─────────────────────
  Scroll wheel      — zoom in / out centred on cursor
  Right-click drag  — pan
  Double-click      — reset zoom to fit

  Left-click drag   — draw crop box  (column and page-step-1 panels)
  Left-click drag   — move split line (page-step-2 panel)

Progress is saved after every action so the session can be resumed.

Usage:
    python 02_ocr/recrop_columns.py
    python 02_ocr/recrop_columns.py --worklist data/clip_worklist.txt
    python 02_ocr/recrop_columns.py --vol 2
"""

import argparse
import json
import logging
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2
import yaml
from PIL import Image, ImageTk

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT     = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

MIN_ZOOM   = 0.05
MAX_ZOOM   = 20.0
MIN_BOX_PX = 20
COL_COLOUR = "#4a9eff"
PAGE_COLOUR = "#ff9f43"
SPLIT_COLOUR = "#ff6b6b"

_COL_RE = re.compile(r'^V_P(\d{3})_([LR])_([LR])$')


# ── Shared canvas base (zoom + right-drag pan) ────────────────────────────────

class _BaseCanvas(tk.Canvas):
    """Canvas with scroll-wheel zoom and right-click-drag pan."""
    DEBOUNCE_MS = 40

    def __init__(self, parent, cursor="arrow", **kwargs):
        super().__init__(parent, bg="#1e1e1e", highlightthickness=0,
                         cursor=cursor, **kwargs)
        self._pil    = None
        self._photo  = None
        self._zoom   = 1.0
        self._pan    = [0, 0]
        self._after  = None
        self._pdrag  = None   # pan drag state

        self.bind("<Configure>",       self._on_resize)
        self.bind("<MouseWheel>",      lambda e: self._zoom_by(
                                           1.15 if e.delta > 0 else 1/1.15, e.x, e.y))
        self.bind("<Button-4>",        lambda e: self._zoom_by(1.15,   e.x, e.y))
        self.bind("<Button-5>",        lambda e: self._zoom_by(1/1.15, e.x, e.y))
        self.bind("<Double-Button-1>", lambda e: self._reset_zoom())
        self.bind("<ButtonPress-3>",   self._pan_start)
        self.bind("<B3-Motion>",       self._pan_move)

    # ── Public API ────────────────────────────────────────────────────────

    def load(self, path: Path):
        if path and path.exists():
            try:
                self._pil = Image.open(str(path))
            except Exception as exc:
                self._pil = None
                self._show_text(f"Error loading:\n{exc}", "#cc4444")
                return
        else:
            self._pil = None
        self._zoom = 1.0
        self._pan  = [0, 0]
        self._on_load()
        self._redraw()

    def load_pil(self, img: Image.Image):
        self._pil  = img
        self._zoom = 1.0
        self._pan  = [0, 0]
        self._on_load()
        self._redraw()

    def clear(self, msg=""):
        self._pil = None
        self.delete("all")
        if msg:
            cw = self.winfo_width()  or int(self.cget("width"))
            ch = self.winfo_height() or int(self.cget("height"))
            self.create_text(cw//2, ch//2, text=msg,
                             fill="#555555", font=("Helvetica", 12),
                             justify="center")

    # ── Coordinate helpers ────────────────────────────────────────────────

    def _fit_scale(self):
        if self._pil is None:
            return 1.0
        cw = max(self.winfo_width(),  1)
        ch = max(self.winfo_height(), 1)
        iw, ih = self._pil.size
        return min(cw / iw, ch / ih)

    def _ts(self):
        return self._fit_scale() * self._zoom

    def _c2o(self, cx, cy):
        """Canvas → original image coordinates."""
        ts = self._ts()
        iw, ih = self._pil.size if self._pil else (1, 1)
        return (int(max(0, min(iw, (cx - self._pan[0]) / ts))),
                int(max(0, min(ih, (cy - self._pan[1]) / ts))))

    def _o2c(self, ox, oy):
        """Original image → canvas coordinates."""
        ts = self._ts()
        return int(ox * ts + self._pan[0]), int(oy * ts + self._pan[1])

    # ── Draw helpers ──────────────────────────────────────────────────────

    def _render_base(self):
        self.delete("all")
        if self._pil is None:
            return
        ts = self._ts()
        iw, ih = self._pil.size
        dw = max(1, int(iw * ts))
        dh = max(1, int(ih * ts))
        if abs(self._zoom - 1.0) < 1e-6:
            cw = max(self.winfo_width(),  1)
            ch = max(self.winfo_height(), 1)
            self._pan = [(cw - dw) // 2, (ch - dh) // 2]
        resized     = self._pil.resize((dw, dh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self.create_image(self._pan[0], self._pan[1],
                          anchor="nw", image=self._photo)

    def _draw_rect(self, box, colour, dashed=False, label=None):
        x1, y1, x2, y2 = box
        cx1, cy1 = self._o2c(x1, y1)
        cx2, cy2 = self._o2c(x2, y2)
        dash = (6, 3) if dashed else ()
        self.create_rectangle(cx1, cy1, cx2, cy2,
                              outline=colour, width=2, dash=dash)
        txt = label or f"{x2-x1}×{y2-y1}"
        self.create_text(cx1+4, cy1+4, anchor="nw",
                         text=txt, fill=colour,
                         font=("Helvetica", 10, "bold"))

    # ── Zoom / pan ────────────────────────────────────────────────────────

    def _zoom_by(self, factor, cx, cy):
        old = self._zoom
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, old * factor))
        actual = self._zoom / old
        self._pan[0] = int(cx - actual * (cx - self._pan[0]))
        self._pan[1] = int(cy - actual * (cy - self._pan[1]))
        self._redraw()

    def _reset_zoom(self):
        self._zoom = 1.0
        self._redraw()

    def _pan_start(self, e):
        self._pdrag = (e.x, e.y, self._pan[0], self._pan[1])

    def _pan_move(self, e):
        if self._pdrag is None:
            return
        sx, sy, spx, spy = self._pdrag
        self._pan[0] = spx + (e.x - sx)
        self._pan[1] = spy + (e.y - sy)
        self._redraw()

    def _on_resize(self, _):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(self.DEBOUNCE_MS, self._redraw)

    # ── Overridable hooks ─────────────────────────────────────────────────

    def _on_load(self):
        """Called after load() sets self._pil, before first redraw."""

    def _redraw(self):
        self._render_base()

    def _show_text(self, msg, colour="#555555"):
        self.delete("all")
        cw = self.winfo_width()  or int(self.cget("width"))
        ch = self.winfo_height() or int(self.cget("height"))
        self.create_text(cw//2, ch//2, text=msg, fill=colour,
                         font=("Helvetica", 12), justify="center")


# ── Box-draw canvas ───────────────────────────────────────────────────────────

class BoxCanvas(_BaseCanvas):
    """_BaseCanvas + left-click-drag to draw a single crop box."""

    def __init__(self, parent, colour=COL_COLOUR, on_change=None, **kwargs):
        super().__init__(parent, cursor="crosshair", **kwargs)
        self.colour    = colour
        self.on_change = on_change or (lambda b: None)
        self.box       = None
        self._drawing  = False
        self._anchor   = None
        self._cur      = None

        self.bind("<ButtonPress-1>",   self._draw_start)
        self.bind("<B1-Motion>",       self._draw_drag)
        self.bind("<ButtonRelease-1>", self._draw_end)

    def _on_load(self):
        self.box = None

    def _redraw(self):
        self._render_base()
        if self.box:
            self._draw_rect(self.box, self.colour)
        if self._drawing and self._anchor and self._cur:
            x1, y1 = self._anchor
            x2, y2 = self._cur
            live = (min(x1,x2), min(y1,y2), max(x1,x2), max(y1,y2))
            self._draw_rect(live, self.colour, dashed=True)

    def _draw_start(self, e):
        if self._pil is None:
            return
        self._drawing = True
        self._anchor  = self._c2o(e.x, e.y)
        self._cur     = self._anchor

    def _draw_drag(self, e):
        if self._drawing:
            self._cur = self._c2o(e.x, e.y)
            self._redraw()

    def _draw_end(self, e):
        if not self._drawing:
            return
        self._drawing = False
        x1, y1 = self._anchor
        x2, y2 = self._c2o(e.x, e.y)
        bx1, bx2 = sorted((x1, x2))
        by1, by2 = sorted((y1, y2))
        if (bx2 - bx1) >= MIN_BOX_PX and (by2 - by1) >= MIN_BOX_PX:
            self.box = (bx1, by1, bx2, by2)
            self.on_change(self.box)
        self._anchor = self._cur = None
        self._redraw()


# ── Split-line canvas ─────────────────────────────────────────────────────────

class SplitCanvas(_BaseCanvas):
    """_BaseCanvas + draggable vertical split line."""

    def __init__(self, parent, on_change=None, **kwargs):
        super().__init__(parent, cursor="sb_h_double_arrow", **kwargs)
        self.on_change = on_change or (lambda x: None)
        self.split_x   = None   # original image x-coord

        self.bind("<ButtonPress-1>",  self._move)
        self.bind("<B1-Motion>",      self._move)

    def _on_load(self):
        if self._pil is not None:
            self.split_x = self._pil.size[0] // 2

    def _redraw(self):
        self._render_base()
        if self._pil is None or self.split_x is None:
            return
        lx, _ = self._o2c(self.split_x, 0)
        ch = max(self.winfo_height(), 1)
        self.create_line(lx, 0, lx, ch,
                         fill=SPLIT_COLOUR, width=2, dash=(8, 4))
        iw = self._pil.size[0]
        self.create_text(lx - 4, 14, anchor="e",
                         text=f"L: {self.split_x}px",
                         fill=SPLIT_COLOUR, font=("Helvetica", 10, "bold"))
        self.create_text(lx + 4, 14, anchor="w",
                         text=f"R: {iw - self.split_x}px",
                         fill=SPLIT_COLOUR, font=("Helvetica", 10, "bold"))

    def _move(self, e):
        if self._pil is None:
            return
        ox, _ = self._c2o(e.x, e.y)
        self.split_x = max(1, min(self._pil.size[0] - 1, ox))
        self.on_change(self.split_x)
        self._redraw()


# ── Two-step page-fix dialog ──────────────────────────────────────────────────

class PageFixDialog(tk.Toplevel):
    """
    Step 1 — Draw a box on the spread to re-crop the page.
    Step 2 — Drag a split line on the new page to re-crop L + R columns.

    on_confirm(page_png, col_L_png, col_R_png) called with output Paths on success.
    """

    def __init__(self, parent, spread_path: Path,
                 page_path: Path, col_L_path: Path, col_R_path: Path,
                 page_side: str,          # "L" or "R"
                 on_confirm):
        super().__init__(parent)
        self.title(f"Fix page from spread — {page_path.stem}")
        self.grab_set()
        self.resizable(True, True)
        self.minsize(900, 600)
        self.configure(bg="#2b2b2b")

        self.spread_path = spread_path
        self.page_path   = page_path
        self.col_L_path  = col_L_path
        self.col_R_path  = col_R_path
        self.page_side   = page_side
        self.on_confirm  = on_confirm

        self._page_img_pil = None   # PIL image after step-1 crop
        self._step = 1

        self._build_ui()
        self.after(50, self._enter_step1)

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Step label
        self.step_var = tk.StringVar()
        tk.Label(self, textvariable=self.step_var,
                 fg="white", bg="#2b2b2b",
                 font=("Helvetica", 11, "bold")
                 ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 0))

        # Instruction
        self.instr_var = tk.StringVar()
        tk.Label(self, textvariable=self.instr_var,
                 fg="#aaaaaa", bg="#2b2b2b",
                 font=("Helvetica", 9), anchor="w"
                 ).grid(row=0, column=0, sticky="w", padx=12, pady=(28, 0))

        # Canvas area
        canvas_frame = tk.Frame(self, bg="#1e1e1e")
        canvas_frame.grid(row=1, column=0, sticky="nsew", padx=12, pady=6)
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)

        self.box_canvas   = BoxCanvas(canvas_frame,  colour=PAGE_COLOUR,
                                      on_change=self._on_box_change)
        self.split_canvas = SplitCanvas(canvas_frame, on_change=self._on_split_change)
        self.box_canvas.grid(row=0, column=0, sticky="nsew")
        self.split_canvas.grid(row=0, column=0, sticky="nsew")

        # Buttons
        btn_frame = tk.Frame(self, bg="#2b2b2b")
        btn_frame.grid(row=2, column=0, pady=(2, 10))
        kw = dict(font=("Helvetica", 11), width=18, pady=4)

        self.btn_next = tk.Button(
            btn_frame, text="Next: split columns →",
            command=self._step1_confirm,
            bg="#2980b9", fg="white", state="disabled", **kw)
        self.btn_next.grid(row=0, column=0, padx=5)

        self.btn_confirm = tk.Button(
            btn_frame, text="Confirm columns",
            command=self._step2_confirm,
            bg="#27ae60", fg="white", state="disabled", **kw)
        self.btn_confirm.grid(row=0, column=1, padx=5)

        tk.Button(btn_frame, text="Cancel",
                  command=self.destroy,
                  bg="#c0392b", fg="white", **kw
                  ).grid(row=0, column=2, padx=5)

    # ── Step 1: draw page box on spread ───────────────────────────────────

    def _enter_step1(self):
        self._step = 1
        side_desc  = "right" if self.page_side == "R" else "left"
        self.step_var.set(
            f"Step 1 of 2 — Draw a box around the {side_desc} page"
        )
        self.instr_var.set(
            "Left-drag: draw box   Right-drag: pan   Scroll: zoom   "
            "Double-click: reset zoom"
        )
        self.split_canvas.grid_remove()
        self.box_canvas.grid()
        self.btn_next.config(state="disabled")
        self.btn_confirm.config(state="disabled")
        self.box_canvas.load(self.spread_path)

    def _on_box_change(self, box):
        self.btn_next.config(state="normal" if box else "disabled")

    def _step1_confirm(self):
        box = self.box_canvas.box
        if box is None:
            return

        # Crop page from spread
        spread_img = cv2.imread(str(self.spread_path))
        if spread_img is None:
            messagebox.showerror("Error", f"Cannot read spread:\n{self.spread_path}")
            return
        h, w = spread_img.shape[:2]
        x1, y1, x2, y2 = box
        x1, x2 = sorted([max(0,min(w,x1)), max(0,min(w,x2))])
        y1, y2 = sorted([max(0,min(h,y1)), max(0,min(h,y2))])
        page_crop = spread_img[y1:y2, x1:x2]

        # Keep in memory as PIL for step 2; save to disk
        self.page_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.page_path), page_crop)
        log.info(f"Step 1: saved {self.page_path.name}  ({x2-x1}×{y2-y1}px)")

        self._page_img_pil = Image.fromarray(
            cv2.cvtColor(page_crop, cv2.COLOR_BGR2RGB)
        )
        self._enter_step2()

    # ── Step 2: drag split line on page ───────────────────────────────────

    def _enter_step2(self):
        self._step = 2
        self.step_var.set("Step 2 of 2 — Drag the red line to the column boundary")
        self.instr_var.set(
            "Left-drag: move split line   Right-drag: pan   "
            "Scroll: zoom   Double-click: reset zoom"
        )
        self.box_canvas.grid_remove()
        self.split_canvas.grid()
        self.btn_next.config(state="disabled")
        self.btn_confirm.config(state="normal")
        self.split_canvas.load_pil(self._page_img_pil)

    def _on_split_change(self, x):
        pass   # always valid once image is loaded

    def _step2_confirm(self):
        sx = self.split_canvas.split_x
        if sx is None or self._page_img_pil is None:
            return

        page_img = cv2.imread(str(self.page_path))
        if page_img is None:
            messagebox.showerror("Error", f"Cannot read page:\n{self.page_path}")
            return
        ph, pw = page_img.shape[:2]
        sx = max(1, min(pw - 1, sx))

        self.col_L_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.col_L_path), page_img[:, :sx])
        cv2.imwrite(str(self.col_R_path), page_img[:, sx:])
        log.info(f"Step 2: saved {self.col_L_path.name}  ({sx}px wide)")
        log.info(f"Step 2: saved {self.col_R_path.name}  ({pw-sx}px wide)")

        self.destroy()
        self.on_confirm(self.page_path, self.col_L_path, self.col_R_path)


# ── Session helpers ───────────────────────────────────────────────────────────

def load_session(session_path: Path, worklist: list[dict]) -> list[dict]:
    """
    worklist is a list of {"stem": str, "vol": int|None} dicts.
    Merges with an existing session file, back-filling "vol" where absent.
    """
    if session_path.exists():
        try:
            saved    = json.loads(session_path.read_text(encoding="utf-8"))
            existing = {s["stem"]: s for s in saved}
            for item in worklist:
                stem = item["stem"]
                if stem not in existing:
                    saved.append({"stem": stem, "vol": item.get("vol"),
                                  "status": "pending"})
                elif item.get("vol") and "vol" not in existing[stem]:
                    existing[stem]["vol"] = item["vol"]
            return saved
        except Exception:
            pass
    return [{"stem": i["stem"], "vol": i.get("vol"), "status": "pending"}
            for i in worklist]


def save_session(session_path: Path, items: list[dict]):
    session_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ── Path helpers ──────────────────────────────────────────────────────────────

_COL_RE = re.compile(r'^V_P(\d{3})_([LR])_([LR])$')


def find_column_path(stem: str, output_base: Path,
                     volumes: list[int],
                     vol_lookup: dict | None = None,
                     item_vol: int | None = None) -> tuple[Path | None, int | None]:
    """
    Locate a column PNG.

    Priority:
      1. item_vol  — volume baked into the worklist entry (vol:stem format); most reliable
      2. vol_lookup — stem→vol dict built from flagged rows in clip_report.csv
      3. Fallback scan — last resort, scans volumes in order (unreliable when
                         the same spread number exists across volumes)
    """
    for vol in ([item_vol] if item_vol else []):
        p = output_base / str(vol) / "columns" / f"{stem}.png"
        if p.exists():
            return p, vol
    if vol_lookup and stem in vol_lookup:
        vol = vol_lookup[stem]
        p   = output_base / str(vol) / "columns" / f"{stem}.png"
        if p.exists():
            return p, vol
    # Fallback scan (unreliable — only used when vol info is missing)
    for vol in volumes:
        p = output_base / str(vol) / "columns" / f"{stem}.png"
        if p.exists():
            return p, vol
    return None, None


def page_stem_for_col(col_stem: str) -> str | None:
    m = _COL_RE.match(col_stem)
    if not m:
        return None
    spread, side, _col = m.groups()
    return f"V_P{spread}_{side}"


def spread_path_for_col(col_stem: str, output_base: Path,
                        vol: int) -> Path | None:
    m = _COL_RE.match(col_stem)
    if not m:
        return None
    spread_num = m.group(1)   # e.g. "068"
    p = output_base / str(vol) / "spreads" / f"S{spread_num}.png"
    return p if p.exists() else None


def sibling_col_stems(col_stem: str) -> list[str]:
    """Return both L and R column stems for the same page."""
    m = _COL_RE.match(col_stem)
    if not m:
        return [col_stem]
    spread, side, _col = m.groups()
    return [f"V_P{spread}_{side}_L", f"V_P{spread}_{side}_R"]


# ── Main app ──────────────────────────────────────────────────────────────────

class RecropApp(tk.Tk):

    C = {
        "bg":      "#2b2b2b",
        "info_bg": "#333333",
        "fg":      "#dddddd",
        "white":   "#ffffff",
    }

    def __init__(self, items: list[dict], session_path: Path,
                 output_base: Path, volumes: list[int],
                 vol_lookup: dict | None = None):
        super().__init__()
        self.items        = items
        self.session_path = session_path
        self.output_base  = output_base
        self.volumes      = volumes
        self.vol_lookup   = vol_lookup or {}
        self.idx          = self._first_pending()

        self.title("Column Re-crop — Ottoman Bibliography Pipeline v2")
        self.resizable(True, True)
        self.minsize(1150, 680)
        self.configure(bg=self.C["bg"])

        self._build_ui()
        self._show_current()

    # ── Session ───────────────────────────────────────────────────────────

    def _first_pending(self):
        for i, s in enumerate(self.items):
            if s["status"] == "pending":
                return i
        return len(self.items)

    def _save(self):
        save_session(self.session_path, self.items)

    def _resolve(self, status: str, extra_stems: list[str] | None = None):
        self.items[self.idx]["status"] = status
        if extra_stems:
            for item in self.items:
                if item["stem"] in extra_stems and item["status"] == "pending":
                    item["status"] = status
        self._save()
        self.idx += 1
        self._show_current()

    # ── UI construction ───────────────────────────────────────────────────

    def _build_ui(self):
        C = self.C
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Header
        top = tk.Frame(self, bg=C["bg"])
        top.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 0))
        self.progress_var = tk.StringVar()
        tk.Label(top, textvariable=self.progress_var,
                 fg=C["white"], bg=C["bg"],
                 font=("Helvetica", 12, "bold")).pack(side="left")
        tk.Label(top,
                 text="  Scroll: zoom   Right-drag: pan   Dbl-click: reset   "
                      "Left-drag on right panel: draw box",
                 fg="#666666", bg=C["bg"],
                 font=("Helvetica", 9)).pack(side="left")

        # Image panels
        mid = tk.Frame(self, bg=C["bg"])
        mid.grid(row=1, column=0, sticky="nsew", padx=12, pady=8)
        mid.columnconfigure(0, weight=1)
        mid.columnconfigure(1, weight=2)
        mid.rowconfigure(0, weight=1)

        lf = tk.LabelFrame(mid, text="Flagged column crop",
                           fg=C["fg"], bg=C["bg"], font=("Helvetica", 10))
        lf.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        lf.columnconfigure(0, weight=1); lf.rowconfigure(0, weight=1)
        self.col_canvas = _BaseCanvas(lf)
        self.col_canvas.grid(row=0, column=0, sticky="nsew")

        self._page_frame = tk.LabelFrame(
            mid, text="Source page — draw new column crop",
            fg=C["fg"], bg=C["bg"], font=("Helvetica", 10))
        self._page_frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self._page_frame.columnconfigure(0, weight=1)
        self._page_frame.rowconfigure(0, weight=1)
        self.page_canvas = BoxCanvas(self._page_frame,
                                     colour=COL_COLOUR,
                                     on_change=self._on_col_box_change)
        self.page_canvas.grid(row=0, column=0, sticky="nsew")

        # Info bar
        info_frame = tk.Frame(self, bg=C["info_bg"])
        info_frame.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 4))
        self.info_var = tk.StringVar()
        tk.Label(info_frame, textvariable=self.info_var,
                 fg=C["fg"], bg=C["info_bg"],
                 font=("Courier", 9), justify="left", anchor="w"
                 ).pack(fill="x", padx=10, pady=4)

        # Buttons
        btn_frame = tk.Frame(self, bg=C["bg"])
        btn_frame.grid(row=3, column=0, pady=(2, 10))
        kw = dict(font=("Helvetica", 11), pady=4)

        self.btn_col = tk.Button(
            btn_frame, text="Confirm column crop",
            command=self._action_confirm_col,
            bg="#27ae60", fg="white", width=20, state="disabled", **kw)
        self.btn_col.grid(row=0, column=0, padx=5)

        tk.Button(btn_frame, text="Fix page from spread",
                  command=self._action_fix_page,
                  bg="#2980b9", fg="white", width=20, **kw
                  ).grid(row=0, column=1, padx=5)

        tk.Button(btn_frame, text="Skip (keep original)",
                  command=self._action_skip,
                  bg="#e67e22", fg="white", width=18, **kw
                  ).grid(row=0, column=2, padx=5)

        tk.Button(btn_frame, text="← Back",
                  command=self._go_back,
                  bg="#555555", fg="white", width=8, **kw
                  ).grid(row=0, column=3, padx=5)

    # ── Display ───────────────────────────────────────────────────────────

    def _show_current(self):
        while (self.idx < len(self.items) and
               self.items[self.idx]["status"] != "pending"):
            self.idx += 1

        if self.idx >= len(self.items):
            self._show_done()
            return

        item  = self.items[self.idx]
        stem  = item["stem"]
        total = len(self.items)
        pend  = sum(1 for x in self.items if x["status"] == "pending")
        self.progress_var.set(
            f"Item {self.idx + 1} of {total}   ({pend} remaining)"
        )

        col_path, vol = find_column_path(stem, self.output_base, self.volumes,
                                          self.vol_lookup,
                                          item_vol=item.get("vol"))
        pg_stem = page_stem_for_col(stem)
        page_path = (self.output_base / str(vol) / "pages" / f"{pg_stem}.png"
                     if vol and pg_stem else None)
        if page_path and not page_path.exists():
            page_path = None

        self._cur_col_path  = col_path
        self._cur_page_path = page_path
        self._cur_vol       = vol
        self._cur_stem      = stem

        self.col_canvas.load(col_path) if col_path else \
            self.col_canvas.clear("Column image not found")
        self.page_canvas.load(page_path) if page_path else \
            self.page_canvas.clear("Source page not found")

        self._page_frame.config(text="Source page — draw new column crop")
        self.btn_col.config(state="disabled")

        col_rel  = col_path.relative_to(self.output_base) if col_path else "not found"
        page_rel = page_path.relative_to(self.output_base) if page_path else "not found"
        self.info_var.set(
            f"Stem:   {stem}\n"
            f"Column: {col_rel}\n"
            f"Page:   {page_rel}"
        )

    def _on_col_box_change(self, box):
        self.btn_col.config(state="normal" if box else "disabled")

    def _show_done(self):
        self.col_canvas.clear("All done!")
        self.page_canvas.clear("")
        self.progress_var.set("Re-crop complete")
        self.info_var.set("All pending items have been processed.")
        self.btn_col.config(state="disabled")

    # ── Actions ───────────────────────────────────────────────────────────

    def _action_confirm_col(self):
        """Save a new column crop drawn on the source page."""
        box = self.page_canvas.box
        if box is None:
            messagebox.showwarning("No box", "Draw a crop box on the source page first.")
            return
        page_path = self._cur_page_path
        col_path  = self._cur_col_path
        if not page_path or not col_path:
            messagebox.showerror("Missing", "Source page or column path not found.")
            return

        img = cv2.imread(str(page_path))
        if img is None:
            messagebox.showerror("Read error", f"Cannot read:\n{page_path}")
            return
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        x1,x2 = sorted([max(0,min(w,x1)), max(0,min(w,x2))])
        y1,y2 = sorted([max(0,min(h,y1)), max(0,min(h,y2))])
        cv2.imwrite(str(col_path), img[y1:y2, x1:x2])
        log.info(f"Saved {col_path.name}  ({x2-x1}×{y2-y1}px)")
        self._resolve("recroped")

    def _action_fix_page(self):
        """Open two-step dialog to re-crop the page from the spread."""
        stem  = self._cur_stem
        vol   = self._cur_vol
        if vol is None:
            messagebox.showerror("Not found", "Cannot determine volume for this column.")
            return

        m = _COL_RE.match(stem)
        if not m:
            messagebox.showerror("Bad stem", f"Cannot parse stem: {stem}")
            return
        spread_num, page_side, _col = m.groups()
        page_stem = f"V_P{spread_num}_{page_side}"

        spread_path = spread_path_for_col(stem, self.output_base, vol)
        if spread_path is None:
            messagebox.showerror(
                "Spread not found",
                f"Could not find spread image for {stem}.\n"
                f"Expected: output/{vol}/spreads/S{spread_num}.png"
            )
            return

        page_path = self.output_base / str(vol) / "pages" / f"{page_stem}.png"
        col_L     = self.output_base / str(vol) / "columns" / f"{page_stem}_L.png"
        col_R     = self.output_base / str(vol) / "columns" / f"{page_stem}_R.png"

        siblings = sibling_col_stems(stem)

        def on_confirm(pp, cl, cr):
            log.info(f"Page fix complete: {pp.name}, {cl.name}, {cr.name}")
            # Mark all siblings (both _L and _R) as fixed in one go
            self._resolve("recroped_via_page", extra_stems=siblings)

        PageFixDialog(self, spread_path, page_path, col_L, col_R,
                      page_side, on_confirm)

    def _action_skip(self):
        log.info(f"Skipped: {self.items[self.idx]['stem']}")
        self._resolve("skipped")

    def _go_back(self):
        if self.idx > 0:
            self.idx -= 1
            self._show_current()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Interactive column re-crop tool"
    )
    parser.add_argument(
        "--worklist",
        default=str(ROOT / "data" / "clip_worklist.txt"),
        help="Worklist from check_column_clips.py (default: data/clip_worklist.txt)"
    )
    parser.add_argument("--vol", type=int, nargs="+", default=None,
                        help="Limit to specific volume(s)")
    parser.add_argument("--config",
                        default=str(ROOT / "config" / "pipeline_config.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    output_base  = ROOT / cfg["output_base_dir"]
    volumes      = args.vol or cfg.get("volumes", [1, 2, 3, 4, 5])
    worklist_p   = Path(args.worklist)
    session_path = worklist_p.with_suffix(".session.json")

    if not worklist_p.exists():
        log.error(f"Worklist not found: {worklist_p}")
        log.error("Run check_column_clips.py first.")
        return 1

    # Parse "vol:stem" or plain "stem" lines
    worklist: list[dict] = []
    for line in worklist_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            vol_str, stem = line.split(":", 1)
            try:
                worklist.append({"stem": stem, "vol": int(vol_str)})
            except ValueError:
                worklist.append({"stem": stem, "vol": None})
        else:
            worklist.append({"stem": line, "vol": None})

    if args.vol:
        vol_set = set(args.vol)
        worklist = [w for w in worklist
                    if (w["vol"] in vol_set if w["vol"]
                        else any((output_base / str(v) / "columns" / f"{w['stem']}.png").exists()
                                 for v in vol_set))]

    if not worklist:
        log.info("No stems to process.")
        return 0

    # vol_lookup is a fallback for old-format worklists that lack vol: prefix
    import csv as _csv
    vol_lookup: dict[str, int] = {}
    report_path = ROOT / "data" / "clip_report.csv"
    if report_path.exists():
        with open(report_path, encoding="utf-8", newline="") as f:
            for row in _csv.DictReader(f):
                try:
                    if row.get("flagged", "").strip().lower() == "true":
                        vol_lookup[row["col_stem"]] = int(row["volume"])
                except (KeyError, ValueError):
                    pass
        log.info(f"Loaded volume lookup: {len(vol_lookup)} flagged stems from {report_path.name}")

    items   = load_session(session_path, worklist)
    pending = sum(1 for x in items if x["status"] == "pending")
    log.info(f"Session: {len(items)} items, {pending} pending")

    if pending == 0:
        log.info("All items already processed.")
        log.info(f"Delete {session_path} to restart.")
        return 0

    app = RecropApp(items, session_path, output_base, volumes, vol_lookup)
    app.mainloop()

    # Write a worklist of only actually-changed stems (vol:stem format)
    changed = [
        f"{x['vol']}:{x['stem']}" if x.get("vol") else x["stem"]
        for x in items
        if x["status"] in ("recroped", "recroped_via_page")
    ]
    if changed:
        out_wl = worklist_p.with_stem(worklist_p.stem + "_recroped")
        out_wl.write_text("\n".join(changed) + "\n", encoding="utf-8")
        print(f"\n{len(changed)} column(s) changed.")
        print("Re-OCR and re-segment the affected volumes:")
        print(f"  python 02_ocr/recrop_flagged.py --worklist {out_wl}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
