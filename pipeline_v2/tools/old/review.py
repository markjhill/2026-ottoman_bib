#!/usr/bin/env python3
"""
Pipeline correction GUI — tkinter prototype.

Displays a two-page spread with overlaid bounding boxes for pages, columns,
and entries.  Allows the user to:
  - Adjust column boundaries (drag edges, set rotation angle)
  - Merge two or more entries (Ctrl+click to multi-select, then Merge)
  - Split an entry in two (select, then Split; drag the split line)
  - Add a new entry (Add Entry button, then drag a rectangle on the canvas)
  - Adjust individual entry boundaries (select, drag edge handles)

All entry operations on a column accumulate into a single `entry_segmentation`
correction that replaces the entire entry list for that column atomically.
Column boundary edits use `column_boundary` corrections as before.

Corrections are saved to data/corrections.db (pending).  No pop-up per save.
A summary is shown on exit if there are unsaved (pending-only) corrections.

Controls
--------
  Scroll wheel               — zoom (centred on cursor)
  Right-click drag           — pan image
  Middle-click drag          — pan image (alternative)
  Arrow keys                 — pan image (click canvas first to give it focus)
  Double-click               — reset zoom to fit
  Left-click on box          — select it (clears previous selection)
  Shift/Cmd + left-click     — add/remove from selection (multi-select)
  Drag red edge handle        — move that edge
  [Add Entry mode] drag       — draw a new entry rectangle

Layer radio buttons switch which boxes are visible; default is Entries.

Usage:
    python tools/review.py
    python tools/review.py --vol 1
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
import pandas as pd
import yaml

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from lib.corrections import (
    add_correction, list_corrections, DB_PATH
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk
except ImportError as exc:
    sys.exit(f"tkinter / Pillow not available: {exc}")


# ── Constants ─────────────────────────────────────────────────────────────────

MIN_ZOOM = 0.05
MAX_ZOOM = 20.0

COL_PAGE   = (60,  130, 220, 180)
COL_COL    = (50,  200,  80, 180)
COL_ENTRY  = (240, 160,  30, 140)
COL_SEL    = (255,  60,  60, 220)
COL_SPLIT  = (200,  80, 200, 255)   # purple split-line preview
COL_STITCH = (100, 180, 255, 200)   # blue-cyan stitched entry
HANDLE_R   = 6


# ── Config / cache helpers ────────────────────────────────────────────────────

def _load_config() -> dict:
    with open(ROOT / "config" / "pipeline_config.yaml") as f:
        return yaml.safe_load(f)


def _output_base(cfg: dict) -> Path:
    return ROOT / cfg["output_base_dir"]


def _cache_path(vol: int) -> Path:
    return ROOT / "data" / "bbox_cache" / f"vol_{vol}.json"


def _load_bbox_cache(vol: int) -> dict:
    p = _cache_path(vol)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_bbox_cache(vol: int, cache: dict) -> None:
    p = _cache_path(vol)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


# ── Template matching ─────────────────────────────────────────────────────────

def find_in_parent(child: np.ndarray, parent: np.ndarray) -> Optional[tuple[int,int,int,int]]:
    if child is None or parent is None:
        return None
    if child.shape[0] > parent.shape[0] or child.shape[1] > parent.shape[1]:
        return None
    result = cv2.matchTemplate(parent, child, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    if score < 0.85:
        return None
    x1, y1 = loc
    return x1, y1, x1 + child.shape[1], y1 + child.shape[0]


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class EntryBox:
    col_stem: str
    entry_num: int
    x1: int; y1: int; x2: int; y2: int   # page-pixel space
    catalogue_id: str = ""
    entry_type: str = "normal"
    col_stem_2: str = ""   # non-empty → stitched; names the continuation column
    y1_2: int = 0          # continuation y-bounds in col_stem_2 column-pixel space
    y2_2: int = 0


@dataclass
class ColumnBox:
    col_stem: str
    side: str
    x1: int; y1: int; x2: int; y2: int   # page-pixel space
    rotation_deg: float = 0.0
    entries: list[EntryBox] = field(default_factory=list)


@dataclass
class PageBox:
    page_stem: str
    side: str
    x1: int; y1: int; x2: int; y2: int   # spread-pixel space
    columns: list[ColumnBox] = field(default_factory=list)


@dataclass
class SpreadData:
    spread_stem: str
    vol: int
    spread_img: np.ndarray
    pages: list[PageBox] = field(default_factory=list)


# ── Spread loader ─────────────────────────────────────────────────────────────

def load_spread(vol: int, spread_stem: str, cfg: dict) -> Optional[SpreadData]:
    out  = _output_base(cfg)
    path = out / str(vol) / "spreads" / f"{spread_stem}.png"
    if not path.exists():
        return None
    spread_img = cv2.imread(str(path))
    if spread_img is None:
        return None

    data  = SpreadData(spread_stem=spread_stem, vol=vol, spread_img=spread_img)
    cache = _load_bbox_cache(vol)
    dirty = False

    ocr_csv = out / f"ocr_vol{vol}.csv"
    df_ocr  = pd.read_csv(ocr_csv, encoding="utf-8-sig") if ocr_csv.exists() \
              else pd.DataFrame()
    ocr_by_col = {s: g for s, g in df_ocr.groupby("col_stem")} \
                 if not df_ocr.empty else {}

    spread_num = spread_stem[1:]
    pages_dir  = out / str(vol) / "pages"
    col_dir    = out / str(vol) / "columns"
    skey       = spread_stem

    if skey not in cache:
        cache[skey] = {"pages": {}, "columns": {}}

    for page_path in sorted(pages_dir.glob(f"V_P{spread_num}_*.png")):
        page_stem = page_path.stem
        page_side = page_stem.split("_")[-1]

        if page_stem in cache[skey]["pages"]:
            px1, py1, px2, py2 = cache[skey]["pages"][page_stem]
        else:
            page_img = cv2.imread(str(page_path))
            if page_img is None:
                continue
            bb = find_in_parent(page_img, spread_img)
            if bb is None:
                sh, sw = spread_img.shape[:2]
                half   = sw // 2
                px1, py1 = (0, 0) if page_side == "L" else (half, 0)
                px2, py2 = (half, sh) if page_side == "L" else (sw, sh)
            else:
                px1, py1, px2, py2 = bb
            cache[skey]["pages"][page_stem] = [px1, py1, px2, py2]
            dirty = True

        page_box      = PageBox(page_stem=page_stem, side=page_side,
                                x1=px1, y1=py1, x2=px2, y2=py2)
        page_img_cv   = None   # load lazily

        for col_path in sorted(col_dir.glob(f"{page_stem}_*.png")):
            col_stem = col_path.stem
            col_side = col_stem.split("_")[-1]

            if col_stem in cache[skey]["columns"]:
                cx1, cy1, cx2, cy2 = cache[skey]["columns"][col_stem]
            else:
                if page_img_cv is None:
                    page_img_cv = cv2.imread(str(page_path))
                col_img = cv2.imread(str(col_path))
                cb = find_in_parent(col_img, page_img_cv) \
                     if col_img is not None and page_img_cv is not None else None
                if cb is None:
                    ph = page_img_cv.shape[0] if page_img_cv is not None else (py2 - py1)
                    pw = page_img_cv.shape[1] if page_img_cv is not None else (px2 - px1)
                    half  = pw // 2
                    cx1   = 0 if col_side == "L" else half
                    cx1, cy1, cx2, cy2 = cx1, 0, cx1 + half, ph
                else:
                    cx1, cy1, cx2, cy2 = cb
                cache[skey]["columns"][col_stem] = [cx1, cy1, cx2, cy2]
                dirty = True

            # Applied column correction overrides cached bbox
            corrs    = list_corrections(vol=vol, col_stem=col_stem, status="applied")
            col_corr = next((c for c in corrs
                             if c["correction_type"] == "column_boundary"), None)
            rot = 0.0
            if col_corr:
                pl = json.loads(col_corr["payload"])
                cx1, cy1, cx2, cy2 = pl["x1"], pl["y1"], pl["x2"], pl["y2"]
                rot = pl.get("rotation_deg", 0.0)

            col_box = ColumnBox(col_stem=col_stem, side=col_side,
                                x1=cx1, y1=cy1, x2=cx2, y2=cy2, rotation_deg=rot)

            for _, row in ocr_by_col.get(col_stem, pd.DataFrame()).iterrows():
                ey1 = int(row.get("y1", 0))
                ey2 = int(row.get("y2", 0))
                col_box.entries.append(EntryBox(
                    col_stem=col_stem,
                    entry_num=int(row.get("entry_num", 0)),
                    x1=cx1, y1=cy1 + ey1, x2=cx2, y2=cy1 + ey2,
                    catalogue_id=str(row.get("catalogue_id", "")),
                    entry_type=str(row.get("entry_type", "normal")),
                    col_stem_2=str(row.get("col_stem_2", "") or ""),
                    y1_2=int(row.get("y1_2", 0) or 0),
                    y2_2=int(row.get("y2_2", 0) or 0),
                ))

            page_box.columns.append(col_box)

        data.pages.append(page_box)

    if dirty:
        _save_bbox_cache(vol, cache)

    # ── Ghost boxes for stitched continuations ────────────────────────────
    # Build a lookup so we can inject ghost EntryBoxes into ColumnBox.entries.
    col_box_lut: dict[str, ColumnBox] = {
        col.col_stem: col
        for page in data.pages
        for col in page.columns
    }
    spread_col_stems = set(col_box_lut.keys())

    # Same-spread: primary is here, continuation column is also here
    for page in data.pages:
        for col in page.columns:
            for entry in list(col.entries):   # snapshot to avoid mutation during iter
                if entry.entry_type != "stitched" or not entry.col_stem_2:
                    continue
                if entry.col_stem_2 not in col_box_lut:
                    continue
                c2 = col_box_lut[entry.col_stem_2]
                c2.entries.append(EntryBox(
                    col_stem=entry.col_stem_2,
                    entry_num=-1,
                    x1=c2.x1, y1=c2.y1 + entry.y1_2,
                    x2=c2.x2, y2=c2.y1 + entry.y2_2,
                    catalogue_id=entry.catalogue_id,
                    entry_type="continuation_ghost",
                    col_stem_2=col.col_stem,   # store primary col_stem for reference
                    y1_2=0, y2_2=0,
                ))

    # Cross-spread: primary is on another spread, continuation column is here
    if not df_ocr.empty and "col_stem_2" in df_ocr.columns and "entry_type" in df_ocr.columns:
        cross = df_ocr[
            df_ocr["col_stem_2"].isin(spread_col_stems) &
            ~df_ocr["col_stem"].isin(spread_col_stems) &
            (df_ocr["entry_type"] == "stitched")
        ]
        for _, row in cross.iterrows():
            cs2 = str(row.get("col_stem_2", "") or "")
            if cs2 not in col_box_lut:
                continue
            y1_2 = int(row.get("y1_2", 0) or 0)
            y2_2 = int(row.get("y2_2", 0) or 0)
            cbox = col_box_lut[cs2]
            cbox.entries.append(EntryBox(
                col_stem=cs2,
                entry_num=-1,
                x1=cbox.x1, y1=cbox.y1 + y1_2,
                x2=cbox.x2, y2=cbox.y1 + y2_2,
                catalogue_id=str(row.get("catalogue_id", "")),
                entry_type="continuation_ghost",
                col_stem_2=str(row.get("col_stem", "")),   # primary col_stem
                y1_2=0, y2_2=0,
            ))

    return data


# ── Overlay canvas ─────────────────────────────────────────────────────────────

class OverlayCanvas(tk.Canvas):
    """
    Zoomable / pannable canvas with layered, selectable overlay boxes.

    Multi-select: Shift+click (or Cmd+click on Mac / Ctrl+click on Linux/Win)
    adds/removes boxes from the selection set.
    Draw mode: enabled externally via begin_draw_mode(); drag creates a rect.
    Split mode: shows a draggable horizontal line within the selected entry.
    """

    DEBOUNCE_MS = 40

    def __init__(self, parent, on_select=None, on_edge_drag=None,
                 on_draw_complete=None, on_split_move=None, **kwargs):
        super().__init__(parent, bg="#1e1e1e", highlightthickness=0, **kwargs)
        self._pil   = None
        self._photo = None
        self._zoom  = 1.0
        self._pan   = [0, 0]
        self._after = None

        self._boxes: dict[str, dict] = {}
        self._active_layer = "entry"
        self._selected_bids: set[str] = set()
        self._edge_drag: Optional[dict] = None

        # Draw-mode state (add entry)
        self._draw_mode   = False
        self._draw_start  = None   # (img_x, img_y)
        self._draw_rect_id = None  # canvas item id for preview rect

        # Split-mode state
        self._split_mode    = False
        self._split_col_stem = None
        self._split_y_img   = 0    # current split y in image-pixel space
        self._split_line_id  = None

        self._on_select       = on_select        # callback(set[bid])
        self._on_edge_drag    = on_edge_drag     # callback(bid, edge, box)
        self._on_draw_complete = on_draw_complete # callback(x1,y1,x2,y2) img coords
        self._on_split_move   = on_split_move    # callback(y_img)

        self.bind("<Configure>",       self._on_resize)
        self.bind("<MouseWheel>",      self._on_scroll)
        self.bind("<Button-4>",        lambda e: self._zoom_at(1.15, e.x, e.y))
        self.bind("<Button-5>",        lambda e: self._zoom_at(1/1.15, e.x, e.y))
        self.bind("<Double-Button-1>", self._reset_zoom)
        # Pan: right-click drag or middle-click drag
        self.bind("<ButtonPress-3>",   self._pan_start)
        self.bind("<B3-Motion>",       self._pan_drag)
        self.bind("<ButtonPress-2>",   self._pan_start)
        self.bind("<B2-Motion>",       self._pan_drag)
        # Arrow key pan (requires focus)
        self.bind("<Left>",  lambda e: self._arrow_pan( 40,   0))
        self.bind("<Right>", lambda e: self._arrow_pan(-40,   0))
        self.bind("<Up>",    lambda e: self._arrow_pan(  0,  40))
        self.bind("<Down>",  lambda e: self._arrow_pan(  0, -40))
        self.bind("<ButtonPress-1>",   self._lmb_down)
        self.bind("<B1-Motion>",       self._lmb_drag)
        self.bind("<ButtonRelease-1>", self._lmb_up)

    # ── Public API ─────────────────────────────────────────────────────────

    def load_image(self, pil_img: Image.Image):
        self._pil  = pil_img
        self._zoom = 1.0
        self._pan  = [0, 0]
        self._boxes = {}
        self._selected_bids = set()
        self._draw_mode = False
        self._split_mode = False
        self._redraw()

    def set_layer(self, layer: str):
        self._active_layer = layer
        self._selected_bids = {b for b in self._selected_bids
                               if b.startswith(layer)}
        self._redraw()
        if self._on_select:
            self._on_select(self._selected_bids)

    def add_box(self, box_id: str, x1: int, y1: int, x2: int, y2: int,
                colour: tuple, label: str = "", data=None, layer: str = "entry",
                _redraw: bool = True):
        self._boxes[box_id] = dict(x1=x1, y1=y1, x2=x2, y2=y2,
                                   colour=colour, label=label, data=data, layer=layer)
        if _redraw:
            self._redraw()

    def add_boxes_batch(self, box_list: list[dict]):
        for b in box_list:
            self.add_box(**b, _redraw=False)
        self._redraw()

    def remove_box(self, box_id: str):
        self._boxes.pop(box_id, None)
        self._selected_bids.discard(box_id)

    def update_box(self, box_id: str, **kwargs):
        if box_id in self._boxes:
            self._boxes[box_id].update(kwargs)
            self._redraw()

    def select_set(self, bids: set[str]):
        self._selected_bids = bids
        self._redraw()

    def begin_draw_mode(self):
        self._draw_mode  = True
        self._split_mode = False
        self.config(cursor="crosshair")

    def end_draw_mode(self):
        self._draw_mode = False
        if self._draw_rect_id:
            self.delete(self._draw_rect_id)
            self._draw_rect_id = None
        self.config(cursor="")

    def begin_split_mode(self, col_stem: str, entry_bid: str):
        """Show a draggable split line within the selected entry."""
        self._split_mode     = True
        self._draw_mode      = False
        self._split_col_stem = col_stem
        box = self._boxes.get(entry_bid)
        if box:
            self._split_y_img = (box["y1"] + box["y2"]) / 2
        self.config(cursor="sb_v_double_arrow")
        self._redraw()

    def end_split_mode(self):
        self._split_mode = False
        if self._split_line_id:
            self.delete(self._split_line_id)
            self._split_line_id = None
        self.config(cursor="")
        self._redraw()

    def get_split_y(self) -> int:
        return self._split_y_img

    def canvas_to_img(self, cx, cy):
        ts = self._total_scale()
        return (cx - self._pan[0]) / ts, (cy - self._pan[1]) / ts

    def img_to_canvas(self, ix, iy):
        ts = self._total_scale()
        return round(ix * ts + self._pan[0]), round(iy * ts + self._pan[1])

    # ── Drawing ────────────────────────────────────────────────────────────

    def _fit_scale(self):
        if self._pil is None:
            return 1.0
        return min(max(self.winfo_width(), 1) / self._pil.width,
                   max(self.winfo_height(), 1) / self._pil.height)

    def _total_scale(self):
        return self._fit_scale() * self._zoom

    def _redraw(self):
        self.delete("all")
        if self._pil is None:
            return
        ts = self._total_scale()
        dw = max(1, int(self._pil.width  * ts))
        dh = max(1, int(self._pil.height * ts))
        if abs(self._zoom - 1.0) < 1e-6:
            cw = max(self.winfo_width(),  1)
            ch = max(self.winfo_height(), 1)
            self._pan = [(cw - dw) // 2, (ch - dh) // 2]
        resized     = self._pil.resize((dw, dh), Image.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self.create_image(self._pan[0], self._pan[1], anchor="nw", image=self._photo)

        for bid, box in self._boxes.items():
            if box.get("layer") != self._active_layer \
                    and bid not in self._selected_bids:
                continue
            self._draw_box(bid, box, bid in self._selected_bids)

        if self._split_mode and self._split_y_img:
            _, cy = self.img_to_canvas(0, self._split_y_img)
            cw = self.winfo_width() or int(self.cget("width"))
            self._split_line_id = self.create_line(
                0, cy, cw, cy,
                fill="#cc44cc", width=2, dash=(6, 3), tags="splitline"
            )

    def _draw_box(self, bid: str, box: dict, selected: bool):
        r, g, b, _ = COL_SEL if selected else box["colour"]
        cx1, cy1 = self.img_to_canvas(box["x1"], box["y1"])
        cx2, cy2 = self.img_to_canvas(box["x2"], box["y2"])
        colour = f"#{r:02x}{g:02x}{b:02x}"
        lw   = 3 if selected else 2
        dash = None if selected else (4, 2)
        kw   = dict(outline=colour, width=lw, fill="", tags=(bid, "box"))
        if dash:
            kw["dash"] = dash
        self.create_rectangle(cx1, cy1, cx2, cy2, **kw)
        if box.get("label"):
            self.create_text(cx1 + 4, cy1 + 4, text=box["label"],
                             fill=colour, anchor="nw",
                             font=("Helvetica", 8), tags=(bid,))
        if selected:
            self._draw_handles(bid, box)

    def _draw_handles(self, bid, box):
        midx = (box["x1"] + box["x2"]) / 2
        midy = (box["y1"] + box["y2"]) / 2
        for edge, ix, iy in [("left",   box["x1"], midy),
                              ("right",  box["x2"], midy),
                              ("top",    midx,      box["y1"]),
                              ("bottom", midx,      box["y2"])]:
            cx, cy = self.img_to_canvas(ix, iy)
            self.create_oval(cx - HANDLE_R, cy - HANDLE_R,
                             cx + HANDLE_R, cy + HANDLE_R,
                             fill="red", outline="white", width=1,
                             tags=(bid, "handle", f"handle:{edge}"))

    # ── Zoom / pan ─────────────────────────────────────────────────────────

    def _zoom_at(self, f, cx, cy):
        old = self._zoom
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM, old * f))
        actual = self._zoom / old
        self._pan[0] = int(cx - actual * (cx - self._pan[0]))
        self._pan[1] = int(cy - actual * (cy - self._pan[1]))
        self._redraw()

    def _reset_zoom(self, _e=None):
        self._zoom = 1.0
        self._redraw()

    def _on_scroll(self, e):
        f = 1.15 if e.delta > 0 else 1 / 1.15
        self._zoom_at(f, e.x, e.y)

    def _pan_start(self, e):
        self.focus_set()
        self._pan_drag_start = (e.x, e.y, self._pan[0], self._pan[1])

    def _pan_drag(self, e):
        if not hasattr(self, "_pan_drag_start"):
            return
        sx, sy, spx, spy = self._pan_drag_start
        self._pan = [spx + e.x - sx, spy + e.y - sy]
        self._redraw()

    def _arrow_pan(self, dx: int, dy: int):
        self._pan[0] += dx
        self._pan[1] += dy
        self._redraw()

    def _on_resize(self, _e):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(self.DEBOUNCE_MS, self._redraw)

    # ── Mouse events ───────────────────────────────────────────────────────

    def _lmb_down(self, e):
        self.focus_set()
        # Split mode: drag moves the split line
        if self._split_mode:
            ix, iy = self.canvas_to_img(e.x, e.y)
            self._split_y_img = iy
            if self._on_split_move:
                self._on_split_move(self._split_y_img)
            self._redraw()
            return

        # Draw mode: start rect
        if self._draw_mode:
            self._draw_start = self.canvas_to_img(e.x, e.y)
            return

        # Check handle hit first
        for item in self.find_withtag("handle"):
            if self._item_contains(item, e.x, e.y):
                tags     = self.gettags(item)
                edge     = next(t.split(":")[1] for t in tags if t.startswith("handle:"))
                box_bids = [t for t in tags
                            if t not in ("handle", "box")
                            and not t.startswith("handle:")]
                if box_bids:
                    self._edge_drag = {"box_id": box_bids[0], "edge": edge}
                return

        # Box hit — multi-select: Shift, Ctrl (Linux/Win), or Command/Meta (Mac)
        ctrl = bool(e.state & 0x0001) or bool(e.state & 0x0004) or bool(e.state & 0x0008)
        for item in self.find_withtag("box"):
            if self._item_contains(item, e.x, e.y):
                tags = [t for t in self.gettags(item)
                        if t not in ("box", "handle")
                        and not t.startswith("handle:")]
                if not tags:
                    continue
                bid = tags[0]
                if ctrl:
                    if bid in self._selected_bids:
                        self._selected_bids.discard(bid)
                    else:
                        self._selected_bids.add(bid)
                else:
                    self._selected_bids = {bid}
                self._redraw()
                if self._on_select:
                    self._on_select(self._selected_bids)
                return

        # Empty click — deselect
        if not (bool(e.state & 0x0001) or bool(e.state & 0x0004) or bool(e.state & 0x0008)):
            self._selected_bids = set()
            self._redraw()
            if self._on_select:
                self._on_select(self._selected_bids)

    def _lmb_drag(self, e):
        if self._split_mode:
            ix, iy = self.canvas_to_img(e.x, e.y)
            self._split_y_img = iy
            if self._on_split_move:
                self._on_split_move(self._split_y_img)
            self._redraw()
            return

        if self._draw_mode and self._draw_start:
            ix, iy = self.canvas_to_img(e.x, e.y)
            sx, sy = self._draw_start
            cx1, cy1 = self.img_to_canvas(min(sx, ix), min(sy, iy))
            cx2, cy2 = self.img_to_canvas(max(sx, ix), max(sy, iy))
            if self._draw_rect_id:
                self.delete(self._draw_rect_id)
            self._draw_rect_id = self.create_rectangle(
                cx1, cy1, cx2, cy2, outline="#ff4444", width=2, dash=(4, 2)
            )
            return

        if self._edge_drag:
            bid  = self._edge_drag["box_id"]
            edge = self._edge_drag["edge"]
            ix, iy = self.canvas_to_img(e.x, e.y)
            box    = self._boxes.get(bid)
            if box:
                if   edge == "left":   box["x1"] = round(max(0, min(ix, box["x2"] - 10)))
                elif edge == "right":  box["x2"] = round(max(box["x1"] + 10, ix))
                elif edge == "top":    box["y1"] = round(max(0, min(iy, box["y2"] - 4)))
                elif edge == "bottom": box["y2"] = round(max(box["y1"] + 4, iy))
            self._redraw()

    def _lmb_up(self, e):
        if self._draw_mode and self._draw_start:
            ix, iy = self.canvas_to_img(e.x, e.y)
            sx, sy = self._draw_start
            # Keep as float — rounding happens at save time, not here
            x1, y1 = min(sx, ix), min(sy, iy)
            x2, y2 = max(sx, ix), max(sy, iy)
            self._draw_start = None
            if self._draw_rect_id:
                self.delete(self._draw_rect_id)
                self._draw_rect_id = None
            if x2 - x1 > 4.0 and y2 - y1 > 4.0 and self._on_draw_complete:
                self._on_draw_complete(x1, y1, x2, y2)
            return

        if self._edge_drag:
            bid  = self._edge_drag["box_id"]
            self._edge_drag = None
            box  = self._boxes.get(bid)
            if box and self._on_edge_drag:
                self._on_edge_drag(bid, None, box)

    def _item_contains(self, item, cx, cy):
        x1, y1, x2, y2 = self.bbox(item)
        return x1 <= cx <= x2 and y1 <= cy <= y2


# ── Working entry state ───────────────────────────────────────────────────────

@dataclass
class WorkingEntry:
    """Mutable entry as edited in the GUI before saving."""
    col_stem: str
    y1_px: float    # column-pixel space (float to preserve sub-pixel precision)
    y2_px: float
    original_num: Optional[int] = None   # None = newly added
    catalogue_id: str = ""
    entry_type: str = "normal"
    # Stitched continuations: [{"col_stem": str, "y1_px": float, "y2_px": float}, ...]
    continuations: List[dict] = field(default_factory=list)
    # True = this entry is the continuation half of a stitch; shown as ghost, not saved
    is_continuation: bool = False


def _sort_working_entries(entries: list[WorkingEntry]) -> list[WorkingEntry]:
    """Sort entries top-to-bottom within their column."""
    return sorted(entries, key=lambda e: e.y1_px)


# ── Main application ──────────────────────────────────────────────────────────

class ReviewApp(tk.Tk):

    def __init__(self, initial_vol: int = 1):
        super().__init__()
        self.title("Ottoman Bibliography — Pipeline Correction Tool")
        self.geometry("1400x900")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._cfg         = _load_config()
        self._vol         = initial_vol
        self._spread_data: Optional[SpreadData] = None
        self._selected_bids: set[str] = set()

        # Per-column working entry state: col_stem → list[WorkingEntry]
        # Populated on first interaction with a column's entries.
        self._working: dict[str, list[WorkingEntry]] = {}
        self._dirty_cols: set[str] = set()   # columns with unsaved changes

        # Split mode state
        self._split_bid: Optional[str] = None
        self._split_y:   int = 0

        # Cross-spread stitch state: {"col_stem": str, "we": WorkingEntry}
        self._stitch_pending: Optional[dict] = None

        self._session_corrections: list[str] = []   # log lines
        self._spreads: list[str] = []
        self._current_spread_idx: int = 0

        self._build_ui()
        self._refresh_spread_list()

    # ── UI ─────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)

        self._canvas = OverlayCanvas(
            self,
            on_select=self._on_select,
            on_edge_drag=self._on_edge_drag,
            on_draw_complete=self._on_draw_complete,
            on_split_move=self._on_split_move,
        )
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew", padx=4, pady=4)
        right.columnconfigure(0, weight=1)

        # Volume
        vol_row = ttk.Frame(right)
        vol_row.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        ttk.Label(vol_row, text="Volume:").pack(side="left")
        self._vol_var = tk.IntVar(value=self._vol)
        for v in [1, 2, 3, 4, 5]:
            ttk.Radiobutton(vol_row, text=str(v), variable=self._vol_var,
                            value=v, command=self._on_vol_change).pack(side="left")

        # Layer
        lyr_row = ttk.Frame(right)
        lyr_row.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(lyr_row, text="Layer:").pack(side="left")
        self._layer_var = tk.StringVar(value="entry")
        for lyr, lbl in [("page", "Pages"), ("column", "Columns"), ("entry", "Entries")]:
            ttk.Radiobutton(lyr_row, text=lbl, variable=self._layer_var,
                            value=lyr, command=self._on_layer_change).pack(side="left")

        # Spread navigator
        ttk.Label(right, text="Spread:").grid(row=2, column=0, sticky="w")
        nav = ttk.Frame(right)
        nav.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        nav.columnconfigure(1, weight=1)

        self._btn_prev = ttk.Button(nav, text="◀", width=3,
                                    command=self._go_prev)
        self._btn_prev.grid(row=0, column=0, padx=(0, 2))

        self._spread_idx_var = tk.StringVar()
        self._spread_entry = ttk.Entry(nav, textvariable=self._spread_idx_var,
                                       width=5, justify="center")
        self._spread_entry.grid(row=0, column=1, sticky="ew")
        self._spread_entry.bind("<Return>",    self._on_spread_entry_commit)
        self._spread_entry.bind("<FocusOut>",  self._on_spread_entry_commit)

        self._spread_total_lbl = ttk.Label(nav, text="/ 0", foreground="#888")
        self._spread_total_lbl.grid(row=0, column=2, padx=(2, 2))

        self._btn_next = ttk.Button(nav, text="▶", width=3,
                                    command=self._go_next)
        self._btn_next.grid(row=0, column=3, padx=(2, 0))

        self._spread_name_lbl = ttk.Label(right, text="", foreground="#555",
                                          font=("Helvetica", 8))
        self._spread_name_lbl.grid(row=4, column=0, sticky="w", pady=(0, 2))

        # Keyboard shortcuts: Left/Right arrows when canvas does NOT have focus
        self.bind("<Left>",  lambda e: self._go_prev())
        self.bind("<Right>", lambda e: self._go_next())

        ttk.Separator(right, orient="horizontal").grid(row=5, column=0,
                                                        sticky="ew", pady=4)

        # Selection info
        self._sel_label = ttk.Label(right, text="—", wraplength=280,
                                    justify="left", foreground="#888888")
        self._sel_label.grid(row=6, column=0, sticky="w")

        # Rotation (column only)
        rot_row = ttk.Frame(right)
        rot_row.grid(row=7, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(rot_row, text="Rotation °:").pack(side="left")
        self._rot_var = tk.DoubleVar(value=0.0)
        tk.Spinbox(rot_row, from_=-10.0, to=10.0, increment=0.1, format="%.1f",
                   textvariable=self._rot_var, width=7).pack(side="left", padx=4)

        ttk.Separator(right, orient="horizontal").grid(row=8, column=0,
                                                        sticky="ew", pady=6)

        # Entry operation buttons
        ops = ttk.LabelFrame(right, text="Entry operations")
        ops.grid(row=9, column=0, sticky="ew", pady=(0, 4))
        ops.columnconfigure(0, weight=1)
        ops.columnconfigure(1, weight=1)

        self._btn_merge = ttk.Button(ops, text="Merge selected",
                                     command=self._op_merge, state="disabled")
        self._btn_merge.grid(row=0, column=0, columnspan=2, sticky="ew",
                             padx=4, pady=2)

        self._btn_split = ttk.Button(ops, text="Split here",
                                     command=self._op_split_confirm, state="disabled")
        self._btn_split_start = ttk.Button(ops, text="Split (drag line)",
                                           command=self._op_split_start, state="disabled")
        self._btn_split_start.grid(row=1, column=0, sticky="ew", padx=4, pady=2)
        self._btn_split.grid(row=1, column=1, sticky="ew", padx=4, pady=2)

        self._btn_add = ttk.Button(ops, text="Add entry (draw)",
                                   command=self._op_add_start)
        self._btn_add.grid(row=2, column=0, columnspan=2, sticky="ew",
                           padx=4, pady=2)

        self._btn_delete = ttk.Button(ops, text="Delete selected",
                                      command=self._op_delete, state="disabled")
        self._btn_delete.grid(row=3, column=0, columnspan=2, sticky="ew",
                              padx=4, pady=2)

        ttk.Separator(ops, orient="horizontal").grid(row=4, column=0, columnspan=2,
                                                     sticky="ew", pady=(4, 2))
        self._btn_stitch_start = ttk.Button(ops, text="Start stitch →",
                                            command=self._op_stitch_start,
                                            state="disabled")
        self._btn_stitch_start.grid(row=5, column=0, sticky="ew", padx=4, pady=2)
        self._btn_stitch_finish = ttk.Button(ops, text="Finish stitch ←",
                                             command=self._op_stitch_complete,
                                             state="disabled")
        self._btn_stitch_finish.grid(row=5, column=1, sticky="ew", padx=4, pady=2)
        self._stitch_info_lbl = ttk.Label(ops, text="", foreground="#5599cc",
                                          wraplength=260, font=("Helvetica", 8))
        self._stitch_info_lbl.grid(row=6, column=0, columnspan=2, sticky="ew", padx=4)

        self._btn_unstitch = ttk.Button(ops, text="Remove stitch",
                                        command=self._op_unstitch, state="disabled")
        self._btn_unstitch.grid(row=7, column=0, columnspan=2, sticky="ew",
                                padx=4, pady=2)

        ttk.Separator(right, orient="horizontal").grid(row=9, column=0,
                                                        sticky="ew", pady=4)

        # Note + save
        ttk.Label(right, text="Note:").grid(row=11, column=0, sticky="w")
        self._note_text = tk.Text(right, height=2, width=32)
        self._note_text.grid(row=12, column=0, sticky="ew")
        self._save_btn = ttk.Button(right, text="Save corrections",
                                    command=self._save_all, state="disabled")
        self._save_btn.grid(row=13, column=0, sticky="ew", pady=(4, 0))

        self._cascade_btn = ttk.Button(right, text="Apply cascade",
                                       command=self._run_cascade)
        self._cascade_btn.grid(row=14, column=0, sticky="ew", pady=(2, 0))

        # Log
        ttk.Separator(right, orient="horizontal").grid(row=15, column=0,
                                                        sticky="ew", pady=4)
        ttk.Label(right, text="Saved this session:").grid(row=16, column=0, sticky="w")
        self._log_list = tk.Listbox(right, height=6, exportselection=False,
                                    font=("Courier", 8))
        self._log_list.grid(row=17, column=0, sticky="ew")

        # Status bar
        self._status = tk.StringVar(value="Ready.")
        ttk.Label(right, textvariable=self._status, foreground="#555",
                  wraplength=280).grid(row=18, column=0, sticky="w", pady=(4, 0))

        # ── OCR text strip (full-width, below canvas + right panel) ──────────
        ocr_frame = ttk.LabelFrame(self, text="OCR text")
        ocr_frame.grid(row=1, column=0, columnspan=2, sticky="ew", padx=4, pady=(2, 4))
        ocr_frame.columnconfigure(0, weight=1)
        self._ocr_text = ScrolledText(
            ocr_frame, height=4, wrap="word",
            font=("Helvetica", 10), state="disabled",
            relief="flat", bg="#f5f5f5",
        )
        self._ocr_text.grid(row=0, column=0, sticky="ew", padx=2, pady=2)

    # ── Navigation ─────────────────────────────────────────────────────────

    def _on_vol_change(self):
        self._vol = self._vol_var.get()
        self._current_spread_idx = 0
        self._refresh_spread_list()

    def _on_layer_change(self):
        self._canvas.set_layer(self._layer_var.get())

    def _last_modified_spread(self) -> Optional[str]:
        """Return the spread stem of the most recent correction in the DB for this volume."""
        rows = list_corrections(vol=self._vol)   # returns newest-first (ORDER BY id DESC)
        for row in rows:
            col_stem = row.get("col_stem", "")
            # col_stem format: V_P017_L_L → spread S017
            m = re.search(r'P(\d+)', col_stem)
            if m:
                return f"S{m.group(1)}"
        return None

    def _refresh_spread_list(self):
        out = _output_base(self._cfg)
        self._spreads = [p.stem for p in
                         sorted((out / str(self._vol) / "spreads").glob("S*.png"))]
        total = len(self._spreads)
        self._spread_total_lbl.config(text=f"/ {total}")
        if not total:
            self._current_spread_idx = 0
            self._spread_idx_var.set("")
            self._spread_name_lbl.config(text="")
            return

        # Try to resume at the last-modified spread; fall back to index 0
        last = self._last_modified_spread()
        if last and last in self._spreads:
            start_idx = self._spreads.index(last)
        else:
            start_idx = getattr(self, "_current_spread_idx", 0)
            start_idx = max(0, min(start_idx, total - 1))

        self._current_spread_idx = start_idx
        self._spread_idx_var.set(str(start_idx + 1))
        self._spread_name_lbl.config(text=self._spreads[start_idx])
        self._load_spread(self._spreads[start_idx])

    def _on_spread_entry_commit(self, _=None):
        """Load the spread whose 1-based index the user typed."""
        try:
            idx = int(self._spread_idx_var.get()) - 1
        except ValueError:
            self._spread_idx_var.set(str(self._current_spread_idx + 1))
            return
        total = len(self._spreads)
        if not total:
            return
        idx = max(0, min(idx, total - 1))
        self._current_spread_idx = idx
        self._spread_idx_var.set(str(idx + 1))
        self._spread_name_lbl.config(text=self._spreads[idx])
        self._load_spread(self._spreads[idx])

    def _go_prev(self):
        if not self._spreads or self._current_spread_idx <= 0:
            return
        self._current_spread_idx -= 1
        self._spread_idx_var.set(str(self._current_spread_idx + 1))
        self._spread_name_lbl.config(text=self._spreads[self._current_spread_idx])
        self._load_spread(self._spreads[self._current_spread_idx])

    def _go_next(self):
        if not self._spreads or self._current_spread_idx >= len(self._spreads) - 1:
            return
        self._current_spread_idx += 1
        self._spread_idx_var.set(str(self._current_spread_idx + 1))
        self._spread_name_lbl.config(text=self._spreads[self._current_spread_idx])
        self._load_spread(self._spreads[self._current_spread_idx])

    def _load_spread(self, spread_stem: str):
        # _working and _dirty_cols are intentionally NOT cleared here —
        # edits from other spreads accumulate in memory until Save / Apply cascade.

        # Keep nav display in sync (handles direct calls from stitch flow etc.)
        if spread_stem in self._spreads:
            idx = self._spreads.index(spread_stem)
            if idx != self._current_spread_idx:
                self._current_spread_idx = idx
                self._spread_idx_var.set(str(idx + 1))
                self._spread_name_lbl.config(text=spread_stem)

        self._canvas.delete("all")
        self._canvas._pil = None
        self.update_idletasks()

        data = load_spread(self._vol, spread_stem, self._cfg)
        if data is None:
            messagebox.showerror("Error", f"Could not load {spread_stem}")
            return

        self._spread_data = data
        self._selected_bids = set()
        self._save_btn.config(state="normal" if self._dirty_cols else "disabled")
        self._canvas.select_set(set())

        rgb = cv2.cvtColor(data.spread_img, cv2.COLOR_BGR2RGB)
        self._canvas.load_image(Image.fromarray(rgb))
        self._canvas._active_layer = self._layer_var.get()

        boxes = []
        for page in data.pages:
            px1, py1 = page.x1, page.y1
            boxes.append(dict(
                box_id=f"page:{page.page_stem}",
                x1=px1, y1=py1, x2=page.x2, y2=page.y2,
                colour=COL_PAGE, label=page.page_stem, data=page, layer="page",
            ))
            for col in page.columns:
                boxes.append(dict(
                    box_id=f"col:{col.col_stem}",
                    x1=px1 + col.x1, y1=py1 + col.y1,
                    x2=px1 + col.x2, y2=py1 + col.y2,
                    colour=COL_COL, label=col.col_stem.split("_")[-1],
                    data=(page, col), layer="column",
                ))
                for entry in col.entries:
                    is_stitch = entry.entry_type == "stitched"
                    is_ghost  = entry.entry_type == "continuation_ghost"
                    colour = COL_STITCH if (is_stitch or is_ghost) else COL_ENTRY
                    label  = (entry.catalogue_id or str(entry.entry_num)) + \
                             ("⇢" if is_stitch else ("⇠" if is_ghost else ""))
                    if is_ghost:
                        box_id = f"entry:{col.col_stem}:xghost:{entry.col_stem_2}"
                    else:
                        box_id = f"entry:{col.col_stem}:{entry.entry_num}"
                    boxes.append(dict(
                        box_id=box_id,
                        x1=px1 + entry.x1, y1=py1 + entry.y1,
                        x2=px1 + entry.x2, y2=py1 + entry.y2,
                        colour=colour, label=label,
                        data=None if is_ghost else (page, col, entry), layer="entry",
                    ))

        self._canvas.add_boxes_batch(boxes)

        # Re-apply working-entry state for every column that has been touched.
        # Use _working (not _dirty_cols) as the source of truth so that visual
        # state is restored even after a save has cleared _dirty_cols.
        spread_cols = {col.col_stem for page in data.pages for col in page.columns}
        for col_stem, entries in self._working.items():
            if col_stem in spread_cols:
                # mark_dirty=False: restoring visuals on load shouldn't enable
                # the save button or re-add columns to the pending-save set.
                self._rebuild_canvas_entries(col_stem, mark_dirty=False)

        pending_note = f" ({len(self._dirty_cols)} unsaved col(s))" if self._dirty_cols else ""
        self._status.set(f"Loaded {spread_stem}{pending_note}")

    # ── OCR text display ───────────────────────────────────────────────────

    def _set_ocr_display(self, text: str):
        self._ocr_text.config(state="normal")
        self._ocr_text.delete("1.0", "end")
        self._ocr_text.insert("end", text)
        self._ocr_text.config(state="disabled")

    def _ocr_text_for_entry(self, bid: str) -> str:
        """Return per-line OCR text for an entry, reading sidecar JSON if available."""
        parts = bid.split(":")
        if len(parts) < 3:
            return ""
        col_stem, eid = parts[1], parts[2]

        # Resolve W-index to original_num via _working
        original_num: Optional[int] = None
        if eid.startswith("W"):
            try:
                idx = int(eid[1:]) - 1
                we_list = self._working.get(col_stem, [])
                if 0 <= idx < len(we_list):
                    original_num = we_list[idx].original_num
            except ValueError:
                pass
        else:
            try:
                original_num = int(eid)
            except ValueError:
                pass

        if original_num is None or original_num < 0:
            return "(New entry — OCR not yet run)"

        out = _output_base(self._cfg)

        # Prefer sidecar JSON: gives individual text lines and continuation text
        sidecar = out / str(self._vol) / "entries" / f"{col_stem}_E_{original_num:05d}.json"
        if sidecar.exists():
            try:
                d = json.loads(sidecar.read_text(encoding="utf-8"))
                lines = [l["text"] for l in d.get("lines", [])]
                for cont in d.get("continuations", []):
                    cont_lines = [l["text"] for l in cont.get("lines", [])]
                    if cont_lines:
                        lines.append(f"  ↳ [{cont.get('col_stem', '')}]")
                        lines += [f"    {t}" for t in cont_lines]
                return "\n".join(lines) if lines else "(no OCR lines)"
            except Exception:
                pass

        # Fall back to ocr_text column in the CSV
        ocr_csv = out / f"ocr_vol{self._vol}.csv"
        if ocr_csv.exists():
            try:
                df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
                rows = df[(df["col_stem"] == col_stem) & (df["entry_num"] == original_num)]
                if not rows.empty:
                    return str(rows.iloc[0].get("ocr_text", ""))
            except Exception:
                pass
        return ""

    def _ocr_text_for_column(self, col_stem: str) -> str:
        """Return concatenated OCR text for all entries in a column, from CSV."""
        out = _output_base(self._cfg)
        ocr_csv = out / f"ocr_vol{self._vol}.csv"
        if not ocr_csv.exists():
            return ""
        try:
            df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
            col_df = df[df["col_stem"] == col_stem].sort_values("entry_num")
            parts = []
            for _, row in col_df.iterrows():
                num = row.get("entry_num", "")
                cat = row.get("catalogue_id", "")
                txt = str(row.get("ocr_text", ""))
                header = f"[{num}] {cat}:".strip() if cat else f"[{num}]"
                parts.append(f"{header}  {txt}")
            return "\n".join(parts)
        except Exception:
            return ""

    # ── Selection ──────────────────────────────────────────────────────────

    def _on_select(self, bids: set[str]):
        self._selected_bids = bids
        n = len(bids)

        # Update buttons
        entry_bids = [b for b in bids if b.startswith("entry:")]
        col_bids   = [b for b in bids if b.startswith("col:")]

        self._btn_merge.config(state="normal" if len(entry_bids) >= 2 else "disabled")
        self._btn_split_start.config(state="normal" if len(entry_bids) == 1 else "disabled")
        self._btn_split.config(state="disabled")   # only active in split mode
        self._btn_delete.config(state="normal" if len(entry_bids) >= 1 else "disabled")
        self._btn_stitch_start.config(
            state="normal" if len(entry_bids) == 1 else "disabled"
        )
        # Finish stitch: stitch pending AND 1+ entries selected from a different column
        # (allow selecting from any column that isn't already in the chain)
        pending_cols = set()
        if self._stitch_pending:
            pending_cols.add(self._stitch_pending["col_stem"])
            for c in self._stitch_pending["we"].continuations:
                pending_cols.add(c["col_stem"])
        selected_cols = {b.split(":")[1] for b in entry_bids}
        can_finish = (
            self._stitch_pending is not None
            and len(entry_bids) >= 1
            and bool(selected_cols - pending_cols)
            and not (selected_cols & pending_cols)  # all selected must be new
        )
        self._btn_stitch_finish.config(state="normal" if can_finish else "disabled")

        # Remove stitch: enabled when a single stitched (⇢) entry is selected
        can_unstitch = False
        if len(entry_bids) == 1:
            bid_u = entry_bids[0]
            parts_u = bid_u.split(":")
            if len(parts_u) >= 3:
                col_u, eid_u = parts_u[1], parts_u[2]
                # Check _working first (may already be initialised)
                if col_u in self._working:
                    we_list = self._working[col_u]
                    if eid_u.startswith("W"):
                        try:
                            idx_u = int(eid_u[1:]) - 1
                            if 0 <= idx_u < len(we_list):
                                can_unstitch = bool(we_list[idx_u].continuations)
                        except ValueError:
                            pass
                    else:
                        try:
                            on_u = int(eid_u)
                            can_unstitch = any(we.original_num == on_u and we.continuations
                                               for we in we_list)
                        except ValueError:
                            pass
                # Fallback: check EntryBox data attached to the canvas box
                if not can_unstitch:
                    box_u = self._canvas._boxes.get(bid_u, {})
                    d_u = box_u.get("data")
                    if d_u and len(d_u) >= 3 and hasattr(d_u[2], "entry_type"):
                        can_unstitch = d_u[2].entry_type == "stitched"
        self._btn_unstitch.config(state="normal" if can_unstitch else "disabled")

        if n == 0:
            self._sel_label.config(text="—")
            self._save_btn.config(state="normal" if self._dirty_cols else "disabled")
            self._set_ocr_display("")
        elif len(entry_bids) == 1:
            bid  = entry_bids[0]
            box  = self._canvas._boxes.get(bid, {})
            parts = bid.split(":")
            self._sel_label.config(
                text=f"Entry {parts[2]} in {parts[1]}\n"
                     f"y1={box.get('y1','')}  y2={box.get('y2','')}"
            )
            self._save_btn.config(state="normal")
            self._set_ocr_display(self._ocr_text_for_entry(bid))
        elif len(entry_bids) >= 2:
            self._sel_label.config(text=f"{len(entry_bids)} entries selected")
            self._save_btn.config(state="normal")
            # Sort by canvas y1 so the display reflects top-to-bottom page order,
            # regardless of set iteration order in _selected_bids.
            entry_bids_by_y = sorted(
                entry_bids,
                key=lambda b: self._canvas._boxes.get(b, {}).get("y1", 0),
            )
            self._set_ocr_display(
                "\n—\n".join(self._ocr_text_for_entry(b) for b in entry_bids_by_y)
            )
        elif len(col_bids) == 1:
            bid = col_bids[0]
            box = self._canvas._boxes.get(bid, {})
            col_stem = bid.split(":", 1)[1]
            data = box.get("data")
            rot  = data[1].rotation_deg if data else 0.0
            self._rot_var.set(rot)
            self._sel_label.config(
                text=f"Column: {col_stem}\n"
                     f"x1={box.get('x1','')} y1={box.get('y1','')}\n"
                     f"x2={box.get('x2','')} y2={box.get('y2','')}\n"
                     f"rot={rot:.1f}°"
            )
            self._save_btn.config(state="normal")
            self._set_ocr_display(self._ocr_text_for_column(col_stem))
        else:
            self._sel_label.config(text=f"{n} items selected")
            self._save_btn.config(state="normal")
            self._set_ocr_display("")

    def _on_edge_drag(self, bid: str, _edge, box: dict):
        """Sync a dragged canvas box back into _working and mark the column dirty."""
        if bid.startswith("entry:"):
            parts = bid.split(":")
            col_stem  = parts[1]
            entry_id  = parts[2]   # "{num}" for original, "W{i}" for working

            px1, py1, cx1, cy1 = self._page_col_origin(col_stem)
            new_y1 = box["y1"] - py1 - cy1
            new_y2 = box["y2"] - py1 - cy1

            self._ensure_working(col_stem)
            entries = self._working.get(col_stem, [])
            found   = False

            if entry_id.startswith("W"):
                idx = int(entry_id[1:]) - 1   # W1 → index 0
                if 0 <= idx < len(entries):
                    entries[idx].y1_px = new_y1
                    entries[idx].y2_px = new_y2
                    found = True
            else:
                orig_num = int(entry_id)
                for we in entries:
                    if we.original_num == orig_num:
                        we.y1_px = new_y1
                        we.y2_px = new_y2
                        found = True
                        break

            if found:
                self._working[col_stem] = _sort_working_entries(entries)
                self._dirty_cols.add(col_stem)
                self._save_btn.config(state="normal")
                self._rebuild_canvas_entries(col_stem)

        self._on_select(self._selected_bids)

    # ── Entry operations ───────────────────────────────────────────────────

    def _ensure_working(self, col_stem: str):
        """Initialise the working entry list for a column from spread data."""
        if col_stem in self._working:
            return
        entries = []
        found_in_spread = False
        if self._spread_data:
            for page in self._spread_data.pages:
                for col in page.columns:
                    if col.col_stem != col_stem:
                        continue
                    found_in_spread = True
                    for e in col.entries:
                        if e.entry_type == "continuation_ghost":
                            # Ghost from a stitched primary — treat as is_continuation
                            entries.append(WorkingEntry(
                                col_stem=col_stem,
                                y1_px=e.y1 - col.y1,
                                y2_px=e.y2 - col.y1,
                                original_num=None,
                                catalogue_id=e.catalogue_id,
                                entry_type="continuation_ghost",
                                continuations=[],
                                is_continuation=True,
                            ))
                            continue
                        continuations = []
                        if e.entry_type == "stitched" and e.col_stem_2:
                            continuations = [{"col_stem": e.col_stem_2,
                                              "y1_px": float(e.y1_2),
                                              "y2_px": float(e.y2_2)}]
                        entries.append(WorkingEntry(
                            col_stem=col_stem,
                            y1_px=e.y1 - col.y1,
                            y2_px=e.y2 - col.y1,
                            original_num=e.entry_num,
                            catalogue_id=e.catalogue_id,
                            entry_type=e.entry_type,
                            continuations=continuations,
                        ))
        if not found_in_spread:
            # Column is on a different spread — load its entries from the OCR CSV
            entries = self._load_col_from_csv(col_stem)
        self._working[col_stem] = _sort_working_entries(entries)

    def _load_col_from_csv(self, col_stem: str) -> list:
        """Load working entries for a column directly from the OCR CSV.
        Used as a fallback when the column is on a different spread."""
        out = _output_base(self._cfg)
        ocr_csv = out / f"ocr_vol{self._vol}.csv"
        if not ocr_csv.exists():
            return []
        try:
            df = pd.read_csv(ocr_csv, encoding="utf-8-sig")
        except Exception:
            return []
        col_df = df[df["col_stem"] == col_stem]
        entries = []
        for _, row in col_df.iterrows():
            etype = str(row.get("entry_type", "normal"))
            y1 = int(row.get("y1", 0))
            y2 = int(row.get("y2", 0))
            cs2 = str(row.get("col_stem_2", "") or "")
            continuations: list = []
            if etype == "stitched" and cs2:
                continuations = [{"col_stem": cs2,
                                  "y1_px": float(row.get("y1_2", 0) or 0),
                                  "y2_px": float(row.get("y2_2", 0) or 0)}]
            entries.append(WorkingEntry(
                col_stem=col_stem,
                y1_px=float(y1),
                y2_px=float(y2),
                original_num=int(row.get("entry_num", 0) or 0),
                catalogue_id=str(row.get("catalogue_id", "")),
                entry_type=etype,
                continuations=continuations,
            ))
        return _sort_working_entries(entries)

    def _col_stem_from_bid(self, bid: str) -> Optional[str]:
        if bid.startswith("entry:"):
            return bid.split(":")[1]
        return None

    def _page_col_origin(self, col_stem: str) -> tuple[int, int, int, int]:
        """Return (page_x1, page_y1, col_x1, col_y1) for spread offset math."""
        if self._spread_data:
            for page in self._spread_data.pages:
                for col in page.columns:
                    if col.col_stem == col_stem:
                        return page.x1, page.y1, col.x1, col.y1
        return 0, 0, 0, 0

    def _spread_y_to_col_y(self, col_stem: str, spread_y: int) -> int:
        px1, py1, cx1, cy1 = self._page_col_origin(col_stem)
        return spread_y - py1 - cy1

    def _col_y_to_spread_y(self, col_stem: str, col_y: int) -> int:
        px1, py1, cx1, cy1 = self._page_col_origin(col_stem)
        return py1 + cy1 + col_y

    def _rebuild_canvas_entries(self, col_stem: str, mark_dirty: bool = True):
        """Sync canvas boxes for a column to the current working list.

        mark_dirty=False is used when restoring visual state on spread load so
        the save button and dirty tracking are not affected.
        """
        # Remove all existing entry boxes for this column
        for bid in list(self._canvas._boxes.keys()):
            if bid.startswith(f"entry:{col_stem}:"):
                self._canvas.remove_box(bid)

        px1, py1, cx1, cy1 = self._page_col_origin(col_stem)
        # Find column x-extent
        col_box = self._canvas._boxes.get(f"col:{col_stem}", {})
        bx1 = col_box.get("x1", px1 + cx1)
        bx2 = col_box.get("x2", bx1 + 100)

        for i, we in enumerate(self._working.get(col_stem, []), 1):
            bid    = f"entry:{col_stem}:W{i}"   # "W" prefix marks working entries
            sy1    = py1 + cy1 + we.y1_px
            sy2    = py1 + cy1 + we.y2_px
            if we.is_continuation:
                colour = COL_STITCH
                label  = "⇠"
            elif we.continuations:
                colour = COL_STITCH
                label  = (we.catalogue_id or f"W{i}") + "⇢"
            else:
                colour = COL_ENTRY
                label  = we.catalogue_id or f"W{i}"
            self._canvas.add_box(
                bid, bx1, sy1, bx2, sy2,
                colour,
                label=label,
                layer="entry", _redraw=False,
            )
        self._canvas._redraw()
        if mark_dirty:
            self._dirty_cols.add(col_stem)
            self._save_btn.config(state="normal")

    def _col_x_center(self, col_stem: str) -> float:
        """Return the canvas x-centre of a column box.
        Sort descending by this value to get RTL reading order (right column first)."""
        box = self._canvas._boxes.get(f"col:{col_stem}", {})
        return (box.get("x1", 0) + box.get("x2", 0)) / 2

    def _remove_bids_from_working(self, col_stem: str, bids: list[str]):
        """Remove the working entries identified by *bids* from *col_stem*'s list."""
        entries = self._working.get(col_stem, [])
        sel_nums: set[int]             = set()
        sel_ys:   set[tuple[float, float]] = set()
        for b in bids:
            eid = b.split(":")[2]
            if eid.startswith("W"):
                idx = int(eid[1:]) - 1
                if 0 <= idx < len(entries):
                    we = entries[idx]
                    sel_ys.add((we.y1_px, we.y2_px))
            else:
                try:
                    sel_nums.add(int(eid))
                except ValueError:
                    pass
        self._working[col_stem] = _sort_working_entries([
            we for we in entries
            if we.original_num not in sel_nums
            and (we.y1_px, we.y2_px) not in sel_ys
        ])

    def _op_merge(self):
        entry_bids = sorted(
            [b for b in self._selected_bids if b.startswith("entry:")],
            key=lambda b: self._canvas._boxes.get(b, {}).get("y1", 0)
        )
        if len(entry_bids) < 2:
            return

        # Group by column, ordered left-to-right by canvas x-centre
        col_to_bids: dict[str, list[str]] = {}
        for b in entry_bids:
            col = b.split(":")[1]
            col_to_bids.setdefault(col, []).append(b)

        # Ottoman text is right-to-left: rightmost column (highest x) is read first
        cols_ordered = sorted(col_to_bids, key=self._col_x_center, reverse=True)

        # For each column, ensure working is loaded and compute the merged y-span
        col_spans: dict[str, tuple[float, float]] = {}
        for col in cols_ordered:
            self._ensure_working(col)
            _, py1, _, cy1 = self._page_col_origin(col)
            offset = py1 + cy1
            col_bids = col_to_bids[col]
            boxes = [self._canvas._boxes[b] for b in col_bids if b in self._canvas._boxes]
            if not boxes:
                self._status.set(
                    f"Merge failed: could not locate canvas boxes for {col}. "
                    "Try re-selecting the entries."
                )
                return
            col_spans[col] = (
                min(b["y1"] - offset for b in boxes),
                max(b["y2"] - offset for b in boxes),
            )

        primary_col         = cols_ordered[0]
        p_y1, p_y2          = col_spans[primary_col]

        # Build continuations list for secondary columns
        continuations = [
            {"col_stem": col, "y1_px": col_spans[col][0], "y2_px": col_spans[col][1]}
            for col in cols_ordered[1:]
        ]

        # Replace selected entries in primary column with one merged (+stitched) entry
        self._remove_bids_from_working(primary_col, col_to_bids[primary_col])
        self._working[primary_col].append(
            WorkingEntry(col_stem=primary_col, y1_px=p_y1, y2_px=p_y2,
                         continuations=continuations)
        )
        self._working[primary_col] = _sort_working_entries(self._working[primary_col])
        self._dirty_cols.add(primary_col)
        self._rebuild_canvas_entries(primary_col)

        # In secondary columns, mark the selected entries as continuation ghosts
        # (kept in _working for rendering, excluded from save payload)
        for col in cols_ordered[1:]:
            self._ensure_working(col)
            entries = self._working[col]
            sel_nums: set[int]             = set()
            sel_ys:   set[tuple[float, float]] = set()
            for b in col_to_bids[col]:
                eid = b.split(":")[2]
                if eid.startswith("W"):
                    idx = int(eid[1:]) - 1
                    if 0 <= idx < len(entries):
                        sel_ys.add((entries[idx].y1_px, entries[idx].y2_px))
                else:
                    try:
                        sel_nums.add(int(eid))
                    except ValueError:
                        pass
            for we in entries:
                if we.original_num in sel_nums or (we.y1_px, we.y2_px) in sel_ys:
                    we.is_continuation = True
            self._dirty_cols.add(col)
            self._rebuild_canvas_entries(col)

        self._selected_bids = set()
        self._save_btn.config(state="normal")
        n_cols = len(cols_ordered)
        if n_cols == 1:
            self._status.set(f"Merged {len(entry_bids)} entries in {primary_col}")
        else:
            self._status.set("Stitched " + " → ".join(cols_ordered))

    def _op_stitch_start(self):
        """Record the selected entry as the start of a cross-spread stitch."""
        entry_bids = [b for b in self._selected_bids if b.startswith("entry:")]
        if len(entry_bids) != 1:
            return
        bid      = entry_bids[0]
        col_stem = bid.split(":")[1]
        entry_id = bid.split(":")[2]

        self._ensure_working(col_stem)
        entries = self._working.get(col_stem, [])

        target_we = None
        if entry_id.startswith("W"):
            idx = int(entry_id[1:]) - 1
            if 0 <= idx < len(entries):
                target_we = entries[idx]
        else:
            orig = int(entry_id)
            for we in entries:
                if we.original_num == orig:
                    target_we = we
                    break

        if target_we is None:
            self._status.set("Could not locate entry in working list.")
            return

        self._stitch_pending = {"col_stem": col_stem, "we": target_we}
        self._stitch_info_lbl.config(text=f"Pending: {col_stem}")
        self._btn_stitch_finish.config(state="disabled")   # re-evaluated on next select
        self._status.set(
            f"Stitch pending from {col_stem}. "
            "Navigate to the continuation column, select the entry, then click 'Finish stitch ←'."
        )

    def _op_stitch_complete(self):
        """Add the selected entries as the next continuation in the pending stitch."""
        if not self._stitch_pending:
            return
        entry_bids = [b for b in self._selected_bids if b.startswith("entry:")]
        if not entry_bids:
            return

        # Group by column (all must be new columns not already in the chain)
        col_to_bids: dict[str, list[str]] = {}
        for b in entry_bids:
            col_to_bids.setdefault(b.split(":")[1], []).append(b)

        pending_cols = {self._stitch_pending["col_stem"]}
        for c in self._stitch_pending["we"].continuations:
            pending_cols.add(c["col_stem"])

        if col_to_bids.keys() & pending_cols:
            self._status.set("Selected entries include a column already in the stitch chain.")
            return

        # Ottoman RTL: rightmost column is read first → sort descending by x
        cols_new = sorted(col_to_bids, key=self._col_x_center, reverse=True)

        current_cols = {
            col.col_stem
            for page in (self._spread_data.pages if self._spread_data else [])
            for col in page.columns
        }

        primary_col = self._stitch_pending["col_stem"]
        primary_we  = self._stitch_pending["we"]

        for col in cols_new:
            self._ensure_working(col)
            _, py1, _, cy1 = self._page_col_origin(col)
            offset = py1 + cy1
            boxes = [self._canvas._boxes[b] for b in col_to_bids[col]
                     if b in self._canvas._boxes]
            y1 = min(b["y1"] - offset for b in boxes)
            y2 = max(b["y2"] - offset for b in boxes)
            primary_we.continuations.append({"col_stem": col, "y1_px": y1, "y2_px": y2})
            # Mark selected entries as continuation ghosts
            entries_c = self._working[col]
            sel_nums_c: set[int]             = set()
            sel_ys_c:   set[tuple[float, float]] = set()
            for b in col_to_bids[col]:
                eid = b.split(":")[2]
                if eid.startswith("W"):
                    idx = int(eid[1:]) - 1
                    if 0 <= idx < len(entries_c):
                        sel_ys_c.add((entries_c[idx].y1_px, entries_c[idx].y2_px))
                else:
                    try:
                        sel_nums_c.add(int(eid))
                    except ValueError:
                        pass
            for we in entries_c:
                if we.original_num in sel_nums_c or (we.y1_px, we.y2_px) in sel_ys_c:
                    we.is_continuation = True
            self._dirty_cols.add(col)
            if col in current_cols:
                self._rebuild_canvas_entries(col)

        self._dirty_cols.add(primary_col)
        if primary_col in current_cols:
            self._rebuild_canvas_entries(primary_col)

        self._stitch_pending = None
        self._stitch_info_lbl.config(text="")
        self._btn_stitch_finish.config(state="disabled")
        self._selected_bids = set()
        self._save_btn.config(state="normal")
        chain = [primary_col] + [c["col_stem"] for c in primary_we.continuations]
        self._status.set("Stitched " + " → ".join(chain))

    def _op_unstitch(self):
        """Remove the stitch from the selected primary entry, restoring the
        continuation range as a standalone entry in its column."""
        entry_bids = [b for b in self._selected_bids if b.startswith("entry:")]
        if len(entry_bids) != 1:
            return
        bid = entry_bids[0]
        parts = bid.split(":")
        if len(parts) < 3:
            return
        col_stem, eid = parts[1], parts[2]

        self._ensure_working(col_stem)
        entries = self._working.get(col_stem, [])

        target_we: Optional[WorkingEntry] = None
        if eid.startswith("W"):
            idx = int(eid[1:]) - 1
            if 0 <= idx < len(entries):
                target_we = entries[idx]
        else:
            try:
                orig_num = int(eid)
                for we in entries:
                    if we.original_num == orig_num:
                        target_we = we
                        break
            except ValueError:
                pass

        if target_we is None or not target_we.continuations:
            self._status.set("Select a stitched (⇢) entry to remove the stitch.")
            return

        saved_continuations = list(target_we.continuations)

        # Demote primary entry to normal
        target_we.continuations = []
        target_we.entry_type = "normal"
        self._dirty_cols.add(col_stem)
        self._rebuild_canvas_entries(col_stem)

        current_cols = {c.col_stem for p in (self._spread_data.pages if self._spread_data else [])
                        for c in p.columns}

        # Restore each continuation range as a real entry in its column
        for cont in saved_continuations:
            cont_col = cont["col_stem"]
            y1 = float(cont["y1_px"])
            y2 = float(cont["y2_px"])
            self._ensure_working(cont_col)
            cont_entries = self._working[cont_col]
            # Remove ghost entry covering this y-range (if any)
            cont_entries[:] = [
                we for we in cont_entries
                if not (we.is_continuation and abs(we.y1_px - y1) < 2 and abs(we.y2_px - y2) < 2)
            ]
            # Add back as a real entry
            cont_entries.append(WorkingEntry(
                col_stem=cont_col,
                y1_px=y1,
                y2_px=y2,
                entry_type="normal",
            ))
            self._working[cont_col] = _sort_working_entries(cont_entries)
            self._dirty_cols.add(cont_col)
            if cont_col in current_cols:
                self._rebuild_canvas_entries(cont_col)

        self._selected_bids = set()
        self._btn_unstitch.config(state="disabled")
        self._save_btn.config(state="normal")
        cross_cols = [c["col_stem"] for c in saved_continuations
                      if c["col_stem"] not in current_cols]
        note = f" (cross-spread: {', '.join(cross_cols)} will update on apply)" if cross_cols else ""
        self._status.set(f"Unstitched {col_stem}{note}. Save to apply.")

    def _op_split_start(self):
        entry_bids = [b for b in self._selected_bids if b.startswith("entry:")]
        if len(entry_bids) != 1:
            return
        bid = entry_bids[0]
        col_stem = bid.split(":")[1]
        self._split_bid = bid
        self._canvas.begin_split_mode(col_stem, bid)
        self._btn_split.config(state="normal")
        self._btn_split_start.config(state="disabled")
        self._status.set("Drag the purple line to set split point, then click 'Split here'")

    def _on_split_move(self, y_img: int):
        self._split_y = y_img

    def _op_split_confirm(self):
        if not self._split_bid:
            return
        bid      = self._split_bid
        col_stem = bid.split(":")[1]
        box      = self._canvas._boxes.get(bid, {})

        split_col_y = self._spread_y_to_col_y(col_stem, self._split_y)
        y1_col      = self._spread_y_to_col_y(col_stem, box.get("y1", 0))
        y2_col      = self._spread_y_to_col_y(col_stem, box.get("y2", 0))

        if not (y1_col + 2 < split_col_y < y2_col - 2):
            self._status.set("Split line must be inside the entry bounds.")
            return

        self._ensure_working(col_stem)

        # Replace the entry being split with two new entries
        new_list = []
        replaced = False
        for we in self._working[col_stem]:
            if we.y1_px == y1_col and we.y2_px == y2_col and not replaced:
                new_list.append(WorkingEntry(col_stem=col_stem,
                                             y1_px=y1_col, y2_px=split_col_y))
                new_list.append(WorkingEntry(col_stem=col_stem,
                                             y1_px=split_col_y, y2_px=y2_col))
                replaced = True
            else:
                new_list.append(we)

        if not replaced:
            # Entry came from canvas directly; just add both halves
            new_list.append(WorkingEntry(col_stem=col_stem,
                                         y1_px=y1_col, y2_px=split_col_y))
            new_list.append(WorkingEntry(col_stem=col_stem,
                                         y1_px=split_col_y, y2_px=y2_col))

        self._working[col_stem] = _sort_working_entries(new_list)
        self._split_bid = None
        self._canvas.end_split_mode()
        self._btn_split.config(state="disabled")
        self._btn_split_start.config(state="disabled")
        self._rebuild_canvas_entries(col_stem)
        self._status.set(f"Split entry in {col_stem}")

    def _op_delete(self):
        entry_bids = [b for b in self._selected_bids if b.startswith("entry:")]
        if not entry_bids:
            return

        # Group by column so we only rebuild each column once
        by_col: dict[str, list[str]] = {}
        for bid in entry_bids:
            col_stem = bid.split(":")[1]
            by_col.setdefault(col_stem, []).append(bid)

        for col_stem, bids in by_col.items():
            self._ensure_working(col_stem)
            entries = self._working.get(col_stem, [])

            to_remove_nums  = set()
            to_remove_ys    = set()
            for bid in bids:
                parts = bid.split(":")
                entry_id = parts[2]
                if entry_id.startswith("W"):
                    idx = int(entry_id[1:]) - 1
                    if 0 <= idx < len(entries):
                        we = entries[idx]
                        to_remove_ys.add((we.y1_px, we.y2_px))
                else:
                    to_remove_nums.add(int(entry_id))

            new_list = [
                we for we in entries
                if we.original_num not in to_remove_nums
                and (we.y1_px, we.y2_px) not in to_remove_ys
            ]
            self._working[col_stem] = _sort_working_entries(new_list)
            self._dirty_cols.add(col_stem)
            self._rebuild_canvas_entries(col_stem)

        self._selected_bids = set()
        n = sum(len(v) for v in by_col.values())
        self._save_btn.config(state="normal")
        self._status.set(f"Deleted {n} entr{'y' if n == 1 else 'ies'}.")

    def _op_add_start(self):
        self._canvas.begin_draw_mode()
        self._status.set("Drag to draw a new entry rectangle.")

    def _on_draw_complete(self, x1: float, y1: float, x2: float, y2: float):
        """Called when user finishes drawing a new entry rectangle."""
        self._canvas.end_draw_mode()

        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2

        col_stem = self._find_col_at(mid_x, mid_y)
        if col_stem is None:
            messagebox.showwarning("No column", "No column boxes found on this spread.")
            return

        col_y1 = self._spread_y_to_col_y(col_stem, y1)
        col_y2 = self._spread_y_to_col_y(col_stem, y2)

        self._ensure_working(col_stem)
        self._working[col_stem].append(
            WorkingEntry(col_stem=col_stem, y1_px=col_y1, y2_px=col_y2)
        )
        self._working[col_stem] = _sort_working_entries(self._working[col_stem])

        # Ensure entry layer is active so the new box is visible
        if self._layer_var.get() != "entry":
            self._layer_var.set("entry")
            self._canvas.set_layer("entry")

        self._rebuild_canvas_entries(col_stem)
        self._status.set(f"Added entry in {col_stem}")

    def _find_col_at(self, sx: float, sy: float) -> Optional[str]:
        """Return col_stem whose canvas box contains spread-pixel point (sx, sy).
        Falls back to the nearest column by x-distance when the point is outside
        all column bboxes (handles imprecise template-match bboxes)."""
        best_col: Optional[str] = None
        best_dist = float("inf")
        for bid, box in self._canvas._boxes.items():
            if not bid.startswith("col:"):
                continue
            col_stem = bid.split(":", 1)[1]
            if box["x1"] <= sx <= box["x2"] and box["y1"] <= sy <= box["y2"]:
                return col_stem
            # Track nearest column for fallback (use x-distance; columns are side by side)
            cx = (box["x1"] + box["x2"]) / 2
            dist = abs(sx - cx)
            if dist < best_dist:
                best_dist = dist
                best_col = col_stem
        return best_col

    # ── Saving ─────────────────────────────────────────────────────────────

    def _save_all(self):
        note = self._note_text.get("1.0", "end").strip()
        saved = 0

        # Save dirty entry columns as entry_segmentation corrections
        for col_stem in list(self._dirty_cols):
            we_list = self._working.get(col_stem, [])
            spans = []
            for we in _sort_working_entries(we_list):
                if we.is_continuation:
                    continue   # encoded in primary's continuations list, not saved here
                span: dict = {"y1_px": round(we.y1_px), "y2_px": round(we.y2_px)}
                if we.continuations:
                    span["continuations"] = [
                        {"col_stem": c["col_stem"],
                         "y1_px": round(c["y1_px"]),
                         "y2_px": round(c["y2_px"])}
                        for c in we.continuations
                    ]
                spans.append(span)
            payload = {"entries": spans}
            cid = add_correction(self._vol, col_stem,
                                 "entry_segmentation", payload, note)
            line = f"[{cid}] entry_seg {col_stem}"
            self._log_list.insert("end", line)
            self._session_corrections.append(line)
            saved += 1

        # Save selected column boundary correction
        for bid in self._selected_bids:
            if bid.startswith("col:"):
                col_stem = bid.split(":", 1)[1]
                if self._save_column_correction(col_stem, note):
                    saved += 1

        self._dirty_cols.clear()
        if saved:
            self._status.set(f"Saved {saved} correction(s).")
        self._note_text.delete("1.0", "end")
        self._log_list.see("end")

    def _save_column_correction(self, col_stem: str, note: str) -> bool:
        box = self._canvas._boxes.get(f"col:{col_stem}", {})
        if not box:
            return False

        page_origin = self._find_page_origin(col_stem)
        if page_origin is None:
            return False
        px1, py1 = page_origin

        x1 = box["x1"] - px1;  y1 = box["y1"] - py1
        x2 = box["x2"] - px1;  y2 = box["y2"] - py1
        rot = round(self._rot_var.get(), 2)

        neighbour = self._find_adjacent_column(col_stem, x1, y1, x2, y2)
        if neighbour is not None:
            result = messagebox.askyesno(
                "Overlapping column",
                f"New boundary overlaps {neighbour.col_stem}.\n"
                f"Select it to correct it too before saving.",
            )
            if result:
                self._canvas.select_set({f"col:{neighbour.col_stem}"})
                self._on_select({f"col:{neighbour.col_stem}"})
            return False

        payload = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "rotation_deg": rot}
        cid  = add_correction(self._vol, col_stem, "column_boundary", payload, note)
        line = f"[{cid}] col_boundary {col_stem}"
        self._log_list.insert("end", line)
        self._session_corrections.append(line)
        return True

    # ── Cascade ────────────────────────────────────────────────────────────

    def _run_cascade(self):
        """Save any pending dirty state, then apply all pending corrections in a thread."""
        if self._dirty_cols:
            self._save_all()

        pending = list_corrections(vol=self._vol, status="pending")
        if not pending:
            self._status.set("No pending corrections to apply.")
            return

        self._cascade_btn.config(state="disabled")
        self._save_btn.config(state="disabled")
        self._status.set(f"Applying {len(pending)} correction(s)…")
        self.update_idletasks()

        def _worker():
            from lib.pipeline_runner import apply_correction
            ok = 0
            fail = 0
            for c in pending:
                cid = c["id"]
                try:
                    success = apply_correction(cid)
                    if success:
                        ok += 1
                        self.after(0, self._cascade_log,
                                   f"[{cid}] ✓ {c['correction_type']} {c['col_stem']}")
                    else:
                        fail += 1
                        self.after(0, self._cascade_log,
                                   f"[{cid}] ✗ {c['correction_type']} {c['col_stem']}")
                except Exception as exc:
                    fail += 1
                    self.after(0, self._cascade_log,
                               f"[{cid}] ERROR {c['col_stem']}: {exc}")
            msg = f"Cascade done: {ok} applied"
            if fail:
                msg += f", {fail} failed — check logs"
            self.after(0, self._cascade_done, msg)

        threading.Thread(target=_worker, daemon=True).start()

    def _cascade_log(self, line: str):
        self._log_list.insert("end", line)
        self._log_list.see("end")
        self._status.set(line)

    def _cascade_done(self, msg: str):
        self._status.set(msg)
        self._cascade_btn.config(state="normal")
        self._save_btn.config(
            state="normal" if (self._dirty_cols or self._selected_bids) else "disabled"
        )

    # ── Exit ───────────────────────────────────────────────────────────────

    def _on_close(self):
        if self._dirty_cols:
            n = len(self._dirty_cols)
            if messagebox.askyesno(
                "Unsaved corrections",
                f"{n} column(s) have unsaved entry corrections.\n"
                f"Save them before closing?"
            ):
                self._save_all()
        self.destroy()

    # ── Helpers ────────────────────────────────────────────────────────────

    def _find_page_origin(self, col_stem: str) -> Optional[tuple[int, int]]:
        if self._spread_data is None:
            return None
        page_stem = "_".join(col_stem.split("_")[:3])
        for page in self._spread_data.pages:
            if page.page_stem == page_stem:
                return page.x1, page.y1
        return None

    def _find_adjacent_column(self, col_stem, nx1, ny1, nx2, ny2):
        if self._spread_data is None:
            return None
        page_stem = "_".join(col_stem.split("_")[:3])
        for page in self._spread_data.pages:
            if page.page_stem != page_stem:
                continue
            for col in page.columns:
                if col.col_stem == col_stem:
                    continue
                if min(nx2, col.x2) - max(nx1, col.x1) > 2:
                    return col
        return None


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Ottoman Bibliography correction GUI")
    p.add_argument("--vol", type=int, default=1)
    args = p.parse_args()
    ReviewApp(initial_vol=args.vol).mainloop()


if __name__ == "__main__":
    sys.exit(main())
