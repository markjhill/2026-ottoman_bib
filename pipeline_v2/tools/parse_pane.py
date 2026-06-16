#!/usr/bin/env python3
"""
ParseReviewPane — review_parsed.py's GUI refactored as a ttk.Frame.

Improvements over the original:
  * Editable parsed fields (catalogue, title, author, date …).  Read-only
    fields (raw_ocr, parse_notes, parse_confidence) remain uneditable.
    Any manual change is logged as [Manual edit: field1, …] appended to
    parse_notes and recorded as a parse_manual_edit correction.
  * Y-offset bug fixed: _col_pos_on_page() uses cv2.matchTemplate to find
    BOTH the x AND y position of the column PNG within the page PNG.  Entry
    bounding boxes are then drawn offset by col_y_start so they align
    correctly even when YOLO detected the column starting at a non-zero y.
  * Multi-publication entries: a publication-index selector appears above the
    form when the entry has more than one publication row.

Bridge methods for CombinedApp:
  jump_to_entry(entry_img)   – select an entry by filename
  current_entry_img()        – return current entry filename (or None)
  reload()                   – public reload after external changes
  change_vol(vol, model)     – switch volume/model
  on_close_check()           – return True if safe to close
"""
from __future__ import annotations

import shutil
import sys
import threading
from pathlib import Path
from typing import Optional

import pandas as pd

_SYMLINK = Path.home() / ".ottoman_pipeline"
ROOT = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk, ImageDraw
    import cv2
    import numpy as np
except ImportError as exc:
    sys.exit(f"Missing dependency: {exc}")

import logging
log = logging.getLogger(__name__)

from cascade_ops import (
    EDITABLE_FIELDS, BOOL_FIELDS, READONLY_FIELDS,
    parse_entry_filename, col_stem_from_img,
    entries_dir, source_csv_path, corrected_csv_path, ocr_csv_path,
    record_correction, mark_applied,
    load_stitch_map, list_col_stems, list_col_entries, build_issue_list,
    cascade_split, cascade_merge_same, cascade_stitch, cascade_unstitch,
    cascade_delete, cascade_insert, cascade_recrop,
    reparse_image, reparse_image_addendum, link_addendum,
    read_corrected_csv, update_corrected_csv,
)


# ── Constants ──────────────────────────────────────────────────────────────────

MIN_ZOOM  = 0.05
MAX_ZOOM  = 10.0
SPLIT_COLOUR  = "#e05555"
STITCH_COLOUR = "#5599ee"

CATEGORIES = [
    ("all",          "All issues"),
    ("failed",       "Failed (no parse)"),
    ("low",          "Low confidence"),
    ("unlinked_add", "Unlinked addendum"),
    ("missing_id",   "Missing ID"),
    ("medium",       "Medium confidence"),
]

_TAG = {"failed": "FAI", "low": "LOW", "unlinked_add": "ADD",
        "missing_id": "MIS", "medium": "MED", "ok": " ok "}


def _safe_int(v, default: int = -1) -> int:
    """Parse a value that may be float-formatted ('1.0') or NaN to int."""
    try:
        return int(float(v))
    except (ValueError, TypeError):
        return default


# ── Reparse-failed batch dialog ────────────────────────────────────────────────

class ReparseFailedDialog(tk.Toplevel):
    """
    Modal progress dialog that re-parses every entry whose parse_confidence
    is 'failed'.  Entries that fail again are left in place for individual
    review; the log lists both outcomes so the user knows what happened.
    """

    def __init__(self, parent,
                 entries: "list[tuple[str, Path, Path, int]]",
                 model: str, max_tokens: int):
        """
        entries — list of (entry_img, edir, corrected_csv, vol) tuples,
                  one per failed entry.  Paths are per-entry so multi-volume
                  batches are handled correctly.
        """
        super().__init__(parent)
        self.title("Reparse All Failed Entries")
        self.resizable(True, True)
        self.minsize(500, 380)

        self._entries       = entries   # list[(entry_img, edir, csv, vol)]
        self._model         = model
        self._max_tokens    = max_tokens
        self._cancelled     = False
        self._done          = False
        self._n_ok          = 0
        self._n_fail        = 0

        n = len(entries)
        tk.Label(self,
                 text=f"{n} failed entr{'y' if n == 1 else 'ies'} will be re-parsed.",
                 font=("", 11, "bold")).pack(padx=20, pady=(14, 4))
        tk.Label(self,
                 text="Entries that still fail afterwards are left unchanged for individual review.",
                 font=("", 9), fg="#666").pack(padx=20, pady=(0, 6))

        self._prog_lbl = tk.StringVar(value="Press Start to begin.")
        tk.Label(self, textvariable=self._prog_lbl, font=("", 9),
                 anchor="w").pack(fill="x", padx=20)

        self._prog_var = tk.IntVar(value=0)
        self._bar = ttk.Progressbar(self, variable=self._prog_var,
                                    maximum=max(n, 1), length=460)
        self._bar.pack(padx=20, pady=(4, 6))

        # Scrollable log
        lf = tk.Frame(self)
        lf.pack(fill="both", expand=True, padx=20, pady=(0, 6))
        self._log = tk.Text(lf, height=14, font=("Courier", 8),
                            state="disabled", bg="#111", fg="#ccc",
                            wrap="none")
        vsb = tk.Scrollbar(lf, orient="vertical",  command=self._log.yview)
        hsb = tk.Scrollbar(lf, orient="horizontal", command=self._log.xview)
        self._log.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self._log.tag_configure("ok",   foreground="#66dd66")
        self._log.tag_configure("fail", foreground="#ff6666")
        self._log.tag_configure("info", foreground="#aaaaaa")
        vsb.pack(side="right",  fill="y")
        hsb.pack(side="bottom", fill="x")
        self._log.pack(side="left", fill="both", expand=True)

        bf = tk.Frame(self)
        bf.pack(pady=(0, 12))
        self._start_btn = tk.Button(bf, text="Start",
                                    command=self._start,
                                    bg="#4a90d9", fg="white", padx=14, pady=3)
        self._start_btn.pack(side="left", padx=6)
        self._close_btn = tk.Button(bf, text="Cancel",
                                    command=self._on_close,
                                    padx=14, pady=3)
        self._close_btn.pack(side="left", padx=6)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.grab_set()
        self.focus_set()

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _append(self, text: str, tag: str = "info") -> None:
        self._log.config(state="normal")
        self._log.insert("end", text + "\n", tag)
        self._log.see("end")
        self._log.config(state="disabled")

    def _on_close(self) -> None:
        if self._done:
            self.destroy()
        else:
            self._cancelled = True
            self._close_btn.config(text="Stopping…", state="disabled")

    # ── Batch logic ────────────────────────────────────────────────────────────

    def _start(self) -> None:
        self._start_btn.config(state="disabled")
        self._close_btn.config(text="Stop")
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        n = len(self._entries)
        self.after(0, self._append,
                   f"Starting batch reparse of {n} entries …", "info")

        for i, (entry_img, edir, corrected_csv, vol) in enumerate(self._entries, 1):
            if self._cancelled:
                self.after(0, self._finish, True, i - 1)
                return

            self.after(0, self._prog_lbl.set,
                       f"Reparsing {i} / {n}:  {entry_img}")
            self.after(0, self._prog_var.set, i - 1)

            img_path = edir / entry_img
            if not img_path.exists():
                self._n_fail += 1
                self.after(0, self._append,
                           f"  ✗  {entry_img}  (PNG not found on disk)", "fail")
                self.after(0, self._prog_var.set, i)
                continue

            try:
                new_rows = reparse_image(img_path, self._model, vol,
                                         max_tokens=self._max_tokens)
                update_corrected_csv(corrected_csv, {entry_img}, new_rows)
                # Determine outcome from the returned rows
                conf = (new_rows[0].get("parse_confidence", "failed")
                        if new_rows else "failed")
                if str(conf).strip().lower() in ("failed", ""):
                    self._n_fail += 1
                    self.after(0, self._append,
                               f"  ✗  {entry_img}  (still failed)", "fail")
                else:
                    self._n_ok += 1
                    self.after(0, self._append,
                               f"  ✓  {entry_img}  [{conf}]", "ok")
            except Exception as exc:
                self._n_fail += 1
                self.after(0, self._append,
                           f"  ✗  {entry_img}  ERROR: {exc}", "fail")

            self.after(0, self._prog_var.set, i)

        self.after(0, self._finish, False, n)

    def _finish(self, cancelled: bool, processed: int) -> None:
        self._done = True
        n = len(self._entries)
        if cancelled:
            skipped = n - processed
            msg = (f"Stopped after {processed} / {n}.  "
                   f"{self._n_ok} ok · {self._n_fail} failed · {skipped} skipped.")
        else:
            msg = (f"Done.  {self._n_ok} succeeded · "
                   f"{self._n_fail} still failed (see log above).")
        self._prog_lbl.set(msg)
        self._prog_var.set(processed)
        self._append("─" * 55, "info")
        self._append(msg, "info")
        self._close_btn.config(text="Close", state="normal")


# ── Stitch dialog ──────────────────────────────────────────────────────────────

class StitchDialog(tk.Toplevel):
    def __init__(self, parent, vol: int, primary_img: str, primary_path: Path):
        super().__init__(parent)
        self.vol          = vol
        self.primary_img  = primary_img
        self.primary_path = primary_path
        self.result: Optional[str] = None

        self.title(f"Stitch — {primary_img}")
        self.geometry("900x650")
        self.resizable(True, True)
        self.grab_set()

        self._pil_primary  = Image.open(primary_path)
        self._pil_cont:    Optional[Image.Image] = None
        self._tk_primary:  Optional[ImageTk.PhotoImage] = None
        self._tk_cont:     Optional[ImageTk.PhotoImage] = None
        self._cont_img:    Optional[str] = None

        self._build()
        self._load_col_stems()

    def _build(self):
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        hdr = tk.Frame(self, bg="#e8e8e8")
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=(4,0))
        tk.Label(hdr, text="Primary entry (fixed):", bg="#e8e8e8",
                 font=("",9,"bold")).pack(side="left", padx=6)
        tk.Label(hdr, text=self.primary_img, bg="#e8e8e8",
                 font=("Courier",9)).pack(side="left")

        left = tk.Frame(self, bd=1, relief="sunken")
        left.grid(row=1, column=0, sticky="nsew", padx=(4,2), pady=4)
        left.rowconfigure(0, weight=1); left.columnconfigure(0, weight=1)
        self._canvas_p = tk.Canvas(left, bg="#333")
        self._canvas_p.grid(sticky="nsew")
        self._canvas_p.bind("<Configure>", lambda _: self._render_primary())

        right = tk.Frame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(2,4), pady=4)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        tk.Label(right, text="Column:", anchor="w").grid(row=0, column=0, sticky="w", padx=4, pady=(4,0))
        self._col_var = tk.StringVar()
        self._col_combo = ttk.Combobox(right, textvariable=self._col_var,
                                        state="readonly", width=26)
        self._col_combo.grid(row=1, column=0, sticky="ew", padx=4, pady=(0,4))
        self._col_combo.bind("<<ComboboxSelected>>", self._on_col_select)

        lb_frame = tk.Frame(right)
        lb_frame.grid(row=2, column=0, sticky="nsew", padx=4)
        lb_frame.columnconfigure(0, weight=1); lb_frame.rowconfigure(0, weight=1)
        sb = tk.Scrollbar(lb_frame)
        sb.grid(row=0, column=1, sticky="ns")
        self._entry_lb = tk.Listbox(lb_frame, yscrollcommand=sb.set,
                                     font=("Courier",8), selectmode="single")
        self._entry_lb.grid(row=0, column=0, sticky="nsew")
        sb.config(command=self._entry_lb.yview)
        self._entry_lb.bind("<<ListboxSelect>>", self._on_entry_select)

        self._cont_canvas = tk.Canvas(right, bg="#444", height=180)
        self._cont_canvas.grid(row=3, column=0, sticky="ew", padx=4, pady=(4,0))
        self._cont_label = tk.StringVar(value="← select continuation entry")
        tk.Label(right, textvariable=self._cont_label, font=("",9),
                 fg="#555").grid(row=4, column=0, sticky="w", padx=4)

        bot = tk.Frame(self)
        bot.grid(row=2, column=0, columnspan=2, sticky="ew", padx=4, pady=(0,6))
        tk.Button(bot, text="✓ Confirm Stitch", command=self._confirm,
                  bg="#d06000", fg="white", padx=12, pady=4).pack(side="right", padx=4)
        tk.Button(bot, text="Cancel", command=self.destroy,
                  bg="#888", fg="white", padx=12, pady=4).pack(side="right")
        self._status_var = tk.StringVar(value="Select a continuation entry from the right panel.")
        tk.Label(bot, textvariable=self._status_var, fg="#444",
                 font=("",9)).pack(side="left", padx=4)

    def _load_col_stems(self):
        stems = list_col_stems(self.vol)
        self._col_combo["values"] = stems
        primary_stem = col_stem_from_img(self.primary_img)
        idx = stems.index(primary_stem) + 1 if primary_stem in stems else 0
        if idx < len(stems):
            self._col_combo.current(idx)
            self._on_col_select()

    def _on_col_select(self, _=None):
        col_stem = self._col_var.get()
        entries  = list_col_entries(self.vol, col_stem)
        self._entry_lb.delete(0, "end")
        for e in entries:
            self._entry_lb.insert("end", e)

    def _on_entry_select(self, _=None):
        sel = self._entry_lb.curselection()
        if not sel:
            return
        entry = self._entry_lb.get(sel[0])
        self._cont_img = entry
        path = entries_dir(self.vol) / entry
        if path.exists():
            self._pil_cont = Image.open(path)
            self._render_cont()
            self._cont_label.set(entry)
            self._status_var.set(f"Primary: {self.primary_img}  +  Continuation: {entry}")

    def _render_primary(self):
        if self._pil_primary is None:
            return
        cw = self._canvas_p.winfo_width() or 300
        ch = self._canvas_p.winfo_height() or 400
        img = self._pil_primary.copy()
        img.thumbnail((cw, ch), Image.LANCZOS)
        self._tk_primary = ImageTk.PhotoImage(img)
        self._canvas_p.delete("all")
        self._canvas_p.create_image(cw//2, ch//2, anchor="center", image=self._tk_primary)

    def _render_cont(self):
        if self._pil_cont is None:
            return
        cw = max(self._cont_canvas.winfo_width(), 200)
        img = self._pil_cont.copy()
        img.thumbnail((cw, 160), Image.LANCZOS)
        self._tk_cont = ImageTk.PhotoImage(img)
        self._cont_canvas.config(height=img.height + 10)
        self._cont_canvas.delete("all")
        self._cont_canvas.create_image(cw//2, (img.height+10)//2, anchor="center",
                                        image=self._tk_cont)

    def _confirm(self):
        if not self._cont_img:
            messagebox.showwarning("No continuation", "Select a continuation entry first.",
                                   parent=self)
            return
        if self._cont_img == self.primary_img:
            messagebox.showwarning("Same entry", "Continuation must differ from primary.",
                                   parent=self)
            return
        self.result = self._cont_img
        self.destroy()


# ── Parse-review pane ──────────────────────────────────────────────────────────

class ParseReviewPane(ttk.Frame):
    """
    Parse-review pane embedded in a ttk.Notebook tab.
    Functionally equivalent to review_parsed.py's ReviewParsedApp but as a Frame.
    """

    def __init__(self, parent, vol: int, model: str):
        super().__init__(parent)
        self.vol   = vol
        self.model = model

        self._source_csv    = source_csv_path(vol)
        self._corrected_csv = corrected_csv_path(vol)
        self._ocr_csv       = ocr_csv_path(vol)
        self._edir          = entries_dir(vol)
        self._col_dir       = ROOT / "output" / str(vol) / "columns"

        # Multi-volume state
        self._multi_vol    = False
        self._active_vols: list[int] = [vol]

        self._stitch_map:   dict = {}
        self._ocr_df:       Optional[pd.DataFrame] = None

        self._pil_img: Optional[Image.Image]        = None
        self._tk_img:  Optional[ImageTk.PhotoImage] = None
        self._zoom   = 1.0
        self._pan_x  = self._pan_y = 0.0
        self._drag   = None

        self._tk_col_ctx:  Optional[ImageTk.PhotoImage] = None
        self._col_scale:   float = 1.0
        self._col_disp_h:  int   = 0
        # Cache: col_stem → (x_offset, y_offset) in page image
        self._col_pos_cache: dict[str, tuple[int, int]] = {}

        self._split_mode = False
        self._split_frac: Optional[float] = None

        self._insert_mode = False
        self._insert_drag: Optional[tuple] = None

        self._adjust_mode   = False
        self._adjust_handle: Optional[str]   = None
        self._adjust_y1:     Optional[float] = None
        self._adjust_y2:     Optional[float] = None
        # y-offset of column within page, used for insert/adjust coordinate mapping
        self._col_y_offset: int = 0

        self._col_zoom: float = 1.0

        self._all_entries: list[dict] = []
        self._issues:      list[dict] = []
        self._filtered:    list[dict] = []
        self.current_entry: Optional[dict] = None

        self._issues_only = tk.BooleanVar(value=True)
        self._cat_filter  = tk.StringVar(value="all")
        self._search_var  = tk.StringVar()
        self._search_var.trace_add("write", lambda *_: self._apply_filter())
        self._working = False

        # Sort and suspicious-flag state
        self._sort_mode        = tk.StringVar(value="filename")   # "filename" | "catalogue"
        self._sus_only         = tk.BooleanVar(value=False)
        self._suspicious_flags: dict[str, str] = {}  # entry_img → reason

        # Editable fields state
        self._field_vars:    dict[str, tk.Variable] = {}
        self._field_widgets: dict[str, tk.Widget]   = {}
        self._field_modified: set[str] = set()
        self._pub_idx: int = 0      # index of currently displayed publication row
        self._pub_idx_var = tk.IntVar(value=0)
        self._updating_form = False  # guard to suppress traces during programmatic updates

        self._build_ui()
        self._load_data()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=0)
        self.columnconfigure(0, weight=1)

        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.grid(row=0, column=0, sticky="nsew")

        # ── Pane 0: Entry list ────────────────────────────────────────────────
        left = tk.Frame(pw, width=255, bg="#f0f0f0")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(8, weight=1)   # listbox gets all spare height

        self._vol_label = tk.Label(left, text=f"Vol {self.vol} — Entries",
                                   font=("",11,"bold"), bg="#f0f0f0")
        self._vol_label.grid(row=0, column=0, sticky="w", padx=6, pady=(6,0))
        self._count_var = tk.StringVar(value="Loading…")
        tk.Label(left, textvariable=self._count_var, bg="#f0f0f0",
                 font=("",9), fg="#666").grid(row=1, column=0, sticky="w", padx=6)

        tk.Checkbutton(left, text="Issues only", variable=self._issues_only,
                       bg="#f0f0f0", command=self._apply_filter
                       ).grid(row=2, column=0, sticky="w", padx=8, pady=(4,0))

        cat_f = tk.Frame(left, bg="#f0f0f0")
        cat_f.grid(row=3, column=0, sticky="ew", padx=8)
        for key, label in CATEGORIES:
            tk.Radiobutton(cat_f, text=label, variable=self._cat_filter, value=key,
                           bg="#f0f0f0", anchor="w", command=self._apply_filter
                           ).pack(anchor="w")

        tk.Label(left, text="Search (filename / title):", bg="#f0f0f0",
                 font=("",8)).grid(row=4, column=0, sticky="w", padx=8, pady=(6,0))
        tk.Entry(left, textvariable=self._search_var, font=("Courier",8)
                 ).grid(row=5, column=0, sticky="ew", padx=8, pady=(0,4))

        # ── Sort controls ──────────────────────────────────────────────────────
        sort_f = tk.Frame(left, bg="#f0f0f0")
        sort_f.grid(row=6, column=0, sticky="ew", padx=8, pady=(2,0))
        tk.Label(sort_f, text="Sort:", bg="#f0f0f0", font=("",8)
                 ).pack(side="left")
        tk.Radiobutton(sort_f, text="Filename", variable=self._sort_mode,
                       value="filename", bg="#f0f0f0", font=("",8),
                       command=self._apply_filter).pack(side="left", padx=(4,0))
        tk.Radiobutton(sort_f, text="Cat. no.", variable=self._sort_mode,
                       value="catalogue", bg="#f0f0f0", font=("",8),
                       command=self._apply_filter).pack(side="left", padx=(4,0))

        # ── Suspicious-entry switch ────────────────────────────────────────────
        sus_f = tk.Frame(left, bg="#f0f0f0")
        sus_f.grid(row=7, column=0, sticky="ew", padx=8, pady=(0,2))
        tk.Checkbutton(sus_f, text="Suspicious only", variable=self._sus_only,
                       bg="#f0f0f0", font=("",8), fg="#b85000",
                       command=self._apply_filter).pack(side="left")
        self._sus_legend = tk.Label(sus_f, text="", bg="#f0f0f0",
                                    font=("",7), fg="#888")
        self._sus_legend.pack(side="left", padx=(4,0))

        lb_f = tk.Frame(left)
        lb_f.grid(row=8, column=0, sticky="nsew", padx=4, pady=4)
        lb_f.columnconfigure(0, weight=1); lb_f.rowconfigure(0, weight=1)
        sb = tk.Scrollbar(lb_f)
        sb.grid(row=0, column=1, sticky="ns")
        self._listbox = tk.Listbox(lb_f, yscrollcommand=sb.set,
                                    selectmode="single", activestyle="dotbox",
                                    font=("Courier",8))
        self._listbox.grid(row=0, column=0, sticky="nsew")
        sb.config(command=self._listbox.yview)
        self._listbox.bind("<<ListboxSelect>>", self._on_list_select)
        pw.add(left, weight=0)

        # ── Pane 1: Page / column context ────────────────────────────────────
        col_frame = tk.Frame(pw, width=420, bg="#111")
        col_frame.columnconfigure(0, weight=1)
        col_frame.rowconfigure(0, weight=1)

        self._col_canvas = tk.Canvas(col_frame, bg="#111")
        self._col_canvas.grid(row=0, column=0, sticky="nsew")
        self._col_vsb = tk.Scrollbar(col_frame, orient="vertical",
                                      command=self._col_canvas.yview)
        self._col_vsb.grid(row=0, column=1, sticky="ns")
        self._col_hsb = tk.Scrollbar(col_frame, orient="horizontal",
                                      command=self._col_canvas.xview)
        self._col_hsb.grid(row=1, column=0, sticky="ew")
        self._col_canvas.configure(yscrollcommand=self._col_vsb.set,
                                    xscrollcommand=self._col_hsb.set)
        self._col_canvas.bind("<MouseWheel>",        self._col_wheel)
        self._col_canvas.bind("<Control-MouseWheel>", self._col_zoom_wheel)
        self._col_canvas.bind("<Button-1>",          self._col_insert_start)
        self._col_canvas.bind("<B1-Motion>",         self._col_insert_move)
        self._col_canvas.bind("<ButtonRelease-1>",   self._col_insert_release)
        self._col_canvas.bind("<Configure>",         lambda _: self._render_col_context())
        self._col_canvas.bind("<Motion>",            self._col_motion_cursor)

        lbl_frame = tk.Frame(col_frame, bg="#111")
        lbl_frame.grid(row=2, column=0, columnspan=2, sticky="ew")
        tk.Label(lbl_frame, text="Page context  (Ctrl+wheel = zoom)",
                 bg="#111", fg="#666", font=("",8)).pack(side="left", padx=4)
        tk.Button(lbl_frame, text="Reset zoom", font=("",7),
                  command=self._col_zoom_reset, padx=3, pady=0).pack(side="right", padx=4)
        pw.add(col_frame, weight=1)

        # ── Pane 2: Entry crop canvas ─────────────────────────────────────────
        centre = tk.Frame(pw, width=600)
        centre.columnconfigure(0, weight=1); centre.rowconfigure(0, weight=1)
        self._canvas = tk.Canvas(centre, bg="#2a2a2a", cursor="crosshair")
        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._canvas.bind("<MouseWheel>",      self._on_wheel)
        self._canvas.bind("<Button-3>",        self._pan_start)
        self._canvas.bind("<B3-Motion>",       self._pan_move)
        self._canvas.bind("<Double-Button-1>", self._zoom_fit)
        self._canvas.bind("<Motion>",          self._canvas_motion)
        self._canvas.bind("<Configure>",       lambda _: self._render_canvas())
        pw.add(centre, weight=2)

        # ── Bottom bar ────────────────────────────────────────────────────────
        bot = tk.Frame(self, bg="#e8e8e8", relief="groove", bd=1)
        bot.grid(row=1, column=0, sticky="ew", padx=4, pady=(0,4))
        bot.columnconfigure(1, weight=1)

        nav = tk.Frame(bot, bg="#e8e8e8")
        nav.grid(row=0, column=0, sticky="w", padx=4, pady=3)
        tk.Button(nav, text="◄ Prev", command=self._prev,
                  padx=6, pady=2).pack(side="left", padx=2)
        tk.Button(nav, text="Next ►", command=self._next,
                  padx=6, pady=2).pack(side="left", padx=2)

        self._status_var = tk.StringVar(value="Select an entry from the list")
        tk.Label(bot, textvariable=self._status_var, anchor="w",
                 fg="#333", font=("",9), bg="#e8e8e8"
                 ).grid(row=0, column=1, sticky="ew", padx=8)

        af = tk.Frame(bot, bg="#e8e8e8")
        af.grid(row=0, column=2, sticky="e", padx=4, pady=3)

        tk.Label(af, text="Model:", bg="#e8e8e8", font=("",8)).pack(side="left", padx=(0,2))
        self._model_var = tk.StringVar(value=self.model)
        combo = ttk.Combobox(af, textvariable=self._model_var, width=10,
                             values=["arc:nexus","arc:lite","arc:nano"], state="readonly")
        combo.pack(side="left", padx=(0,6))
        combo.bind("<<ComboboxSelected>>",
                   lambda _: setattr(self, "model", self._model_var.get()))

        tk.Label(af, text="Max tokens:", bg="#e8e8e8", font=("",8)).pack(side="left", padx=(0,2))
        self._max_tokens_var = tk.IntVar(value=8192)
        ttk.Spinbox(af, from_=1024, to=65536, increment=1024,
                    textvariable=self._max_tokens_var, width=6, font=("",8)
                    ).pack(side="left", padx=(0,10))

        # Batch reparse button — visually separated from the per-entry action buttons
        tk.Button(af, text="⟳ Reparse All Failed",
                  command=self._do_reparse_all_failed,
                  bg="#1a5f8a", fg="white", padx=7, pady=2,
                  font=("", 8, "bold")
                  ).pack(side="left", padx=(0, 8))
        tk.Frame(af, width=1, bg="#aaa").pack(side="left", fill="y",
                                              padx=(0, 8), pady=2)

        def _b(text, cmd, bg):
            return tk.Button(af, text=text, command=cmd, bg=bg, fg="white", padx=7, pady=2)

        self._btn_reparse     = _b("Re-parse",        self._do_reparse,           "#4a90d9")
        self._btn_reparse_add = _b("Re-parse (add.)", self._do_reparse_addendum,  "#1a6a9a")
        self._btn_split       = _b("Split",            self._enter_split_mode,     "#777777")
        self._btn_merge       = _b("Merge ↓",          self._do_merge,             "#777777")
        self._btn_stitch      = _b("Stitch →",         self._do_stitch,            "#7755bb")
        self._btn_unstitch    = _b("Unstitch",         self._do_unstitch,          "#7755bb")
        self._btn_accept      = _b("✓ Accept",         self._do_accept,            "#5a9e5a")
        self._btn_skip        = _b("⊘ Skip",           self._do_skip,              "#b05050")
        self._btn_delete      = _b("✕ Delete",        self._do_delete,         "#6a1010")
        self._btn_confirm     = _b("Confirm Split",   self._confirm_split,     "#d06000")
        self._btn_cancel      = _b("Cancel",          self._exit_split_mode,   "#555555")
        self._btn_insert      = _b("+ Insert",        self._enter_insert_mode, "#447755")
        self._btn_adjust      = _b("✎ Bounds",        self._enter_adjust_mode, "#7755aa")
        self._btn_ins_confirm = _b("Confirm Insert",  self._confirm_insert,    "#225533")
        self._btn_ins_cancel  = _b("Cancel",          self._exit_insert_mode,  "#555555")
        self._btn_adj_confirm = _b("Confirm Bounds",  self._confirm_adjust,    "#553388")
        self._btn_adj_cancel  = _b("Cancel",          self._exit_adjust_mode,  "#555555")

        self._normal_btns = [self._btn_reparse, self._btn_reparse_add,
                             self._btn_split,   self._btn_merge,
                             self._btn_stitch,  self._btn_unstitch, self._btn_accept,
                             self._btn_skip,    self._btn_delete, self._btn_insert,
                             self._btn_adjust]
        self._split_btns  = [self._btn_confirm,     self._btn_cancel]
        self._insert_btns = [self._btn_ins_confirm, self._btn_ins_cancel]
        self._adjust_btns = [self._btn_adj_confirm, self._btn_adj_cancel]
        self._show_normal_buttons()

        # ── Pane 3: Parsed data (editable form) ───────────────────────────────
        right = tk.Frame(pw, width=360, bg="#fafafa")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        # Publication selector (hidden when single pub)
        self._pub_bar = tk.Frame(right, bg="#e8e4f0")
        self._pub_bar.grid(row=0, column=0, sticky="ew", padx=2, pady=(4,0))
        tk.Label(self._pub_bar, text="Publication:", bg="#e8e4f0",
                 font=("",9,"bold")).pack(side="left", padx=4)
        self._pub_prev_btn = tk.Button(self._pub_bar, text="◄", command=self._pub_prev,
                                        padx=4, pady=1)
        self._pub_prev_btn.pack(side="left")
        self._pub_lbl_var = tk.StringVar(value="1 / 1")
        tk.Label(self._pub_bar, textvariable=self._pub_lbl_var,
                 bg="#e8e4f0", font=("",9)).pack(side="left", padx=4)
        self._pub_next_btn = tk.Button(self._pub_bar, text="►", command=self._pub_next,
                                        padx=4, pady=1)
        self._pub_next_btn.pack(side="left")
        self._pub_bar.grid_remove()   # hidden until N > 1

        # Scrollable form
        form_outer = tk.Frame(right, bg="#fafafa")
        form_outer.grid(row=1, column=0, sticky="nsew", padx=2, pady=4)
        form_outer.columnconfigure(0, weight=1)
        form_outer.rowconfigure(0, weight=1)

        form_vsb = tk.Scrollbar(form_outer, orient="vertical")
        form_vsb.grid(row=0, column=1, sticky="ns")
        self._form_canvas = tk.Canvas(form_outer, bg="#fafafa",
                                       yscrollcommand=form_vsb.set, highlightthickness=0)
        self._form_canvas.grid(row=0, column=0, sticky="nsew")
        form_vsb.config(command=self._form_canvas.yview)

        self._form_frame = tk.Frame(self._form_canvas, bg="#fafafa")
        self._form_canvas_win = self._form_canvas.create_window(
            (0, 0), window=self._form_frame, anchor="nw"
        )
        self._form_frame.bind("<Configure>", self._on_form_configure)
        self._form_canvas.bind("<Configure>", self._on_form_canvas_resize)
        self._form_canvas.bind("<MouseWheel>",
                                lambda e: self._form_canvas.yview_scroll(
                                    int(-1 * (e.delta / 120)), "units"))

        self._build_form()

        # Save-edits button + readonly text area
        btn_bar = tk.Frame(right, bg="#fafafa")
        btn_bar.grid(row=2, column=0, sticky="ew", padx=2, pady=(0,2))
        self._save_edits_btn = tk.Button(btn_bar, text="Save field edits",
                                          command=self._save_field_edits,
                                          bg="#4a7ec4", fg="white", padx=8, pady=2,
                                          state="disabled")
        self._save_edits_btn.pack(side="left", padx=4)
        self._edits_lbl = tk.Label(btn_bar, text="", fg="#883300",
                                    font=("",8), bg="#fafafa")
        self._edits_lbl.pack(side="left", padx=4)

        # Read-only area for parse_confidence / parse_notes / raw_ocr
        self._readonly_text = ScrolledText(right, wrap="word", font=("Courier",8),
                                            state="disabled", bg="#f5f5f5", relief="flat",
                                            height=8)
        self._readonly_text.grid(row=3, column=0, sticky="ew", padx=2, pady=(0,4))
        self._readonly_text.tag_config("lbl",  foreground="#556")
        self._readonly_text.tag_config("val",  foreground="#111")
        self._readonly_text.tag_config("warn", foreground="#b04000", font=("Courier",8,"bold"))

        pw.add(right, weight=0)

    def _build_form(self):
        """Create Entry / Checkbutton widgets for each EDITABLE_FIELDS entry."""
        f = self._form_frame
        for r, (key, label) in enumerate(EDITABLE_FIELDS):
            tk.Label(f, text=label + ":", bg="#fafafa", font=("",8,"bold"),
                     anchor="e", width=14).grid(row=r, column=0, sticky="e",
                                                padx=(4,2), pady=2)
            if key in BOOL_FIELDS:
                var = tk.BooleanVar(value=False)
                w   = tk.Checkbutton(f, variable=var, bg="#fafafa")
                w.grid(row=r, column=1, sticky="w", padx=(0,4), pady=2)
            else:
                var = tk.StringVar(value="")
                w   = tk.Entry(f, textvariable=var, font=("Courier",8), width=28)
                w.grid(row=r, column=1, sticky="ew", padx=(0,4), pady=2)
                f.columnconfigure(1, weight=1)
            self._field_vars[key]    = var
            self._field_widgets[key] = w
            var.trace_add("write", lambda *_, k=key: self._on_field_change(k))

    def _on_form_configure(self, _e):
        self._form_canvas.configure(scrollregion=self._form_canvas.bbox("all"))

    def _on_form_canvas_resize(self, e):
        self._form_canvas.itemconfig(self._form_canvas_win, width=e.width)

    # ── Button state helpers ────────────────────────────────────────────────────

    def _show_normal_buttons(self):
        for b in self._split_btns + self._insert_btns + self._adjust_btns:
            b.pack_forget()
        for b in self._normal_btns:
            b.pack(side="left", padx=2)

    def _show_split_buttons(self):
        for b in self._normal_btns + self._insert_btns + self._adjust_btns:
            b.pack_forget()
        for b in self._split_btns:
            b.pack(side="left", padx=2)

    def _show_insert_buttons(self):
        for b in self._normal_btns + self._split_btns + self._adjust_btns:
            b.pack_forget()
        for b in self._insert_btns:
            b.pack(side="left", padx=2)

    def _show_adjust_buttons(self):
        for b in self._normal_btns + self._split_btns + self._insert_btns:
            b.pack_forget()
        for b in self._adjust_btns:
            b.pack(side="left", padx=2)

    def _set_buttons(self, state: str):
        for b in (self._normal_btns + self._split_btns +
                  self._insert_btns + self._adjust_btns):
            b.config(state=state)

    # ── Volume / path helpers ──────────────────────────────────────────────────

    def _edir_for(self, vol: int) -> Path:
        return ROOT / "output" / str(vol) / "entries"

    def _corrected_csv_for(self, vol: int) -> Path:
        return ROOT / "output" / f"parsed_corrected_vol{vol}.csv"

    def _ocr_csv_for(self, vol: int) -> Path:
        return ROOT / "output" / f"ocr_vol{vol}.csv"

    def _col_dir_for(self, vol: int) -> Path:
        return ROOT / "output" / str(vol) / "columns"

    def _entry_vol(self, entry: Optional[dict] = None) -> int:
        """Return the volume number for the given entry (or current entry).

        Entry dicts have different shapes depending on their source:
          • Stub rows (from _merge_unparsed_from_ocr): top-level "vol" key.
          • CSV-loaded rows (from read_corrected_csv): volume is in rows[0]["volume"].
        We check both locations and both spellings ("vol" / "volume").
        """
        e = entry if entry is not None else self.current_entry
        if e:
            # 1. Top-level keys (stub entries carry "vol")
            for key in ("vol", "volume"):
                v = e.get(key)
                if v is not None and str(v).strip() not in ("", "nan", "NaN", "None"):
                    try:
                        return int(float(v))
                    except (ValueError, TypeError):
                        pass
            # 2. First row dict (entries loaded from the corrected CSV carry "volume")
            rows = e.get("rows", [])
            if rows:
                for key in ("vol", "volume"):
                    v = rows[0].get(key)
                    if v is not None and str(v).strip() not in ("", "nan", "NaN", "None"):
                        try:
                            return int(float(v))
                        except (ValueError, TypeError):
                            pass
        return self.vol

    def _entry_has_active_link(self, entry: Optional[dict] = None) -> "tuple[bool, str]":
        """Return (has_link, description) if the entry has an active addendum link.

        Checks the first row of the entry dict for merge_status == 'linked'.
        Returns (True, human-readable description) so callers can show a warning.
        """
        e = entry if entry is not None else self.current_entry
        if e is None:
            return False, ""
        rows = e.get("rows", [])
        if not rows:
            return False, ""
        row      = rows[0]
        merge_st = str(row.get("merge_status", "")).strip()
        if merge_st != "linked":
            return False, ""
        is_add = str(row.get("is_addendum", "")).lower() in ("true", "1", "yes")
        if is_add:
            add_id = str(row.get("addendum_for_id", "")).strip()
            return True, f"addendum linked to catalogue ID {add_id!r}"
        else:
            add_img = str(row.get("addendum_entry_img", "")).strip()
            add_vol = str(row.get("addendum_entry_vol", "")).strip()
            vol_str = f" (vol {add_vol})" if add_vol and add_vol not in ("", "nan") else ""
            return True, f"primary linked to addendum {add_img!r}{vol_str}"

    @property
    def _active_edir(self) -> Path:
        return self._edir_for(self._entry_vol())

    @property
    def _active_corrected_csv(self) -> Path:
        return self._corrected_csv_for(self._entry_vol())

    @property
    def _active_ocr_csv(self) -> Path:
        return self._ocr_csv_for(self._entry_vol())

    @property
    def _active_col_dir(self) -> Path:
        return self._col_dir_for(self._entry_vol())

    def _vol_for_col_stem(self, col_stem: str) -> int:
        """Best-effort: look up which volume a col_stem belongs to via merged OCR df."""
        if self._ocr_df is not None and "col_stem" in self._ocr_df.columns:
            rows = self._ocr_df[self._ocr_df["col_stem"] == col_stem]
            if not rows.empty:
                col = "volume" if "volume" in rows.columns else ("vol" if "vol" in rows.columns else None)
                if col:
                    try:
                        return int(rows.iloc[0][col])
                    except (ValueError, TypeError):
                        pass
        return self.vol

    # ── Data loading ─────────────────────────────────────────────────────────

    def _load_data(self):
        if self._multi_vol:
            self._load_all_volumes()
            return
        if not self._source_csv.exists():
            messagebox.showerror("Source not found",
                                 f"Run parse_arc.py --vision first.\n{self._source_csv}",
                                 parent=self.winfo_toplevel())
            return
        if not self._corrected_csv.exists():
            shutil.copy2(self._source_csv, self._corrected_csv)
            log.info("Initialised corrected CSV from source")
        if self._ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._ocr_csv, encoding="utf-8-sig")
        self._stitch_map = load_stitch_map(self.vol)
        self._rebuild_entries()
        self._apply_filter()

    def _load_all_volumes(self) -> None:
        """Merge OCR data and stitch maps from all active volumes."""
        ocr_dfs: list[pd.DataFrame] = []
        self._stitch_map = {}
        for vol in self._active_vols:
            ocr_csv = self._ocr_csv_for(vol)
            if ocr_csv.exists():
                ocr_dfs.append(pd.read_csv(ocr_csv, encoding="utf-8-sig"))
            self._stitch_map.update(load_stitch_map(vol))
        self._ocr_df = pd.concat(ocr_dfs, ignore_index=True) if ocr_dfs else None
        self._rebuild_entries()
        self._apply_filter()

    def _load_all_vols_cmd(self) -> None:
        """Button handler: discover and load all volumes found on disk."""
        found = []
        for v in range(1, 10):
            if self._corrected_csv_for(v).exists() or self._ocr_csv_for(v).exists():
                found.append(v)
        if not found:
            messagebox.showinfo("No volumes found",
                                "No parsed_corrected or ocr CSV files found for any volume.",
                                parent=self.winfo_toplevel())
            return
        self._multi_vol    = True
        self._active_vols  = found
        self._vol_label.config(text=f"Vols {', '.join(str(v) for v in found)}")
        self.current_entry = None
        self._all_entries  = []
        self._issues       = []
        self._filtered     = []
        self._col_pos_cache = {}
        self._load_data()

    def _rebuild_entries(self):
        if self._multi_vol:
            dfs = [read_corrected_csv(self._corrected_csv_for(v))
                   for v in self._active_vols
                   if self._corrected_csv_for(v).exists()]
            if not dfs:
                return
            df = pd.concat(dfs, ignore_index=True)
        else:
            if not self._corrected_csv.exists():
                return
            df = read_corrected_csv(self._corrected_csv)

        # Merge in any entries that exist in ocr_vol{n}.csv (i.e. have a PNG
        # on disk) but are absent from the corrected CSV.  This covers entries
        # whose parse rows were scrubbed or were never parsed.  They appear as
        # "failed" so the user can queue them for re-parse.
        df = self._merge_unparsed_from_ocr(df)

        self._all_entries = self._build_issue_list_local(df)
        self._issues = [e for e in self._all_entries if e["category"] != "ok"]

    def _merge_unparsed_from_ocr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add stub 'failed' rows to df for any entry PNG that exists on disk but
        has no row in the corrected CSV.

        Two sources are checked:
          1. ocr_vol{n}.csv — provides col_stem metadata when available.
          2. The entries directory itself — catches PNGs that were never recorded
             in the OCR CSV (e.g. due to partial pipeline runs or CSV corruption).

        Only files matching the ``*_E_?????.png`` pattern with no suffix after
        the entry number are included (sidecars and review cards are excluded).
        """
        import re as _re
        _ENTRY_RE = _re.compile(r"^.+_E_\d{5}\.png$", _re.IGNORECASE)

        existing_imgs: set[str] = set()
        if "entry_img" in df.columns:
            existing_imgs = set(df["entry_img"].dropna().astype(str))

        # Build a col_stem → metadata lookup from the OCR CSV
        ocr_meta: dict[str, dict] = {}
        if self._ocr_df is not None and not self._ocr_df.empty \
                and "filename" in self._ocr_df.columns:
            for _, ocr_row in self._ocr_df.iterrows():
                fname = str(ocr_row.get("filename", "")).strip()
                if fname and fname not in ("nan", "NaN", ""):
                    ocr_meta[fname] = ocr_row.to_dict()

        # Scan the entries directory for all qualifying PNGs
        stubs = []
        scan_vols = self._active_vols if self._multi_vol else [self.vol]
        for scan_vol in scan_vols:
            scan_edir = self._edir_for(scan_vol)
            if not scan_edir.exists():
                continue
            for p in sorted(scan_edir.iterdir()):
                if not _ENTRY_RE.match(p.name):
                    continue
                img = p.name
                if img in existing_imgs:
                    continue
                meta = ocr_meta.get(img, {})
                col_stem = str(meta.get("col_stem", "")).strip()
                if not col_stem:
                    col_stem = img.rsplit("_E_", 1)[0] if "_E_" in img else ""
                stubs.append({
                    # Use "volume" (not "vol") so the key survives column alignment
                    # to the corrected CSV's column set.
                    "entry_img": img, "col_stem": col_stem, "volume": str(scan_vol),
                    "catalogue_id": str(meta.get("catalogue_id", "")).strip() if meta else "",
                    "title_raw": "", "author_raw": "", "date_raw": "",
                    "parse_confidence": "failed",
                    "parse_notes": "No parse data — needs VLM re-parse",
                    "raw_ocr": "",
                })

        if not stubs:
            return df

        stub_df = pd.DataFrame(stubs)
        if len(df.columns) > 0:
            # Align to df's column set: add missing cols as "", reorder to match df
            for col in df.columns:
                if col not in stub_df.columns:
                    stub_df[col] = ""
            stub_df = stub_df[df.columns]
        merged = pd.concat([df, stub_df], ignore_index=True)
        log.info("_merge_unparsed_from_ocr: added %d stub entries for vol %s",
                 len(stubs), self.vol)
        return merged

    def _build_issue_list_local(self, df: pd.DataFrame) -> list:
        """Local copy of build_issue_list that also retains ok entries.

        In multi-vol mode, uses a composite ``v{vol}:{img}`` group key so that
        identically-named entries from different volumes are kept as separate
        records.  Every entry dict gets a top-level ``"vol"`` field so that
        _entry_vol() can resolve the correct volume without digging into rows.
        """
        from cascade_ops import _CAT_PRIO, _cat_for_row
        groups: dict = {}
        for _, row in df.iterrows():
            img = str(row.get("entry_img", "")).strip()
            if not img or img in ("nan", "NaN", ""):
                continue

            # Resolve volume from the row (both spellings, float-safe)
            vol_num = self.vol
            for key in ("volume", "vol"):
                v = row.get(key)
                if v is not None and str(v).strip() not in ("", "nan", "NaN", "None"):
                    try:
                        vol_num = int(float(v))
                        break
                    except (ValueError, TypeError):
                        pass

            # Use a composite key in multi-vol mode to prevent same-named entries
            # from different volumes being merged into one record.
            group_key = f"v{vol_num}:{img}" if self._multi_vol else img

            cat = _cat_for_row(row.to_dict())
            if group_key not in groups:
                groups[group_key] = {
                    "entry_img": img,
                    "vol":       vol_num,   # always at top level — _entry_vol() reads this first
                    "category":  cat,
                    "rows":      [],
                }
            elif _CAT_PRIO[cat] < _CAT_PRIO[groups[group_key]["category"]]:
                groups[group_key]["category"] = cat
            groups[group_key]["rows"].append(row.to_dict())

        all_entries = sorted(groups.values(), key=lambda x: x["entry_img"])
        return all_entries

    def _reload(self, keep_entry: bool = True):
        cur_img = self.current_entry["entry_img"] if self.current_entry else None
        if self._multi_vol:
            ocr_dfs: list[pd.DataFrame] = []
            self._stitch_map = {}
            for vol in self._active_vols:
                ocsv = self._ocr_csv_for(vol)
                if ocsv.exists():
                    ocr_dfs.append(pd.read_csv(ocsv, encoding="utf-8-sig"))
                self._stitch_map.update(load_stitch_map(vol))
            self._ocr_df = pd.concat(ocr_dfs, ignore_index=True) if ocr_dfs else None
        else:
            if self._ocr_csv.exists():
                self._ocr_df = pd.read_csv(self._ocr_csv, encoding="utf-8-sig")
            self._stitch_map = load_stitch_map(self.vol)
        self._rebuild_entries()
        self._apply_filter()
        if keep_entry and cur_img:
            cur_vol = self._entry_vol(self.current_entry) if self.current_entry else self.vol
            for i, e in enumerate(self._filtered):
                if e["entry_img"] == cur_img and (
                        not self._multi_vol or e.get("vol") == cur_vol):
                    self.current_entry = e
                    self._listbox.selection_clear(0, "end")
                    self._listbox.selection_set(i)
                    self._listbox.see(i)
                    break

    # ── Sort / suspicious helpers ──────────────────────────────────────────────

    @staticmethod
    def _entry_cat_id(entry: dict) -> str:
        """Return the catalogue_id string for an entry (first non-empty row value)."""
        for r in entry.get("rows", []):
            v = str(r.get("catalogue_id", "")).strip()
            if v and v not in ("nan", "NaN", "None", ""):
                return v
        return ""

    @staticmethod
    def _parse_cat_num(cid: str) -> tuple[int, str]:
        """Parse '123A' → (123, 'A');  '' → (999999, '')."""
        import re as _re
        m = _re.match(r"(\d+)([A-Z]?)", cid) if cid else None
        if m:
            return int(m.group(1)), m.group(2)
        return 999999, cid

    def _cat_sort_key(self, entry: dict) -> tuple:
        return self._parse_cat_num(self._entry_cat_id(entry))

    def _compute_suspicious_flags(self, entries: list[dict]) -> dict[str, str]:
        """
        Walk entries in their current display order and flag sequence anomalies.

        Flags (stored as short reason strings):
            no_id        — entry has no catalogue ID and is not a cross-reference
                           or failed/stub entry
            duplicate    — same catalogue ID appears more than once
            out_of_order — catalogue number is lower than the previous entry's
            gap:N        — catalogue number skips N numbers relative to previous
        """
        import re as _re
        result:   dict[str, str] = {}
        seen_ids: dict[str, str] = {}   # cid → first entry_img with that id
        prev_num: Optional[int]  = None

        for entry in entries:
            img  = entry["entry_img"]
            rows = entry.get("rows", [])
            cid  = self._entry_cat_id(entry)

            is_cross = any(
                str(r.get("is_cross_reference", "")).lower() in ("true", "1", "yes")
                for r in rows
            )
            is_failed = entry.get("category") == "failed"

            if not cid:
                # No catalogue ID — suspicious unless it's a cross-ref or unparsed stub
                if not is_cross and not is_failed:
                    result[img] = "no_id"
                continue

            m = _re.match(r"(\d+)([A-Z]?)", cid)
            if not m:
                continue
            num = int(m.group(1))

            # Duplicate check
            if cid in seen_ids:
                result[img] = "duplicate"
                prior = seen_ids[cid]
                if prior not in result:
                    result[prior] = "duplicate"
            else:
                seen_ids[cid] = img

            # Sequence check against last catalogued entry
            if prev_num is not None:
                if num < prev_num:
                    result.setdefault(img, "out_of_order")
                elif num > prev_num + 1:
                    result.setdefault(img, f"gap:{num - prev_num - 1}")

            prev_num = num

        return result

    def _apply_filter(self):
        cat    = self._cat_filter.get()
        search = self._search_var.get().strip().lower()

        # When there's an active search term, search ALL entries (not just issues)
        # so the user can locate any entry by filename or title regardless of the
        # "Issues only" toggle — critical for finding "ok" entries like those in
        # columns that were repaired but not yet re-parsed.
        if search:
            base = self._all_entries
        else:
            base = self._issues if self._issues_only.get() else self._all_entries

        if cat != "all":
            base = [e for e in base if e["category"] == cat]

        if search:
            def _match(e):
                if search in e["entry_img"].lower():
                    return True
                return any(search in str(r.get("title_raw","")).lower() for r in e["rows"])
            base = [e for e in base if _match(e)]

        # Apply sort
        if self._sort_mode.get() == "catalogue":
            base = sorted(base, key=self._cat_sort_key)
        # (filename sort already applied by _build_issue_list_local)

        # Compute suspicious flags on the current sorted, filtered list
        self._suspicious_flags = self._compute_suspicious_flags(base)

        # Suspicious-only filter
        if self._sus_only.get():
            base = [e for e in base if e["entry_img"] in self._suspicious_flags]

        self._filtered = base
        n_all = len(self._all_entries)
        n_iss = len(self._issues)
        n_sus = len(self._suspicious_flags)
        n_sho = len(self._filtered)
        self._count_var.set(f"{n_sho} shown  ({n_iss} issues / {n_sus} suspicious / {n_all} total)")
        # Update the legend next to the suspicious checkbox
        if hasattr(self, "_sus_legend"):
            self._sus_legend.config(text=f"({n_sus})" if n_sus else "")
        self._populate_listbox()

    def _populate_listbox(self):
        cur_img    = self.current_entry["entry_img"] if self.current_entry else None
        cur_vol    = self._entry_vol(self.current_entry) if self.current_entry else None
        cat_mode   = self._sort_mode.get() == "catalogue"
        self._listbox.delete(0, "end")
        resel = -1
        for i, entry in enumerate(self._filtered):
            img    = entry["entry_img"]
            e_vol  = entry.get("vol", self.vol)
            stitch = self._stitch_map.get(img, {})
            stag   = "S" if stitch.get("is_stitched") else " "
            cat    = _TAG.get(entry["category"], "???")
            sus    = self._suspicious_flags.get(img, "")
            # Suspicious indicator: "!" + abbreviated reason in fixed width
            if sus:
                if sus.startswith("gap:"):
                    sus_tag = f"!gap{sus[4:]:>2}"
                elif sus == "out_of_order":
                    sus_tag = "!ord"
                elif sus == "duplicate":
                    sus_tag = "!dup"
                elif sus == "no_id":
                    sus_tag = "! id"
                else:
                    sus_tag = "!   "
            else:
                sus_tag = "    "

            # In multi-vol mode prefix with volume number so same-named entries
            # from different volumes are visually distinct in the list.
            if self._multi_vol:
                short_img = f"v{e_vol}:{img[-16:]}"
            else:
                short_img = img[-20:]

            if cat_mode:
                cid    = self._entry_cat_id(entry)
                detail = f"{cid:<7}" if cid else "  —    "
            else:
                title  = next(
                    (str(r.get("title_raw","")) for r in entry["rows"]
                     if str(r.get("title_raw","")).strip() not in ("","nan","NaN")), "—")
                detail = title[:20]

            label = f"[{cat}{stag}]{sus_tag} {short_img}  {detail}"
            self._listbox.insert("end", label)

            if sus:
                self._listbox.itemconfig(i, fg="#b85000")   # amber for suspicious
            elif entry["category"] == "unlinked_add":
                self._listbox.itemconfig(i, fg="#9933cc")   # purple for unlinked addenda
            if img == cur_img and (not self._multi_vol or e_vol == cur_vol):
                resel = i
        if resel >= 0:
            self._listbox.selection_set(resel)
            self._listbox.see(resel)

    # ── Entry selection ────────────────────────────────────────────────────────

    def _on_list_select(self, _=None):
        sel = self._listbox.curselection()
        if sel and int(sel[0]) < len(self._filtered):
            self._load_entry(self._filtered[int(sel[0])])

    def _load_entry(self, entry: dict):
        self._exit_split_mode(render=False)
        self.current_entry = entry
        self._pub_idx = 0
        path = self._edir_for(self._entry_vol(entry)) / entry["entry_img"]
        if path.exists():
            self._pil_img = Image.open(path)
            self._zoom = 1.0; self._pan_x = self._pan_y = 0.0
            self.after(30, self._zoom_fit)
        else:
            self._pil_img = None
            self._canvas.delete("all")
        self._render_data(entry["rows"])
        self._show_normal_buttons()
        self._set_buttons("normal")
        # Unstitch is only meaningful for stitched entries
        stitch = self._stitch_map.get(entry["entry_img"], {})
        self._btn_unstitch.config(
            state="normal" if stitch.get("is_stitched") else "disabled"
        )
        self._update_status(entry)
        self.after(50, self._render_col_context)

    def _update_status(self, entry: dict):
        stitch = self._stitch_map.get(entry["entry_img"], {})
        stag   = "  [STITCHED]" if stitch.get("is_stitched") else ""
        n      = len(entry["rows"])
        sus    = self._suspicious_flags.get(entry["entry_img"], "")
        sus_str = f"  ⚠ {sus}" if sus else ""
        self._status_var.set(
            f"{entry['entry_img']}  [{entry['category']}]{stag}{sus_str}"
            f"  ({n} pub row{'s' if n != 1 else ''})"
        )

    # ── Column context canvas ─────────────────────────────────────────────────

    def _page_path_for_col(self, col_stem: str,
                           vol: Optional[int] = None) -> Optional[Path]:
        parts = col_stem.rsplit("_", 1)
        if len(parts) != 2:
            return None
        v = vol if vol is not None else self._vol_for_col_stem(col_stem)
        page_path = ROOT / "output" / str(v) / "pages" / f"{parts[0]}.png"
        return page_path if page_path.exists() else None

    def _col_pos_on_page(self, page_arr: np.ndarray, col_stem: str,
                         vol: Optional[int] = None) -> tuple[int, int]:
        """
        Find (x, y) position of the column PNG within the page image.
        Uses cv2.matchTemplate on the top portion of the column (faster and
        avoids blank areas at the bottom).  Result is cached per (col_stem, vol)
        so that identically-named stems from different volumes are kept separate.
        Falls back to x-only MAE search when template match score < 0.5.
        """
        v = vol if vol is not None else self._vol_for_col_stem(col_stem)
        cache_key = (col_stem, v)
        if cache_key in self._col_pos_cache:
            return self._col_pos_cache[cache_key]

        col_path = self._col_dir_for(v) / f"{col_stem}.png"
        if not col_path.exists():
            return (0, 0)

        col_pil = Image.open(col_path).convert("L")
        col_arr = np.array(col_pil, dtype=np.uint8)

        page_g = cv2.cvtColor(page_arr, cv2.COLOR_RGB2GRAY) \
            if page_arr.ndim == 3 else page_arr.astype(np.uint8)

        ch, cw = col_arr.shape
        ph, pw = page_g.shape
        if cw > pw or ch > ph:
            self._col_pos_cache[cache_key] = (0, 0)
            return (0, 0)

        # Use top band of column (first ~200 px or 25%, whichever is smaller)
        band_h  = min(ch, max(50, ch // 4))
        template = col_arr[:band_h, :].astype(np.float32)
        haystack = page_g.astype(np.float32)

        try:
            res = cv2.matchTemplate(haystack, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score >= 0.5:
                x, y = int(loc[0]), int(loc[1])
                self._col_pos_cache[cache_key] = (x, y)
                log.info("col_pos_on_page: %s (vol %d) → x=%d y=%d (score=%.2f)",
                         col_stem, v, x, y, score)
                return (x, y)
        except Exception as exc:
            log.warning("matchTemplate failed for %s: %s", col_stem, exc)

        # Fallback: row-wise MAE for x only (original algorithm), y=0
        n_cands = pw - cw + 1
        row_var  = np.std(col_arr, axis=1)
        content  = np.where(row_var > 15)[0]
        xs = []
        if len(content) > 0:
            idx = np.linspace(0, len(content) - 1, min(7, len(content)), dtype=int)
            for r in content[idx]:
                if r >= ph:
                    continue
                col_row  = col_arr[r, :].astype(np.float32)
                page_row = page_g[r, :].astype(np.float32)
                errors   = np.array([np.mean(np.abs(page_row[x:x+cw] - col_row))
                                     for x in range(n_cands)])
                best = int(np.argmin(errors))
                se   = np.sort(errors)
                if len(se) > 1 and se[0] < se[1] * 0.8:
                    xs.append(best)
        x_result = int(np.median(xs)) if xs else 0
        self._col_pos_cache[cache_key] = (x_result, 0)
        return (x_result, 0)

    def _render_col_context(self):
        if self.current_entry is None:
            self._col_canvas.delete("all")
            return

        entry_img  = self.current_entry["entry_img"]
        col_stem   = col_stem_from_img(entry_img)
        cur_vol    = self._entry_vol()   # ← always from the current entry, not col_stem lookup

        page_path = self._page_path_for_col(col_stem, vol=cur_vol)
        col_path  = self._col_dir_for(cur_vol) / f"{col_stem}.png"

        if page_path is not None and col_path.exists():
            page_img  = Image.open(page_path)
            page_arr  = np.array(page_img)
            col_x0, col_y0 = self._col_pos_on_page(page_arr, col_stem, vol=cur_vol)
            self._col_y_offset = col_y0
            col_w    = Image.open(col_path).width
            x1 = max(0, col_x0)
            x2 = min(page_img.width, col_x0 + col_w)
            strip = page_img.crop((x1, 0, x2, page_img.height))
        elif col_path.exists():
            strip = Image.open(col_path)
            self._col_y_offset = 0
        else:
            cw = self._col_canvas.winfo_width() or 200
            ch = self._col_canvas.winfo_height() or 300
            self._col_canvas.delete("all")
            self._col_canvas.create_text(cw//2, ch//2,
                                          text="Page / column\nimage not found",
                                          fill="#666", justify="center", font=("",9))
            return

        strip_w, strip_h = strip.size
        cw         = max(self._col_canvas.winfo_width(), 220)
        base_scale = cw / strip_w
        scale      = base_scale * self._col_zoom
        disp_w     = int(strip_w * scale)
        disp_h     = int(strip_h * scale)
        pil_disp   = strip.resize((disp_w, disp_h), Image.LANCZOS)
        self._col_scale  = scale
        self._col_disp_h = disp_h

        draw = ImageDraw.Draw(pil_disp)
        dx1, dx2 = 0, disp_w - 1
        cur_centre_y = disp_h // 2
        col_y0 = self._col_y_offset

        if self._ocr_df is not None:
            col_rows = self._ocr_rows_for_col(col_stem, cur_vol)

            for _, row in col_rows.iterrows():
                try:
                    # y1/y2 in OCR CSV are column-relative; add col_y0 to get page-strip coords
                    ey1 = int((float(row["y1"]) + col_y0) * scale)
                    ey2 = int((float(row["y2"]) + col_y0) * scale)
                    is_cur = str(row.get("filename", "")) == entry_img
                    if is_cur:
                        draw.rectangle([dx1, ey1, dx2, ey2], outline="#ff4444", width=3)
                        cur_centre_y = (ey1 + ey2) // 2
                    else:
                        draw.rectangle([dx1, ey1, dx2, ey2], outline="#4488ff", width=1)
                except Exception:
                    pass

        self._tk_col_ctx = ImageTk.PhotoImage(pil_disp)
        self._col_canvas.delete("all")
        self._col_canvas.create_image(0, 0, anchor="nw", image=self._tk_col_ctx)
        self._col_canvas.configure(scrollregion=(0, 0, disp_w, disp_h))

        if self._adjust_mode:
            self.after(10, self._draw_adjust_handles)

        ch_vis = self._col_canvas.winfo_height() or 600
        target = max(0.0, (cur_centre_y - ch_vis // 2) / max(disp_h, 1))
        self._col_canvas.yview_moveto(target)

    def _col_wheel(self, e):
        self._col_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

    def _col_zoom_wheel(self, e):
        factor = 1.15 if e.delta > 0 else 1 / 1.15
        self._col_zoom = max(0.1, min(8.0, self._col_zoom * factor))
        self._render_col_context()

    def _col_zoom_reset(self):
        self._col_zoom = 1.0
        self._render_col_context()

    # ── Entry crop canvas ──────────────────────────────────────────────────────

    def _render_canvas(self):
        if self._pil_img is None:
            return
        cw = self._canvas.winfo_width(); ch = self._canvas.winfo_height()
        if cw < 4 or ch < 4:
            return
        iw, ih = self._pil_img.size
        dw = max(1, int(iw * self._zoom)); dh = max(1, int(ih * self._zoom))
        self._pan_x = max(min(self._pan_x, cw/2), cw/2 - dw)
        self._pan_y = max(min(self._pan_y, ch/2), ch/2 - dh)
        resized = self._pil_img.resize((dw, dh), Image.LANCZOS)

        if self._split_mode and self._split_frac is not None:
            draw   = ImageDraw.Draw(resized)
            line_y = int(dh * self._split_frac)
            draw.line([(0, line_y), (dw-1, line_y)], fill=SPLIT_COLOUR, width=3)
            draw.text((4, max(0, line_y-14)), "↕ split here", fill=SPLIT_COLOUR)
            if self.current_entry:
                s = self._stitch_map.get(self.current_entry["entry_img"], {})
                if s.get("is_stitched"):
                    y1, y2     = s.get("y1",0), s.get("y2",0)
                    y1_2, y2_2 = s.get("y1_2",0), s.get("y2_2",0)
                    total = (y2-y1) + (y2_2-y1_2)
                    if total > 0:
                        bf = (y2-y1) / total
                        sy = int(dh * bf)
                        draw.line([(0,sy),(dw-1,sy)], fill=STITCH_COLOUR, width=2)
                        draw.text((4, max(0,sy-14)),
                                  f"↔ col boundary ≈{bf:.0%}", fill=STITCH_COLOUR)

        self._tk_img = ImageTk.PhotoImage(resized)
        self._canvas.delete("all")
        self._canvas.create_image(int(cw/2+self._pan_x), int(ch/2+self._pan_y),
                                   anchor="center", image=self._tk_img)

    def _zoom_fit(self, _=None):
        if self._pil_img is None:
            return
        cw = self._canvas.winfo_width() or 500
        ch = self._canvas.winfo_height() or 700
        iw, ih = self._pil_img.size
        self._zoom = min(cw/iw, ch/ih, MAX_ZOOM)
        self._pan_x = self._pan_y = 0.0
        self._render_canvas()

    def _on_wheel(self, e):
        self._zoom = max(MIN_ZOOM, min(MAX_ZOOM,
                         self._zoom * (1.1 if e.delta > 0 else 1/1.1)))
        self._render_canvas()

    def _pan_start(self, e):
        self._drag = (e.x, e.y, self._pan_x, self._pan_y)

    def _pan_move(self, e):
        if not self._drag:
            return
        sx, sy, px0, py0 = self._drag
        self._pan_x = px0 + e.x - sx
        self._pan_y = py0 + e.y - sy
        self._render_canvas()

    def _canvas_motion(self, e):
        if not self._split_mode or self._pil_img is None:
            return
        _, ih = self._pil_img.size
        dh = ih * self._zoom; ch = self._canvas.winfo_height()
        img_top = ch/2 + self._pan_y - dh/2
        self._split_frac = max(0.02, min(0.98, (e.y - img_top) / dh))
        self._render_canvas()

    # ── Editable form ──────────────────────────────────────────────────────────

    def _render_data(self, rows: list[dict]):
        """Populate the editable form and the read-only text area."""
        n = len(rows)
        if n > 1:
            self._pub_bar.grid()
            self._pub_lbl_var.set(f"{self._pub_idx + 1} / {n}")
            self._pub_prev_btn.config(state="normal" if self._pub_idx > 0 else "disabled")
            self._pub_next_btn.config(state="normal" if self._pub_idx < n - 1 else "disabled")
        else:
            self._pub_bar.grid_remove()
            self._pub_idx = 0

        row = rows[self._pub_idx] if self._pub_idx < n else (rows[0] if rows else {})
        self._fill_form(row)
        self._render_readonly(rows, row)
        self._field_modified.clear()
        self._save_edits_btn.config(state="disabled")
        self._edits_lbl.config(text="")

    def _fill_form(self, row: dict):
        """Write row values into the editable field widgets (suppresses traces)."""
        self._updating_form = True
        try:
            for key, _ in EDITABLE_FIELDS:
                var = self._field_vars.get(key)
                if var is None:
                    continue
                val = row.get(key, "")
                if key in BOOL_FIELDS:
                    var.set(bool(val) if not isinstance(val, str)
                            else val.lower() in ("true", "1", "yes"))
                else:
                    var.set("" if val in (None, "nan", "NaN", "None") else str(val))
        finally:
            self._updating_form = False

    def _on_field_change(self, key: str):
        if self._updating_form:
            return
        self._field_modified.add(key)
        if self._field_modified:
            self._save_edits_btn.config(state="normal")
            self._edits_lbl.config(text=f"Unsaved: {', '.join(sorted(self._field_modified))}")

    def _render_readonly(self, rows: list[dict], current_row: dict):
        t = self._readonly_text
        t.config(state="normal"); t.delete("1.0", "end")
        for key, label in READONLY_FIELDS:
            val = str(current_row.get(key, "")).strip()
            if val in ("", "nan", "NaN", "None", "False", "false"):
                continue
            t.insert("end", f"{label}: ", "lbl")
            t.insert("end", f"{val}\n",   "val")
        if self.current_entry:
            s = self._stitch_map.get(self.current_entry["entry_img"], {})
            if s.get("is_stitched"):
                t.insert("end", f"⚡ STITCHED — spans {s.get('col_stem_2','?')}\n", "warn")
        t.config(state="disabled")

    def _pub_prev(self):
        if not self.current_entry or self._pub_idx <= 0:
            return
        self._pub_idx -= 1
        self._render_data(self.current_entry["rows"])

    def _pub_next(self):
        if not self.current_entry:
            return
        n = len(self.current_entry["rows"])
        if self._pub_idx >= n - 1:
            return
        self._pub_idx += 1
        self._render_data(self.current_entry["rows"])

    def _save_field_edits(self):
        if not self.current_entry or not self._field_modified:
            return
        entry_img = self.current_entry["entry_img"]
        modified  = sorted(self._field_modified)

        df   = pd.read_csv(self._active_corrected_csv, encoding="utf-8-sig", dtype=str)
        rows = self.current_entry["rows"]
        n    = len(rows)

        for col_key, _ in EDITABLE_FIELDS:
            if col_key not in modified:
                continue
            var = self._field_vars.get(col_key)
            if var is None:
                continue
            new_val = str(var.get())

            # Update matching publication row in the CSV
            if n > 1:
                # Update only the currently displayed publication_index row
                pub_idx_str = str(self._pub_idx)
                mask = (df["entry_img"] == entry_img) & \
                       (df.get("publication_index", pd.Series(dtype=str)) == pub_idx_str)
                if not mask.any():
                    mask = df["entry_img"] == entry_img
            else:
                mask = df["entry_img"] == entry_img

            if col_key in df.columns:
                df.loc[mask, col_key] = new_val

        # Append manual-edit note to parse_notes
        note_suffix = f" [Manual edit: {', '.join(modified)}]"
        if "parse_notes" in df.columns:
            mask_all = df["entry_img"] == entry_img
            df.loc[mask_all, "parse_notes"] = (
                df.loc[mask_all, "parse_notes"].fillna("").astype(str) + note_suffix
            ).str.strip()

        # Atomic write
        tmp = self._active_corrected_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(self._active_corrected_csv)

        # Record in DB
        corr_id = record_correction(self.vol, entry_img, "parse_manual_edit",
                                    {"fields": modified, "pub_idx": self._pub_idx})
        mark_applied(corr_id)

        self._field_modified.clear()
        self._save_edits_btn.config(state="disabled")
        self._edits_lbl.config(text=f"Saved: {', '.join(modified)}")
        self._reload()

    # ── Split ──────────────────────────────────────────────────────────────────

    def _enter_split_mode(self):
        if self._pil_img is None or self._working:
            return
        self._split_mode = True; self._split_frac = 0.5
        self._show_split_buttons(); self._set_buttons("normal")
        self._status_var.set("Move cursor over entry image to set split line → Confirm Split")
        self._render_canvas()

    def _exit_split_mode(self, render=True):
        self._split_mode = False; self._split_frac = None
        self._show_normal_buttons()
        if self.current_entry:
            self._update_status(self.current_entry)
        if render:
            self._render_canvas()

    def _confirm_split(self):
        frac  = self._split_frac
        entry = self.current_entry
        if frac is None or frac <= 0.05 or frac >= 0.95 or entry is None:
            messagebox.showwarning("Invalid split", "Move the line away from the edge.",
                                   parent=self.winfo_toplevel())
            return
        has_link, link_desc = self._entry_has_active_link(entry)
        if has_link:
            if not messagebox.askyesno(
                "Warning: active addendum link",
                f"This entry is a {link_desc}.\n\n"
                "Splitting re-parses both halves — the addendum link on the "
                "original entry will NOT be automatically transferred.\n\n"
                "Proceed with split?",
                parent=self.winfo_toplevel(),
            ):
                self._exit_split_mode()
                return
        self._exit_split_mode(render=False)
        self._begin_work(f"Splitting at {frac:.0%}…")
        threading.Thread(target=self._split_worker,
                         args=(entry, frac), daemon=True).start()

    def _split_worker(self, entry: dict, frac: float):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_split",
                                         {"entry_img": entry_img, "y_frac": frac})
            new_rows = cascade_split(self._active_edir, self._active_ocr_csv, self._active_corrected_csv,
                                     entry_img, frac, self.vol, self.model)
            mark_applied(corr_id)
            self.after(0, self._on_done, "Split complete", entry, new_rows)
        except Exception as exc:
            log.exception("Split failed")
            self.after(0, self._on_error, str(exc))

    # ── Re-parse ───────────────────────────────────────────────────────────────

    def _do_reparse(self):
        if self.current_entry is None or self._working:
            return
        entry = self.current_entry
        self._begin_work("Re-parsing…")
        threading.Thread(target=self._reparse_worker, args=(entry,), daemon=True).start()

    def _reparse_worker(self, entry: dict):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_reparse",
                                         {"entry_img": entry_img})
            new_rows = reparse_image(self._active_edir / entry_img, self.model, self.vol,
                                     max_tokens=self._max_tokens_var.get())
            update_corrected_csv(self._active_corrected_csv, {entry_img}, new_rows)
            mark_applied(corr_id)
            self.after(0, self._on_done, "Re-parsed", entry, new_rows)
        except Exception as exc:
            log.exception("Re-parse failed")
            self.after(0, self._on_error, str(exc))

    def _do_reparse_addendum(self):
        """Re-parse current entry using the addendum-focused VLM prompt."""
        if self.current_entry is None or self._working:
            return
        entry = self.current_entry
        # Optional: ask the reviewer for a catalogue-number hint to help the VLM
        hint = ""
        try:
            from tkinter.simpledialog import askstring
            hint = askstring(
                "Addendum hint (optional)",
                "Enter the catalogue number(s) this addendum relates to\n"
                "(leave blank to let the VLM decide):",
                parent=self.winfo_toplevel(),
            ) or ""
        except Exception:
            pass
        self._begin_work("Re-parsing as addendum…")
        threading.Thread(target=self._reparse_addendum_worker,
                         args=(entry, hint), daemon=True).start()

    def _reparse_addendum_worker(self, entry: dict, hint: str):
        entry_img = entry["entry_img"]
        v         = self._entry_vol(entry)
        try:
            corr_id  = record_correction(v, entry_img, "parse_reparse_addendum",
                                         {"entry_img": entry_img, "hint": hint})
            new_rows = reparse_image_addendum(
                self._active_edir / entry_img, self.model, v,
                max_tokens=self._max_tokens_var.get(), hint=hint,
            )
            update_corrected_csv(self._active_corrected_csv, {entry_img}, new_rows)
            mark_applied(corr_id)

            # ── Link step ──────────────────────────────────────────────────────
            # Extract addendum_for_id from the parse result, then try to find
            # the primary entry across all volume corrected CSVs.
            addendum_for_id = ""
            for r in new_rows:
                aid = str(r.get("addendum_for_id", "")).strip()
                if aid and aid not in ("nan", "NaN", "None", ""):
                    addendum_for_id = aid
                    break

            link_status = ""
            if addendum_for_id:
                all_csvs = {
                    vv: self._corrected_csv_for(vv)
                    for vv in range(1, 10)
                    if self._corrected_csv_for(vv).exists()
                }
                ok, link_msg = link_addendum(
                    entry_img, addendum_for_id,
                    self._active_corrected_csv, all_csvs,
                    addendum_vol=v,
                )
                link_status = f"  ({'✓ ' if ok else '✗ '}{link_msg})"
            else:
                # VLM found no reference ID — mark as link_failed so it shows
                # as an unlinked addendum issue in the list
                from cascade_ops import _update_csv_field
                _update_csv_field(self._active_corrected_csv,
                                  entry_img, "merge_status", "link_failed")
                link_status = "  (✗ No addendum_for_id found — flagged as unlinked)"

            self.after(0, self._on_done,
                       f"Re-parsed (addendum){link_status}", entry, new_rows)
        except Exception as exc:
            log.exception("Addendum re-parse failed")
            self.after(0, self._on_error, str(exc))

    def _do_reparse_all_failed(self):
        """Open the batch-reparse dialog for all entries with parse_confidence='failed'."""
        if self._working:
            messagebox.showinfo("Busy",
                                "Please wait for the current operation to finish.",
                                parent=self.winfo_toplevel())
            return

        # Build per-entry tuples (entry_img, edir, corrected_csv, vol)
        # so multi-volume batches use the correct paths for each entry.
        failed: list[tuple[str, Path, Path, int]] = []
        for e in self._all_entries:
            if e.get("category") != "failed":
                continue
            v    = self._entry_vol(e)
            ed   = self._edir_for(v)
            img  = e["entry_img"]
            if (ed / img).exists():
                failed.append((img, ed, self._corrected_csv_for(v), v))

        if not failed:
            messagebox.showinfo("Nothing to reparse",
                                "No failed entries with a PNG file were found.",
                                parent=self.winfo_toplevel())
            return

        dlg = ReparseFailedDialog(
            self.winfo_toplevel(),
            failed,
            self.model,
            self._max_tokens_var.get(),
        )
        # Reload after dialog closes so the listbox reflects new statuses
        self.winfo_toplevel().wait_window(dlg)
        self._reload()

    # ── Merge ──────────────────────────────────────────────────────────────────

    def _do_merge(self):
        if self.current_entry is None or self._working:
            return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        col_stem, num, _ = parse_entry_filename(entry_img)
        next_name = f"{col_stem}_E_{num+1:05d}.png"
        if not (self._active_edir / next_name).exists():
            messagebox.showinfo("Cannot merge",
                                "No adjacent next entry in this column.\n"
                                "Use Stitch → for entries in other columns.",
                                parent=self.winfo_toplevel())
            return
        # Warn if either entry carries an active addendum link
        has_link_a, link_desc_a = self._entry_has_active_link(entry)
        # Try to find the next entry in the issue list for a link check
        next_entry = next(
            (e for e in self._all_entries if e["entry_img"] == next_name), None
        )
        has_link_b, link_desc_b = self._entry_has_active_link(next_entry)
        linked_descs = []
        if has_link_a:
            linked_descs.append(f"  • {entry_img} is a {link_desc_a}")
        if has_link_b:
            linked_descs.append(f"  • {next_name} is a {link_desc_b}")
        if linked_descs:
            warn_text = "\n".join(linked_descs)
            if not messagebox.askyesno(
                "Warning: active addendum link",
                f"The following entries have active addendum links:\n{warn_text}\n\n"
                "Merging absorbs the next entry — its link will be automatically "
                "cleared.  The merged result will need to be re-linked if required.\n\n"
                "Proceed with merge?",
                parent=self.winfo_toplevel(),
            ):
                return
        if not messagebox.askyesno("Confirm merge",
                                   f"Merge:\n  {entry_img}\nwith:\n  {next_name}\n\n"
                                   "The two entries are combined and re-parsed.\n"
                                   "All subsequent entries renumbered.",
                                   parent=self.winfo_toplevel()):
            return
        self._begin_work(f"Merging with {next_name}…")
        threading.Thread(target=self._merge_worker,
                         args=(entry, next_name), daemon=True).start()

    def _merge_worker(self, entry: dict, next_name: str):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_merge",
                                         {"entry_img_a": entry_img,
                                          "entry_img_b": next_name})
            new_rows = cascade_merge_same(self._active_edir, self._active_ocr_csv, self._active_corrected_csv,
                                          entry_img, next_name, self.vol, self.model)
            mark_applied(corr_id)
            self.after(0, self._on_done, f"Merged ← {next_name}", entry, new_rows)
        except Exception as exc:
            log.exception("Merge failed")
            self.after(0, self._on_error, str(exc))

    # ── Stitch ─────────────────────────────────────────────────────────────────

    def _do_stitch(self):
        if self.current_entry is None or self._working:
            return
        entry        = self.current_entry
        primary_path = self._active_edir / entry["entry_img"]
        if not primary_path.exists():
            messagebox.showerror("Image not found", str(primary_path),
                                 parent=self.winfo_toplevel())
            return
        dlg = StitchDialog(self.winfo_toplevel(), self._entry_vol(), entry["entry_img"], primary_path)
        self.winfo_toplevel().wait_window(dlg)
        if dlg.result is None:
            return
        continuation_img = dlg.result
        # Warn if the continuation carries an active addendum link
        cont_entry = next(
            (e for e in self._all_entries if e["entry_img"] == continuation_img), None
        )
        has_link_c, link_desc_c = self._entry_has_active_link(cont_entry)
        has_link_p, link_desc_p = self._entry_has_active_link(entry)
        linked_descs = []
        if has_link_p:
            linked_descs.append(f"  • primary {entry['entry_img']} is a {link_desc_p}")
        if has_link_c:
            linked_descs.append(f"  • continuation {continuation_img} is a {link_desc_c}")
        if linked_descs:
            warn_text = "\n".join(linked_descs)
            if not messagebox.askyesno(
                "Warning: active addendum link",
                f"The following entries have active addendum links:\n{warn_text}\n\n"
                "Stitching absorbs the continuation — its link will be automatically "
                "cleared.  Re-link manually after stitching if required.\n\n"
                "Proceed with stitch?",
                parent=self.winfo_toplevel(),
            ):
                return
        if not messagebox.askyesno("Confirm stitch",
                                   f"Stitch:\n  Primary:      {entry['entry_img']}\n"
                                   f"  Continuation: {continuation_img}\n\n"
                                   "The continuation entry is removed and all subsequent\n"
                                   "entries in that column are renumbered.\n"
                                   "The combined image replaces the primary and is re-parsed.",
                                   parent=self.winfo_toplevel()):
            return
        self._begin_work(f"Stitching with {continuation_img}…")
        threading.Thread(target=self._stitch_worker,
                         args=(entry, continuation_img), daemon=True).start()

    def _stitch_worker(self, entry: dict, continuation_img: str):
        entry_img = entry["entry_img"]
        try:
            corr_id  = record_correction(self.vol, entry_img, "parse_stitch",
                                         {"primary": entry_img,
                                          "continuation": continuation_img})
            new_rows = cascade_stitch(self._active_edir, self._active_ocr_csv, self._active_corrected_csv,
                                      entry_img, continuation_img, self.vol, self.model)
            mark_applied(corr_id)
            self.after(0, self._on_done, f"Stitched ← {continuation_img}", entry, new_rows)
        except Exception as exc:
            log.exception("Stitch failed")
            self.after(0, self._on_error, str(exc))

    # ── Unstitch ───────────────────────────────────────────────────────────────

    def _do_unstitch(self):
        if self.current_entry is None or self._working:
            return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        stitch    = self._stitch_map.get(entry_img, {})
        if not stitch.get("is_stitched"):
            messagebox.showinfo("Not stitched",
                                f"{entry_img} is not marked as stitched.",
                                parent=self.winfo_toplevel())
            return
        col_stem_2 = stitch.get("col_stem_2", "")
        has_link, link_desc = self._entry_has_active_link(entry)
        if has_link:
            if not messagebox.askyesno(
                "Warning: active addendum link",
                f"This entry is a {link_desc}.\n\n"
                "Unstitching re-parses both halves — the addendum link on the "
                "combined entry will NOT be automatically transferred to either half.\n\n"
                "Proceed with unstitch?",
                parent=self.winfo_toplevel(),
            ):
                return
        if not messagebox.askyesno(
            "Confirm Unstitch",
            f"Remove stitch from:\n  {entry_img}\n\n"
            f"The combined image will be split back into its two segments:\n"
            f"  • Primary stays as  {entry_img}\n"
            f"  • Continuation is re-inserted into  {col_stem_2}\n\n"
            "Both halves will be re-parsed.",
            parent=self.winfo_toplevel(),
        ):
            return
        self._begin_work("Unstitching…")
        threading.Thread(target=self._unstitch_worker,
                         args=(entry, stitch), daemon=True).start()

    def _unstitch_worker(self, entry: dict, stitch_info: dict):
        entry_img = entry["entry_img"]
        try:
            corr_id = record_correction(
                self.vol, entry_img, "parse_unstitch",
                {"primary": entry_img,
                 "col_stem_2": stitch_info.get("col_stem_2", ""),
                 "y1": stitch_info.get("y1", 0), "y2": stitch_info.get("y2", 0),
                 "y1_2": stitch_info.get("y1_2", 0), "y2_2": stitch_info.get("y2_2", 0)},
            )
            new_rows = cascade_unstitch(
                self._active_edir, self._active_ocr_csv, self._active_corrected_csv,
                entry_img, stitch_info, self.vol, self.model,
            )
            mark_applied(corr_id)
            self.after(0, self._on_done,
                       f"Unstitched → restored to {stitch_info.get('col_stem_2','')}",
                       entry, new_rows)
        except Exception as exc:
            log.exception("Unstitch failed")
            self.after(0, self._on_error, str(exc))

    # ── Accept / Skip ──────────────────────────────────────────────────────────

    def _do_accept(self):
        if self.current_entry is None or self._working:
            return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        corr_id   = record_correction(self.vol, entry_img, "parse_accept",
                                      {"entry_img": entry_img})
        df   = pd.read_csv(self._active_corrected_csv, encoding="utf-8-sig", dtype=str)
        mask = df["entry_img"] == entry_img
        df.loc[mask, "parse_confidence"] = "high"
        df.loc[mask, "parse_notes"] = (
            df.loc[mask, "parse_notes"].fillna("") + " [Accepted by reviewer]"
        ).str.strip()
        self._write_df(df)
        mark_applied(corr_id)
        self._status_var.set(f"✓ Accepted: {entry_img}")
        self._reload()
        if not any(e["entry_img"] == entry_img for e in self._filtered):
            self._advance()

    def _do_skip(self):
        if self.current_entry is None or self._working:
            return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        if not messagebox.askyesno("Skip", f"Mark {entry_img!r} as blank/separator?",
                                   parent=self.winfo_toplevel()):
            return
        corr_id = record_correction(self.vol, entry_img, "parse_skip",
                                    {"entry_img": entry_img})
        df   = pd.read_csv(self._active_corrected_csv, encoding="utf-8-sig", dtype=str)
        mask = df["entry_img"] == entry_img
        df.loc[mask, "parse_confidence"] = "skip"
        df.loc[mask, "parse_notes"]      = "Blank/separator — marked by reviewer"
        self._write_df(df)
        mark_applied(corr_id)
        self._status_var.set(f"⊘ Skipped: {entry_img}")
        self._reload()
        if not any(e["entry_img"] == entry_img for e in self._filtered):
            self._advance()

    # ── Delete ─────────────────────────────────────────────────────────────────

    def _do_delete(self):
        if self.current_entry is None or self._working:
            return
        entry     = self.current_entry
        entry_img = entry["entry_img"]
        if not messagebox.askyesno(
            "Delete entry",
            f"Permanently delete  '{entry_img}'?\n\n"
            f"  • PNG file deleted\n"
            f"  • Row removed from ocr_vol{self.vol}.csv\n"
            f"  • All subsequent entries in the column renumbered\n"
            f"  • Row(s) removed from parsed_corrected_vol{self.vol}.csv\n\n"
            "Cannot be undone without regenerating entries from columns.",
            parent=self.winfo_toplevel(),
        ):
            return
        self._begin_work(f"Deleting {entry_img}…")
        threading.Thread(target=self._delete_worker, args=(entry,), daemon=True).start()

    def _delete_worker(self, entry: dict):
        entry_img = entry["entry_img"]
        try:
            corr_id = record_correction(self.vol, entry_img, "parse_delete",
                                        {"entry_img": entry_img})
            cascade_delete(self._active_edir, self._active_ocr_csv, self._active_corrected_csv,
                           entry_img, self.vol)
            mark_applied(corr_id)
            self.after(0, self._on_delete_done, entry_img)
        except Exception as exc:
            log.exception("Delete failed")
            self.after(0, self._on_error, str(exc))

    def _on_delete_done(self, deleted_img: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✕ Deleted: {deleted_img}")
        self.current_entry = None
        self._reload(keep_entry=False)
        self._advance()

    def _write_df(self, df: pd.DataFrame):
        tmp = self._active_corrected_csv.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(self._active_corrected_csv)

    # ── Insert ─────────────────────────────────────────────────────────────────

    def _enter_insert_mode(self):
        if self._working:
            return
        if self.current_entry is None:
            messagebox.showinfo("Select an entry first",
                                "Select any entry in the column you want to insert into, "
                                "then click '+ Insert' again.",
                                parent=self.winfo_toplevel())
            return
        self._insert_mode = True
        self._insert_drag = None
        self._show_insert_buttons()
        self._set_buttons("normal")
        self._col_canvas.config(cursor="crosshair")
        self._status_var.set(
            "Drag in the COLUMN CONTEXT (left of entry image) to mark the new entry region"
        )

    def _exit_insert_mode(self):
        self._insert_mode = False
        self._insert_drag = None
        self._col_canvas.delete("insert_sel")
        self._col_canvas.config(cursor="")
        self._show_normal_buttons()
        if self.current_entry:
            self._update_status(self.current_entry)

    def _ocr_rows_for_col(self, col_stem: str, cur_vol: int):
        """Return the OCR df rows for col_stem restricted to cur_vol."""
        if self._ocr_df is None:
            return []
        if "col_stem" in self._ocr_df.columns:
            col_mask = self._ocr_df["col_stem"] == col_stem
            if self._multi_vol:
                vol_col = ("volume" if "volume" in self._ocr_df.columns
                           else ("vol" if "vol" in self._ocr_df.columns else None))
                if vol_col:
                    col_mask &= (self._ocr_df[vol_col]
                                 .apply(lambda x: _safe_int(x)) == cur_vol)
            return self._ocr_df[col_mask]
        # Fallback: filter by filename prefix
        prefix = col_stem + "_E_"
        return self._ocr_df[
            self._ocr_df["filename"].str.startswith(prefix, na=False)]

    def _col_click_navigate(self, e):
        """
        In normal (non-insert, non-adjust) mode: clicking an entry box in the
        column overview jumps to that entry's record.
        """
        if self._ocr_df is None or self.current_entry is None:
            return

        col_stem = col_stem_from_img(self.current_entry["entry_img"])
        cur_vol  = self._entry_vol()

        # Canvas y → column-relative pixel y
        y_strip = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
        y_col   = y_strip - self._col_y_offset

        col_rows = self._ocr_rows_for_col(col_stem, cur_vol)

        best_img  = None
        best_dist = float("inf")
        for _, row in col_rows.iterrows():
            try:
                ry1 = float(row["y1"])
                ry2 = float(row["y2"])
                fname = str(row.get("filename", "")).strip()
                if not fname:
                    continue
                if ry1 <= y_col <= ry2:
                    # Direct hit — prefer it immediately
                    best_img = fname
                    break
                # Outside any box? Track nearest midpoint as fallback
                mid  = (ry1 + ry2) / 2.0
                dist = abs(y_col - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_img  = fname
            except (ValueError, KeyError):
                pass

        if best_img and best_img != self.current_entry["entry_img"]:
            self.jump_to_entry(best_img, vol=cur_vol)

    def _col_motion_cursor(self, e):
        """Change cursor to a hand when hovering over an entry box in normal mode."""
        if self._insert_mode or self._adjust_mode:
            return
        if self._ocr_df is None or self.current_entry is None:
            return
        col_stem = col_stem_from_img(self.current_entry["entry_img"])
        cur_vol  = self._entry_vol()
        y_strip  = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
        y_col    = y_strip - self._col_y_offset

        col_rows = self._ocr_rows_for_col(col_stem, cur_vol)

        over_box = any(
            float(r["y1"]) <= y_col <= float(r["y2"])
            for _, r in col_rows.iterrows()
            if str(r.get("filename", "")).strip() != self.current_entry["entry_img"]
        )
        self._col_canvas.config(cursor="hand2" if over_box else "")

    def _col_insert_start(self, e):
        if self._adjust_mode:
            self._col_adjust_start(e); return
        if self._insert_mode:
            # Convert canvas y to column-relative pixel (subtract col_y_offset)
            y_strip = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
            y_col   = max(0, int(y_strip) - self._col_y_offset)
            self._insert_drag = (y_col, y_col)
            self._draw_insert_sel()
            return
        # Normal mode: a click navigates to whichever entry box was clicked
        self._col_click_navigate(e)

    def _col_insert_move(self, e):
        if self._adjust_mode:
            self._col_adjust_move(e); return
        if not self._insert_mode or self._insert_drag is None:
            return
        y_strip = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
        y_col   = max(0, int(y_strip) - self._col_y_offset)
        self._insert_drag = (self._insert_drag[0], y_col)
        self._draw_insert_sel()

    def _col_insert_release(self, e):
        if self._adjust_mode:
            self._col_adjust_release(e); return
        if not self._insert_mode or self._insert_drag is None:
            return
        y_strip = self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)
        y_col   = max(0, int(y_strip) - self._col_y_offset)
        self._insert_drag = (self._insert_drag[0], y_col)
        self._draw_insert_sel()

    def _draw_insert_sel(self):
        if self._insert_drag is None:
            return
        y1_col, y2_col = sorted(self._insert_drag)
        # Convert column-relative back to canvas coords (add col_y_offset, then scale)
        y1_cv = int((y1_col + self._col_y_offset) * self._col_scale)
        y2_cv = int((y2_col + self._col_y_offset) * self._col_scale)
        cw    = max(self._col_canvas.winfo_width(), 10)
        self._col_canvas.delete("insert_sel")
        self._col_canvas.create_rectangle(2, y1_cv, cw-2, y2_cv,
                                           outline="#00cc44", width=2,
                                           fill="", tags="insert_sel")
        px = y2_col - y1_col
        self._col_canvas.create_text(cw//2, max(y1_cv+4, 4),
                                      text=f"{px} px", fill="#00cc44",
                                      font=("",8), tags="insert_sel",
                                      anchor="nw" if y2_cv - y1_cv > 20 else "center")

    def _confirm_insert(self):
        if self._insert_drag is None:
            messagebox.showwarning("No selection",
                                   "Drag in the column context panel to select the entry region.",
                                   parent=self.winfo_toplevel())
            return
        y1_col, y2_col = sorted(self._insert_drag)
        if y2_col - y1_col < 5:
            messagebox.showwarning("Selection too small", "Drag a larger region.",
                                   parent=self.winfo_toplevel())
            return
        if self.current_entry is None:
            messagebox.showwarning("No current entry", "Cannot determine column.",
                                   parent=self.winfo_toplevel())
            return
        col_stem = col_stem_from_img(self.current_entry["entry_img"])
        insert_after_num = 0
        if self._ocr_df is not None:
            if "col_stem" in self._ocr_df.columns:
                col_rows = self._ocr_df[self._ocr_df["col_stem"] == col_stem]
            else:
                col_rows = self._ocr_df[
                    self._ocr_df["filename"].str.startswith(col_stem + "_E_", na=False)]
            for _, row in col_rows.iterrows():
                try:
                    _, num, _ = parse_entry_filename(str(row["filename"]))
                    if float(row["y2"]) <= y1_col:
                        insert_after_num = max(insert_after_num, num)
                except Exception:
                    pass
        new_num = insert_after_num + 1
        if not messagebox.askyesno(
            "Confirm insert",
            f"Create new entry  {col_stem}_E_{new_num:05d}.png\n"
            f"cropped from column pixels y = {y1_col} … {y2_col}\n"
            f"(inserted after entry #{insert_after_num})\n\n"
            "All subsequent entries in the column will be renumbered up by 1.",
            parent=self.winfo_toplevel(),
        ):
            return
        self._exit_insert_mode()
        self._begin_work(f"Inserting new entry #{new_num}…")
        threading.Thread(target=self._insert_worker,
                         args=(col_stem, y1_col, y2_col, insert_after_num),
                         daemon=True).start()

    def _insert_worker(self, col_stem: str, y1_col: int, y2_col: int,
                       insert_after_num: int):
        try:
            corr_id = record_correction(
                self.vol,
                f"{col_stem}_E_{insert_after_num:05d}.png",
                "parse_insert",
                {"col_stem": col_stem, "y1_col": y1_col, "y2_col": y2_col,
                 "insert_after_num": insert_after_num},
            )
            new_name = cascade_insert(
                self._active_edir, self._active_col_dir, self._active_ocr_csv, self._active_corrected_csv,
                col_stem, y1_col, y2_col, insert_after_num, self.vol,
            )
            mark_applied(corr_id)
            self.after(0, self._on_insert_done, new_name)
        except Exception as exc:
            log.exception("Insert failed")
            self.after(0, self._on_error, str(exc))

    def _on_insert_done(self, new_name: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✓ Inserted: {new_name} — Re-parse to extract metadata")
        if self._active_ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._active_ocr_csv, encoding="utf-8-sig")
        self._stitch_map = load_stitch_map(self.vol)
        self._rebuild_entries()
        self._apply_filter()
        for i, e in enumerate(self._filtered):
            if e["entry_img"] == new_name:
                self._listbox.selection_clear(0, "end")
                self._listbox.selection_set(i)
                self._listbox.see(i)
                self._load_entry(e)
                break

    # ── Adjust bounds ──────────────────────────────────────────────────────────

    def _enter_adjust_mode(self):
        if self._working:
            return
        if self.current_entry is None:
            messagebox.showinfo("Select an entry first",
                                "Select the entry you want to re-crop, then click '✎ Bounds'.",
                                parent=self.winfo_toplevel())
            return
        entry_img = self.current_entry["entry_img"]
        self._adjust_y1 = self._adjust_y2 = None
        if self._ocr_df is not None:
            row = self._ocr_df[self._ocr_df["filename"] == entry_img]
            if not row.empty:
                try:
                    self._adjust_y1 = float(row.iloc[0]["y1"])
                    self._adjust_y2 = float(row.iloc[0]["y2"])
                except (KeyError, ValueError):
                    pass
        if self._adjust_y1 is None:
            messagebox.showwarning("No OCR bounds",
                                   "This entry has no y1/y2 in the OCR CSV — "
                                   "cannot adjust bounds.",
                                   parent=self.winfo_toplevel())
            return
        self._adjust_mode   = True
        self._adjust_handle = None
        self._show_adjust_buttons()
        self._set_buttons("normal")
        self._col_canvas.config(cursor="sb_v_double_arrow")
        self._status_var.set(
            "Drag the TOP or BOTTOM orange handle in the column context to adjust bounds"
        )
        self._render_col_context()
        self.after(30, self._draw_adjust_handles)

    def _exit_adjust_mode(self):
        self._adjust_mode   = False
        self._adjust_handle = None
        self._col_canvas.delete("adj_handle")
        self._col_canvas.config(cursor="")
        self._show_normal_buttons()
        if self.current_entry:
            self._update_status(self.current_entry)
        self._render_col_context()

    def _draw_adjust_handles(self):
        self._col_canvas.delete("adj_handle")
        if not self._adjust_mode or self._adjust_y1 is None:
            return
        scale  = self._col_scale
        col_y0 = self._col_y_offset
        cw     = max(self._col_canvas.winfo_width(), 10)
        # Convert column-relative y to canvas y (add col_y0, then scale)
        y1_cv  = int((self._adjust_y1 + col_y0) * scale)
        y2_cv  = int((self._adjust_y2 + col_y0) * scale)
        self._col_canvas.create_rectangle(2, y1_cv, cw-2, y2_cv,
                                           outline="#ff9900", width=2, tags="adj_handle")
        self._col_canvas.create_rectangle(0, y1_cv-6, cw, y1_cv+6,
                                           fill="#ff9900", outline="", tags="adj_handle")
        self._col_canvas.create_rectangle(0, y2_cv-6, cw, y2_cv+6,
                                           fill="#ff9900", outline="", tags="adj_handle")
        self._col_canvas.create_text(4, y1_cv-10,
                                      text=f"y1 = {int(self._adjust_y1)}",
                                      fill="#ff9900", font=("",8), anchor="w",
                                      tags="adj_handle")
        self._col_canvas.create_text(4, y2_cv+10,
                                      text=f"y2 = {int(self._adjust_y2)}",
                                      fill="#ff9900", font=("",8), anchor="w",
                                      tags="adj_handle")

    def _col_adjust_start(self, e):
        if self._adjust_y1 is None:
            return
        col_y0 = self._col_y_offset
        y_col  = (self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)) - col_y0
        tol    = max(15.0, 20.0 / max(self._col_scale, 0.001))
        if abs(y_col - self._adjust_y1) < tol:
            self._adjust_handle = "top"
        elif abs(y_col - self._adjust_y2) < tol:
            self._adjust_handle = "bottom"
        else:
            self._adjust_handle = None

    def _col_adjust_move(self, e):
        if self._adjust_handle is None or self._adjust_y1 is None:
            return
        col_y0 = self._col_y_offset
        y_col  = (self._col_canvas.canvasy(e.y) / max(self._col_scale, 0.001)) - col_y0
        if self._adjust_handle == "top":
            self._adjust_y1 = max(0.0, min(float(y_col), self._adjust_y2 - 5))
        else:
            self._adjust_y2 = max(self._adjust_y1 + 5, float(y_col))
        self._draw_adjust_handles()

    def _col_adjust_release(self, e):
        self._adjust_handle = None

    def _confirm_adjust(self):
        if self._adjust_y1 is None or self.current_entry is None:
            return
        y1 = int(self._adjust_y1)
        y2 = int(self._adjust_y2)
        if y2 - y1 < 5:
            messagebox.showwarning("Too small",
                                   "Selection is less than 5px — drag the handles further apart.",
                                   parent=self.winfo_toplevel())
            return
        entry_img = self.current_entry["entry_img"]
        if not messagebox.askyesno("Confirm re-crop",
                                   f"Re-crop  {entry_img}\n"
                                   f"from column pixels y = {y1} … {y2}?\n\n"
                                   "The entry PNG will be overwritten and the entry will be\n"
                                   "marked for re-parsing.",
                                   parent=self.winfo_toplevel()):
            return
        self._exit_adjust_mode()
        self._begin_work(f"Re-cropping {entry_img}…")
        threading.Thread(target=self._adjust_worker,
                         args=(entry_img, y1, y2), daemon=True).start()

    def _adjust_worker(self, entry_img: str, y1: int, y2: int):
        try:
            corr_id = record_correction(self.vol, entry_img, "parse_recrop",
                                        {"entry_img": entry_img, "y1": y1, "y2": y2})
            cascade_recrop(self._active_edir, self._active_col_dir, self._active_ocr_csv, self._active_corrected_csv,
                           entry_img, y1, y2, self.vol)
            mark_applied(corr_id)
            self.after(0, self._on_adjust_done, entry_img)
        except Exception as exc:
            log.exception("Re-crop failed")
            self.after(0, self._on_error, str(exc))

    def _on_adjust_done(self, entry_img: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✓ Re-cropped: {entry_img} — Re-parse to update metadata")
        if self._active_ocr_csv.exists():
            self._ocr_df = pd.read_csv(self._active_ocr_csv, encoding="utf-8-sig")
        self._rebuild_entries()
        self._apply_filter()
        path = self._active_edir / entry_img
        if path.exists():
            self._pil_img = Image.open(path)
            self._zoom = 1.0; self._pan_x = self._pan_y = 0.0
            self.after(30, self._zoom_fit)
        self.after(60, self._render_col_context)

    # ── Work state ─────────────────────────────────────────────────────────────

    def _begin_work(self, msg: str):
        self._working = True
        self._set_buttons("disabled")
        self._status_var.set(msg)

    def _on_done(self, msg: str, _entry: dict, new_rows: list[dict]):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✓ {msg}")
        self._pub_idx = 0
        self._render_data(new_rows)
        self._reload()
        if self.current_entry:
            path = self._active_edir / self.current_entry["entry_img"]
            if path.exists():
                self._pil_img = Image.open(path)
                self._zoom = 1.0; self._pan_x = self._pan_y = 0.0
                self.after(30, self._zoom_fit)
            self.after(60, self._render_col_context)

    def _on_error(self, msg: str):
        self._working = False
        self._set_buttons("normal")
        self._show_normal_buttons()
        self._status_var.set(f"✗ Error — {msg}")
        messagebox.showerror("Action failed", msg, parent=self.winfo_toplevel())

    # ── Navigation ─────────────────────────────────────────────────────────────

    def _prev(self):
        sel = self._listbox.curselection()
        cur = int(sel[0]) if sel else 1
        if cur > 0:
            self._listbox.selection_clear(0, "end")
            self._listbox.selection_set(cur - 1)
            self._listbox.see(cur - 1)
            self._on_list_select()

    def _next(self):
        sel = self._listbox.curselection()
        cur = int(sel[0]) if sel else -1
        n   = self._listbox.size()
        if cur < n - 1:
            self._listbox.selection_clear(0, "end")
            self._listbox.selection_set(cur + 1)
            self._listbox.see(cur + 1)
            self._on_list_select()

    def _advance(self):
        sel = self._listbox.curselection()
        cur = int(sel[0]) if sel else -1
        n   = self._listbox.size()
        if n == 0:
            cw = self._canvas.winfo_width() or 300
            ch = self._canvas.winfo_height() or 300
            self._canvas.delete("all")
            self._canvas.create_text(cw//2, ch//2,
                                      text="All issues resolved!", fill="#aaa",
                                      font=("",14))
            self._col_canvas.delete("all")
            return
        nxt = min(cur, n - 1)
        self._listbox.selection_clear(0, "end")
        self._listbox.selection_set(nxt)
        self._listbox.see(nxt)
        if nxt < len(self._filtered):
            self._load_entry(self._filtered[nxt])

    # ── Bridge methods (for CombinedApp) ──────────────────────────────────────

    def jump_to_entry(self, entry_img: str, vol: Optional[int] = None):
        """Select entry_img in the list and load it.  No-op if not found.

        In multi-vol mode, pass vol to disambiguate identically-named entries
        from different volumes.  If vol is None, the first match is used.
        """
        def _matches(e: dict) -> bool:
            if e["entry_img"] != entry_img:
                return False
            if vol is not None and self._multi_vol:
                return e.get("vol") == vol
            return True

        def _select_in_filtered() -> bool:
            for i, e in enumerate(self._filtered):
                if _matches(e):
                    self._listbox.selection_clear(0, "end")
                    self._listbox.selection_set(i)
                    self._listbox.see(i)
                    self._load_entry(e)
                    return True
            return False

        if _select_in_filtered():
            return

        # Entry isn't visible — check if it exists in all_entries at all.
        # If so, clear filters that might be hiding it and try once more.
        if any(_matches(e) for e in self._all_entries):
            self._issues_only.set(False)
            self._search_var.set("")      # clear search so all entries show
            self._apply_filter()
            _select_in_filtered()   # one non-recursive attempt

    def current_entry_img(self) -> Optional[str]:
        if self.current_entry:
            return self.current_entry["entry_img"]
        return None

    def reload(self):
        self._reload()

    def change_vol(self, vol: int, model: str):
        self.vol   = vol
        self.model = model
        self._model_var.set(model)
        self._source_csv    = source_csv_path(vol)
        self._corrected_csv = corrected_csv_path(vol)
        self._ocr_csv       = ocr_csv_path(vol)
        self._edir          = entries_dir(vol)
        self._col_dir       = ROOT / "output" / str(vol) / "columns"
        self._col_pos_cache = {}
        self.current_entry  = None
        self._all_entries   = []
        self._issues        = []
        self._filtered      = []
        # Reset multi-vol state so switching back to a single volume works cleanly
        self._multi_vol   = False
        self._active_vols = [vol]
        self._vol_label.config(text=f"Vol {vol} — Entries")
        self._load_data()

    def on_close_check(self) -> bool:
        if self._field_modified:
            return messagebox.askyesno(
                "Unsaved field edits",
                "There are unsaved field edits.\nDiscard them and close?",
                parent=self.winfo_toplevel(),
            )
        return True
