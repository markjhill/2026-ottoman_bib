"""Combined segmentation + parse-review tool.

Tab 0 – Segmentation (SegmentationPane from seg_pane.py)
Tab 1 – Parse Review  (ParseReviewPane from parse_pane.py)

Switching Seg→Parse auto-applies the cascade (if there are pending corrections)
before reloading the parse pane.  Switching Parse→Seg navigates to the spread
that contains the entry currently visible in the parse pane.
"""

from __future__ import annotations

import argparse
import re
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

# Panes live next to this file
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from seg_pane import SegmentationPane
from parse_pane import ParseReviewPane

DEFAULT_VOL   = 1
DEFAULT_MODEL = "arc:nexus"
VOLUMES       = [1, 2, 3, 4, 5]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _entry_img_to_spread(entry_img: str) -> str | None:
    """V_P010_R_L_E_00001.png  →  S010 (extracts zero-padded page number)."""
    m = re.search(r"_P(\d+)_", entry_img)
    if m:
        return f"S{m.group(1)}"
    return None


# ---------------------------------------------------------------------------
# CombinedApp
# ---------------------------------------------------------------------------

class CombinedApp(tk.Tk):
    """Two-tab combined tool: segmentation review + parse review."""

    def __init__(self, vol: int = DEFAULT_VOL, model: str = DEFAULT_MODEL):
        super().__init__()
        self.title("Ottoman Bibliography Pipeline")
        self.geometry("1600x950")

        self._vol   = vol
        self._model = model

        # ── shared top bar ──────────────────────────────────────────────────
        top = ttk.Frame(self, padding=(4, 2))
        top.pack(side="top", fill="x")

        ttk.Label(top, text="Volume:").pack(side="left", padx=(0, 4))
        self._vol_var = tk.IntVar(value=vol)
        for v in VOLUMES:
            ttk.Radiobutton(
                top, text=str(v), variable=self._vol_var, value=v,
                command=self._on_vol_change,
            ).pack(side="left")
        ttk.Radiobutton(
            top, text="All", variable=self._vol_var, value=0,
            command=self._on_all_vols,
        ).pack(side="left", padx=(4, 0))

        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)

        ttk.Label(top, text="Model:").pack(side="left", padx=(0, 4))
        self._model_var = tk.StringVar(value=model)
        model_combo = ttk.Combobox(
            top, textvariable=self._model_var, width=28,
            values=["arc:nexus", "arc:lite", "arc:nano"],
            state="readonly",
        )
        model_combo.pack(side="left")
        model_combo.bind("<<ComboboxSelected>>", self._on_model_change)

        # ── notebook ────────────────────────────────────────────────────────
        self._nb = ttk.Notebook(self)
        self._nb.pack(fill="both", expand=True)

        self._seg_frame = ttk.Frame(self._nb)
        self._prs_frame = ttk.Frame(self._nb)
        self._nb.add(self._seg_frame, text="Segmentation")
        self._nb.add(self._prs_frame, text="Parse Review")

        # Build panes
        self._seg = SegmentationPane(self._seg_frame, vol=vol)
        self._seg.pack(fill="both", expand=True)

        self._prs = ParseReviewPane(self._prs_frame, vol=vol, model=model)
        self._prs.pack(fill="both", expand=True)

        # ── tab-switch guard ─────────────────────────────────────────────────
        self._switching = False          # prevents re-entrant tab changes
        self._cascade_attempted = False  # after one failed attempt, don't block again
        self._nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # ── keyboard ─────────────────────────────────────────────────────────
        self.bind("<Left>",  self._fwd_left)
        self.bind("<Right>", self._fwd_right)

        # ── close protocol ───────────────────────────────────────────────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── volume / model selectors ────────────────────────────────────────────

    def _on_vol_change(self):
        new_vol = self._vol_var.get()
        if new_vol == self._vol:
            return
        self._vol = new_vol
        self._seg.change_vol(new_vol)
        self._prs.change_vol(new_vol, self._model)

    def _on_all_vols(self):
        """Load all volumes in the parse pane; deselect individual vol radio buttons."""
        self._vol_var.set(0)   # 0 matches no radio button → all appear deselected
        self._prs._load_all_vols_cmd()

    def _on_model_change(self, _event=None):
        self._model = self._model_var.get()
        self._prs.change_vol(self._vol, self._model)

    # ── keyboard delegation ──────────────────────────────────────────────────

    def _active_tab(self) -> int:
        return self._nb.index(self._nb.select())

    def _fwd_left(self, event):
        if self._active_tab() == 0:
            self._seg._go_prev()
        else:
            self._prs._prev()

    def _fwd_right(self, event):
        if self._active_tab() == 0:
            self._seg._go_next()
        else:
            self._prs._next()

    # ── tab switching ────────────────────────────────────────────────────────

    def _on_tab_changed(self, _event=None):
        if self._switching:
            return
        active = self._active_tab()
        if active == 1:
            self._handle_switch_to_parse()
        else:
            self._handle_switch_to_seg()

    def _handle_switch_to_parse(self):
        """Seg → Parse: run cascade (if needed) then jump to entry."""
        needs_cascade = (self._seg.has_pending_corrections()
                         and not self._cascade_attempted)
        if needs_cascade:
            self._cascade_attempted = True

            # Switch back to seg while cascade runs
            self._switching = True
            self._nb.select(0)
            self._switching = False

            self._nb.tab(1, state="disabled")
            self._nb.tab(0, state="normal")

            entry_img = self._seg.selected_entry_img()

            def on_cascade_done():
                self._nb.tab(1, state="normal")
                still_pending = self._seg.has_pending_corrections()
                # Reset flag only when cascade fully succeeded
                if not still_pending:
                    self._cascade_attempted = False
                self._prs.reload()
                self._switching = True
                self._nb.select(1)
                self._switching = False
                if entry_img:
                    self._prs.jump_to_entry(entry_img)

            self._seg.run_cascade(on_done=on_cascade_done)
        else:
            # No cascade needed (or already attempted) — just navigate
            entry_img = self._seg.selected_entry_img()
            self._prs.reload()
            if entry_img:
                self._prs.jump_to_entry(entry_img)

    def _handle_switch_to_seg(self):
        """Parse → Seg: navigate seg pane to the spread of the current entry."""
        entry_img = self._prs.current_entry_img()
        if entry_img:
            spread = _entry_img_to_spread(entry_img)
            if spread:
                self._seg.navigate_to_spread(spread)

    # ── close ────────────────────────────────────────────────────────────────

    def _on_close(self):
        if not self._seg.on_close_check():
            return
        if not self._prs.on_close_check():
            return
        self.destroy()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Combined segmentation + parse review")
    ap.add_argument("--vol",   type=int, default=DEFAULT_VOL,
                    choices=VOLUMES, help="Volume to open (default: 1)")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="VLM model for OCR reparsing (default: arc:nexus)")
    args = ap.parse_args()

    app = CombinedApp(vol=args.vol, model=args.model)
    app.mainloop()


if __name__ == "__main__":
    main()
