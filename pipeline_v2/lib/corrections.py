"""
Correction store for human pipeline edits.

Every pipeline script that writes column-level output calls has_applied()
before overwriting.  If applied corrections exist, the script aborts with
a clear message unless the caller passes --use-corrections (skip corrected
columns) or --force-override (supersede corrections and overwrite).

Correction types
----------------
entry_boundary  — re-slice entries from existing column OCR JSON (no Tesseract re-run).
                  payload: {"entry_num": int, "new_y1_px": int, "new_y2_px": int}

column_boundary — re-crop column from source page, full cascade.
                  payload: {"x1": int, "y1": int, "x2": int, "y2": int,
                            "rotation_deg": float}   # rotation_deg default 0.0

Statuses
--------
pending   — correction recorded but cascade not yet run
applied   — cascade completed successfully
superseded — overwritten by a later correction or force-override
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_SYMLINK = Path.home() / ".ottoman_pipeline"
_ROOT    = _SYMLINK if _SYMLINK.exists() else Path(__file__).parent.parent

DB_PATH = _ROOT / "data" / "corrections.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS corrections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    vol             INTEGER NOT NULL,
    col_stem        TEXT    NOT NULL,
    correction_type TEXT    NOT NULL,
    payload         TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'pending',
    created_at      TEXT    NOT NULL,
    applied_at      TEXT,
    note            TEXT    DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_cor_col
    ON corrections (col_stem, vol, status);
CREATE INDEX IF NOT EXISTS idx_cor_vol_status
    ON corrections (vol, status);
"""


@contextmanager
def _db(path: Path = DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        con.executescript(_SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


# ── Guard ──────────────────────────────────────────────────────────────────────

def has_applied(col_stem: str, vol: int, db_path: Path = DB_PATH) -> bool:
    """Return True if any applied correction exists for this column."""
    with _db(db_path) as con:
        row = con.execute(
            "SELECT 1 FROM corrections "
            "WHERE col_stem=? AND vol=? AND status='applied' LIMIT 1",
            (col_stem, vol),
        ).fetchone()
    return row is not None


def guard_column(col_stem: str, vol: int, use_corrections: bool,
                 force_override: bool, db_path: Path = DB_PATH) -> str:
    """
    Check pipeline guard for one column before writing output.

    Returns one of:
      'ok'       — no applied corrections, proceed normally
      'skip'     — applied corrections exist, --use-corrections was set → skip column
      'override' — applied corrections exist, --force-override was set → supersede + proceed

    Raises SystemExit if corrections exist and neither flag is set.
    """
    if not has_applied(col_stem, vol, db_path):
        return "ok"
    if use_corrections:
        return "skip"
    if force_override:
        supersede(col_stem, vol, db_path)
        return "override"
    # Neither flag — abort with a clear message
    _abort_with_guard_message(col_stem, vol)


def _abort_with_guard_message(col_stem: str, vol: int) -> None:
    import sys
    print(
        f"\nERROR: Column {col_stem} (vol {vol}) has applied human corrections.\n"
        f"Re-run with one of:\n"
        f"  --use-corrections   preserve corrections, skip corrected columns\n"
        f"  --force-override    overwrite corrections (irreversible)\n",
        file=sys.stderr,
    )
    sys.exit(1)


# ── CRUD ───────────────────────────────────────────────────────────────────────

def add_correction(
    vol: int,
    col_stem: str,
    correction_type: str,
    payload: dict,
    note: str = "",
    db_path: Path = DB_PATH,
) -> int:
    """Insert a new pending correction. Returns the new row id."""
    now = datetime.now(timezone.utc).isoformat()
    with _db(db_path) as con:
        cur = con.execute(
            "INSERT INTO corrections "
            "(vol, col_stem, correction_type, payload, status, created_at, note) "
            "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
            (vol, col_stem, correction_type,
             json.dumps(payload, ensure_ascii=False), now, note),
        )
        return cur.lastrowid


def mark_applied(correction_id: int, db_path: Path = DB_PATH) -> None:
    """Promote a pending correction to applied."""
    now = datetime.now(timezone.utc).isoformat()
    with _db(db_path) as con:
        con.execute(
            "UPDATE corrections SET status='applied', applied_at=? WHERE id=?",
            (now, correction_id),
        )


def supersede(col_stem: str, vol: int, db_path: Path = DB_PATH) -> None:
    """Mark all applied corrections for a column as superseded."""
    with _db(db_path) as con:
        con.execute(
            "UPDATE corrections SET status='superseded' "
            "WHERE col_stem=? AND vol=? AND status='applied'",
            (col_stem, vol),
        )


def get_correction(correction_id: int, db_path: Path = DB_PATH) -> Optional[dict]:
    with _db(db_path) as con:
        row = con.execute(
            "SELECT * FROM corrections WHERE id=?", (correction_id,)
        ).fetchone()
    return dict(row) if row else None


def list_corrections(
    vol: Optional[int] = None,
    col_stem: Optional[str] = None,
    status: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> list[dict]:
    """List corrections with optional filters, newest first."""
    clauses, params = [], []
    if vol is not None:
        clauses.append("vol=?");       params.append(vol)
    if col_stem is not None:
        clauses.append("col_stem=?");  params.append(col_stem)
    if status is not None:
        clauses.append("status=?");    params.append(status)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with _db(db_path) as con:
        rows = con.execute(
            f"SELECT * FROM corrections {where} ORDER BY id DESC", params
        ).fetchall()
    return [dict(r) for r in rows]


def pending_llm_reparse(vol: int, db_path: Path = DB_PATH) -> list[dict]:
    """
    Return applied corrections for vol that require LLM re-parse.
    All correction types flag their affected entries for re-parse.
    """
    return list_corrections(vol=vol, status="applied", db_path=db_path)


def affected_col_stems(vol: int, db_path: Path = DB_PATH) -> set[str]:
    """Return col_stems that have applied corrections for a volume."""
    rows = list_corrections(vol=vol, status="applied", db_path=db_path)
    return {r["col_stem"] for r in rows}
