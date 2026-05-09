#!/usr/bin/env python3
"""
Stage 03: Parse Bibliographic Fields with Qwen LLM

Reads the entry OCR CSV from Stage 02 and uses a Qwen3 language model to
extract structured bibliographic metadata.

Output: one row per publication/manifestation.  A single catalogue entry that
records multiple editions or issues produces multiple rows distinguished by
publication_index.  See 03_parse/README.md for full column documentation and
MARC21 crosswalk.

Usage:
    python 03_parse/parse.py --volumes 1 2 3 4 5
    python 03_parse/parse.py --volumes 1 --model Qwen/Qwen3-8B
    python 03_parse/parse.py --volumes 1 2 3 4 5 --save-frequency 100
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import yaml
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# HPC: redirect HuggingFace / Torch cache to scratch to avoid home-dir quota
import getpass
_user = getpass.getuser()
_scratch = Path(f"/scratch/users/{_user}")
if _scratch.exists():
    _cache = str(_scratch / ".cache")
    os.environ.setdefault("HF_HOME", _cache)
    os.environ.setdefault("TRANSFORMERS_CACHE", _cache)
    os.environ.setdefault("TORCH_HOME", _cache)

# Patch transformers ≥4.50 bug: list_repo_templates raises EntryNotFoundError
# on models that have no additional_chat_templates directory.
try:
    from huggingface_hub.errors import EntryNotFoundError
    from transformers import tokenization_utils_base as _tub
    _orig_lrt = _tub.list_repo_templates

    def _patched_lrt(*a, **kw):
        try:
            return _orig_lrt(*a, **kw)
        except EntryNotFoundError as exc:
            if "additional_chat_templates" in str(exc):
                return []
            raise

    _tub.list_repo_templates = _patched_lrt
except Exception:
    pass

from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ── Output schema ──────────────────────────────────────────────────────────────
# Matches the MARC21 crosswalk in 03_parse/README.md

OUTPUT_COLUMNS = [
    # Pipeline metadata (from Stage 02 CSV)
    "volume", "catalogue_id", "entry_type", "col_stem", "entry_img",
    "raw_ocr", "stitch_confidence", "is_stitched", "publication_index",
    # Entry-level LLM fields (same value for all manifestation rows of one entry)
    "title_raw", "subtitle_raw",
    "author_raw", "translator_raw", "editor_raw", "other_contributors_raw",
    "is_cross_reference", "referenced_title_raw", "referenced_catalogue_id",
    "is_addendum", "addendum_for_id",
    "notes_raw",
    # Publication-level LLM fields (vary per manifestation row)
    "place_of_publication", "publisher_raw", "date_raw", "date_gregorian",
    "edition_raw", "physical_description", "language", "script",
    "is_periodical", "periodical_type", "frequency_raw",
    "series_title_raw", "series_number_raw",
    # Parse provenance
    "parse_confidence", "parse_notes",
]

_EMPTY_PUB: dict = {
    "edition_raw": "", "place_of_publication": "", "publisher_raw": "",
    "date_raw": "", "date_gregorian": None, "physical_description": "",
    "language": "", "script": "", "is_periodical": False,
    "periodical_type": "", "frequency_raw": "",
    "series_title_raw": "", "series_number_raw": "",
}


# ── Prompt ─────────────────────────────────────────────────────────────────────

def _build_prompt(ocr_text: str) -> str:
    return f"""You are a specialist in parsing Ottoman Turkish bibliographic catalogue entries from the Özege catalogue (Eski Harflerle Basılmış Türkçe Eserler Kataloğu).

Extract structured metadata from the OCR text below. Return ONLY valid JSON — no explanation, no commentary.

═══════════════════════════════════════════════════
ENTRY STRUCTURE
═══════════════════════════════════════════════════

Each entry follows this pattern:

  TITLE BLOCK → CONTRIBUTOR BLOCK → PUBLICATION BLOCK(S) → CATALOGUE NUMBER

Cross-reference entries: "BAK <other title>" — no publication details.
Addendum entries: editorial corrections or appendix additions.

═══════════════════════════════════════════════════
1. TITLE BLOCK
═══════════════════════════════════════════════════

  • The title is the ALL CAPS text at the very start of the entry.
  • title_raw ends where contributor or publication information begins.
    Do NOT include author names, translator names, or publication details
    inside title_raw.
  • subtitle_raw: parenthetical text immediately after the title, or a
    lower-case / mixed-case explanatory phrase on the same or next line.
    Examples: "(Rehber ül-vuzu ves-salat)", "yani İNCİL-İ ŞERİF",
              "Tercüme-i Hali Hayat-ı Resmiye ve Hususiyesi"
  • ⚠ A personal name (Given Name + Surname) is NEVER a subtitle — always
    put it in author_raw, even if followed by a colon, comma, or punctuation.
    Example: "ABDEST VE NAMAZ RİSALESİ Şakir Can : Kazan …"
        → title_raw="ABDEST VE NAMAZ RİSALESİ", author_raw="Şakir Can",
          subtitle_raw=""
    Example: "ABDÜLHAK HAMİT VE MÜLAHAZAT-I FELSEFİYESİ Rıza Tevfik (Bölükbaşı) Istanbul …"
        → title_raw="ABDÜLHAK HAMİT VE MÜLAHAZAT-I FELSEFİYESİ",
          author_raw="Rıza Tevfik (Bölükbaşı)", subtitle_raw=""
  • ⚠ "TITLE - ANOTHER ALL-CAPS PHRASE" is a dual title, NOT a subtitle.
    Do not split it at the dash. Keep the full phrase as title_raw.
    Example: "ABDÜLHAK HAMİT - SÜLEYMAN NAZİF …"
        → title_raw="ABDÜLHAK HAMİT - SÜLEYMAN NAZİF", subtitle_raw=""
  • Cross-reference: "BAK <title>" → is_cross_reference=true,
    referenced_title_raw=<title>, leave publications as [{{}}]

═══════════════════════════════════════════════════
2. CONTRIBUTOR BLOCK
═══════════════════════════════════════════════════

  The contributor block appears between the title and the first publication
  block. It may be implicit (no role label).

  AUTHOR
  • A personal name appearing after the title with NO role label is the author.
    The pattern is: ALL-CAPS TITLE … Personal Name … City Publisher …
    If a name-shaped token (Given + Surname) appears between the title and
    the first city name, it is the author — even if OCR artefacts (stray
    letters like "o", "Na", "|", lone digits, punctuation) appear around it.
    Examples:
      "ABDÜLEZEL PAŞA Ali Muzaffer …"  → author_raw="Ali Muzaffer"
      "ABDÜLHAK HAMİT HAYATI VE SANATKÂR Şahabettin Süleyman Istanbul …"
          → author_raw="Şahabettin Süleyman"
      "ABDÜLHAMİD'İN DESTANI Yusuf Niyazi 1 S, 36x25 …"
          → author_raw="Yusuf Niyazi"
      "ACAİB-İ ÂLEM o | Ahmed Midhat Na (Tercüman-ı Hakikat Matbaası) …"
          → author_raw="Ahmed Midhat"  [ignore the stray "o |" and "Na"]
  • A parenthetical element immediately before a surname is the given name;
    keep the full form in author_raw.
    Example: "Rıza Tevfik (Bölükbaşı)" → author_raw="Rıza Tevfik (Bölükbaşı)"
    Example: "(Mehmed) İzzet" → author_raw="(Mehmed) İzzet"
  • BIOGRAPHY RULE: when the entry title is a person's name and the subtitle
    is a biographical phrase ("Tercüme-i Hali", "Hayatı", "Biyografisi", etc.),
    the contributor named AFTER the subtitle is the author (the biographer),
    NOT an other_contributor.
    Example: "ABDURRAHMAN ŞEREF EFENDİ Tercüme-i Hali … Efdalettin (Tekiner) …"
        → subtitle_raw="Tercüme-i Hali …", author_raw="Efdalettin (Tekiner)"
  • Institutions, ministries, and printing houses are NOT authors.

  TRANSLATOR  — common patterns, all mean "translated by Y from X":
  • "[X] 'den [Y]"  or  "[X]'dan [Y]"  or  "[X]'ten [Y]"
      "Corci Zeydan dan Hasan Bedrettin"
          → translator_raw = "Hasan Bedrettin"
          → other_contributors_raw = "Corci Zeydan (original author)"
      "İvan Turgenev den Abdullah Zühdü"
          → translator_raw = "Abdullah Zühdü"
          → other_contributors_raw = "İvan Turgenev (original author)"
  • Explicit labels: "tercüme", "mütercim", "çeviren", "mütercimidir"
  • ⚠ NEVER include "X den Y" contributor text inside title_raw.

  EDITOR
  • Explicit labels only: "hazırlayan", "derleyen", "neşreden"

  MULTIPLE CONTRIBUTORS
  • Use "|" as delimiter within a single field.

═══════════════════════════════════════════════════
3. PUBLICATION BLOCKS
═══════════════════════════════════════════════════

  One object per edition/manifestation in the publications array.

  PLACE AND PUBLISHER  — appear together, place first:
  • place_of_publication: the city name only.
    If the city name appears twice (once standalone, once as part of
    the publisher name), take the first occurrence as the place.
    Example: "Kazan Kazan Üniversitesinin Tabıhanesi"
        → place_of_publication = "Kazan"
        → publisher_raw = "Kazan Üniversitesinin Tabıhanesi"
  • publisher_raw: the printing house or publisher name.
    Markers: "Matbaası", "Matbaa-i", "Basımevi", "Yayınevi", "Tabıhanesi",
             "Destgâhı", "Litografya"

  EDITION MARKER (optional, appears before place):
  • "1. Fasikül", "2. Bas.", "Üçüncü tab'ı", "İkinci baskı", etc.

  DATE:
  • Preserve exact printed form in date_raw.
  • Infer Gregorian year as integer in date_gregorian; null if uncertain.
  • Hijri → Gregorian: approx. H + 622; use the printed Gregorian if given.

  PHYSICAL DESCRIPTION:
  • Includes page counts ("194 S.", "69+3 S."), dimensions ("19x13",
    "23 x 15"), plates ("32 L.E."), illustrations ("Resimli").
  • ⚠ The catalogue number (a bare 1–5 digit number, possibly with a
    letter suffix like "1234A") is always the LAST token in the OCR.
    It often bleeds into the end of the physical description due to OCR
    layout. Strip it — do NOT include the catalogue number or trailing
    OCR noise (single digits, "il", stray punctuation) in
    physical_description.
    Example: "302 S. 20x14 16x9.5 2" → physical_description = "302 S. 20x14 16x9.5"
    Example: "29 S. 23x15 16.5x9.5 , 9 il" → physical_description = "29 S. 23x15 16.5x9.5"

  MULTIPLE PUBLICATION BLOCKS:
  • If the entry records multiple editions/fascicles, produce one object
    per block. Implicit repetition ("– –") counts as a separate object.

  SERIES:
  • Series names follow the physical description, often as
    "Kütüphane-i X", "X Kütüphanesi", "X Serisi", "X Kitap", or a numbered
    collection name. Extract to series_title_raw / series_number_raw.
  • Only populate series_number_raw when a number or Roman numeral is
    explicitly separated from the series title by ":" or "No." within the
    series phrase itself.
    Examples:
      "Kütüphane-i Hayat : 1"         → series_title_raw="Kütüphane-i Hayat", series_number_raw="1"
      "Yenilik Kütüphanesi : I"        → series_title_raw="Yenilik Kütüphanesi", series_number_raw="I"
      "Tenkidat-ı Edebiye Kitap : 2"   → series_title_raw="Tenkidat-ı Edebiye", series_number_raw="2"
      "Asâr-ı Müfide Kütüphanesi 8"   → series_title_raw="Asâr-ı Müfide Kütüphanesi", series_number_raw=""
          [the trailing "8" is the catalogue number, not a series number —
           there is no ":" separator, so series_number_raw is left empty]

  LANGUAGE / SCRIPT:
  • language: "Ottoman Turkish", "French", "Arabic", "Greek", etc.
  • script:   "Ottoman" (Arabic script), "Latin", "Arabic", "Greek", etc.
  • Default: "Ottoman Turkish" / "Ottoman" unless text indicates otherwise.

═══════════════════════════════════════════════════
4. CONFIDENCE
═══════════════════════════════════════════════════

  "high"   — all important fields (title, contributors, place, publisher,
              date) confidently identified with no ambiguity
  "medium" — most fields clear but at least one is uncertain or missing
  "low"    — significant uncertainty, multiple missing fields, or garbled OCR

  Be conservative: if contributor attribution is unclear, if the title
  boundary was ambiguous, or if any contributor field required inference
  (no explicit role label), use "medium" not "high".

═══════════════════════════════════════════════════
OUTPUT FORMAT
═══════════════════════════════════════════════════

Return exactly this JSON structure. Use "" for missing strings, null for
missing numbers, false for missing booleans. publications must have at
least one object. Do NOT include catalogue_id — it is already known.

Example A — translation with subtitle:
{{
  "title_raw": "ABBASE",
  "subtitle_raw": "",
  "author_raw": "",
  "translator_raw": "Hasan Bedrettin",
  "editor_raw": "",
  "other_contributors_raw": "Corci Zeydan (original author)",
  "is_cross_reference": false,
  "referenced_title_raw": "",
  "referenced_catalogue_id": "",
  "is_addendum": false,
  "addendum_for_id": "",
  "notes_raw": "",
  "publications": [
    {{
      "edition_raw": "",
      "place_of_publication": "İstanbul",
      "publisher_raw": "Orhaniye Matbaası",
      "date_raw": "1339/1342 (1923)",
      "date_gregorian": 1923,
      "physical_description": "302 S. 20x14 16x9.5",
      "language": "Ottoman Turkish",
      "script": "Ottoman",
      "is_periodical": false,
      "periodical_type": "",
      "frequency_raw": "",
      "series_title_raw": "",
      "series_number_raw": ""
    }}
  ],
  "parse_confidence": "high",
  "parse_notes": ""
}}

Example B — series, unlabelled author (no explicit author label → confidence medium):
{{
  "title_raw": "ABD-İ GILAF VE MAHFAZA",
  "subtitle_raw": "",
  "author_raw": "Ali Hüseyin Zade",
  "translator_raw": "",
  "editor_raw": "",
  "other_contributors_raw": "",
  "is_cross_reference": false,
  "referenced_title_raw": "",
  "referenced_catalogue_id": "",
  "is_addendum": false,
  "addendum_for_id": "",
  "notes_raw": "",
  "publications": [
    {{
      "edition_raw": "",
      "place_of_publication": "Baku",
      "publisher_raw": "Hayat ve Kaspi Gazetelerinin Buhariye Matbaası",
      "date_raw": "1906",
      "date_gregorian": 1906,
      "physical_description": "51 S. 21x14 15x11",
      "language": "Ottoman Turkish",
      "script": "Ottoman",
      "is_periodical": false,
      "periodical_type": "",
      "frequency_raw": "",
      "series_title_raw": "Kütüphane-i Hayat",
      "series_number_raw": "1"
    }}
  ],
  "parse_confidence": "medium",
  "parse_notes": "Author inferred from position (no explicit label)"
}}

═══════════════════════════════════════════════════
OCR TEXT
═══════════════════════════════════════════════════

{ocr_text}

═══════════════════════════════════════════════════
RETURN JSON ONLY
═══════════════════════════════════════════════════
"""


# ── Model ──────────────────────────────────────────────────────────────────────

class QwenParser:
    def __init__(self, model_name: str = "Qwen/Qwen3-8B", device: Optional[str] = None):
        logger.info(f"Loading model: {model_name}")
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_built() and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        dtype = torch.bfloat16 if self.device in ("cuda", "mps") else torch.float32
        logger.info(f"  Device: {self.device}, dtype: {dtype}")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
        )
        if self.device != "cuda":
            self.model = self.model.to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, use_fast=True,
        )
        logger.info("  Model ready")

    def parse(self, ocr_text: str) -> Optional[dict]:
        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You extract structured JSON from Ottoman Turkish "
                        "bibliographic catalogue entries. Return only valid JSON."
                    ),
                },
                {"role": "user", "content": _build_prompt(ocr_text)},
            ]
            # Qwen3: disable chain-of-thought thinking mode for structured output
            try:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                # Older tokenizers / non-Qwen3 models don't accept enable_thinking
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )

            inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=1200,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            trimmed = [
                out[len(inp):]
                for inp, out in zip(inputs.input_ids, generated_ids)
            ]
            response = self.tokenizer.batch_decode(
                trimmed, skip_special_tokens=True,
            )[0]
            return _extract_json(response)
        except Exception as e:
            logger.error(f"  Parse error: {e}")
            return None


def _extract_json(text: str) -> Optional[dict]:
    """Extract the outermost JSON object from a model response."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    raw = match.group()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", raw)
        raw = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("  JSON extraction failed after cleanup")
            return None


# ── Row construction ───────────────────────────────────────────────────────────

def _flatten_entry(pipeline_row: pd.Series, llm: dict) -> list[dict]:
    """
    Combine one Stage-02 row with LLM output into a list of output rows,
    one per publication/manifestation.
    """
    base: dict = {
        "volume":              pipeline_row["volume"],
        "catalogue_id":        pipeline_row["catalogue_id"],
        "entry_type":          pipeline_row.get("entry_type", ""),
        "col_stem":            pipeline_row.get("col_stem", ""),
        "entry_img":           pipeline_row.get("filename", ""),
        "raw_ocr":             pipeline_row.get("ocr_text", ""),
        "stitch_confidence":   pipeline_row.get("confidence", ""),
        "is_stitched":         bool(pipeline_row.get("is_stitched", False)),
        "title_raw":               llm.get("title_raw", ""),
        "subtitle_raw":            llm.get("subtitle_raw", ""),
        "author_raw":              llm.get("author_raw", ""),
        "translator_raw":          llm.get("translator_raw", ""),
        "editor_raw":              llm.get("editor_raw", ""),
        "other_contributors_raw":  llm.get("other_contributors_raw", ""),
        "is_cross_reference":      bool(llm.get("is_cross_reference", False)),
        "referenced_title_raw":    llm.get("referenced_title_raw", ""),
        "referenced_catalogue_id": llm.get("referenced_catalogue_id", ""),
        "is_addendum":             bool(llm.get("is_addendum", False)),
        "addendum_for_id":         llm.get("addendum_for_id", ""),
        "notes_raw":               llm.get("notes_raw", ""),
        "parse_confidence":        llm.get("parse_confidence", ""),
        "parse_notes":             llm.get("parse_notes", ""),
    }

    publications = llm.get("publications") or [{}]

    rows = []
    for i, pub in enumerate(publications):
        row = dict(base)
        row["publication_index"] = i
        row.update({**_EMPTY_PUB, **pub})
        rows.append(row)
    return rows


def _failed_row(pipeline_row: pd.Series) -> dict:
    """Fallback row emitted when the LLM returns no parseable JSON."""
    row: dict = {
        "volume":             pipeline_row["volume"],
        "catalogue_id":       pipeline_row["catalogue_id"],
        "entry_type":         pipeline_row.get("entry_type", ""),
        "col_stem":           pipeline_row.get("col_stem", ""),
        "entry_img":          pipeline_row.get("filename", ""),
        "raw_ocr":            pipeline_row.get("ocr_text", ""),
        "stitch_confidence":  pipeline_row.get("confidence", ""),
        "is_stitched":        bool(pipeline_row.get("is_stitched", False)),
        "publication_index":  0,
        "is_cross_reference": False,
        "is_addendum":        False,
        "is_periodical":      False,
        "date_gregorian":     None,
        "parse_confidence":   "failed",
        "parse_notes":        "LLM returned no parseable JSON",
    }
    for col in OUTPUT_COLUMNS:
        row.setdefault(col, "")
    return row


# ── Volume processing ──────────────────────────────────────────────────────────

def process_volume(
    volume: int,
    parser: QwenParser,
    input_csv: Path,
    output_csv: Path,
    save_frequency: int = 50,
) -> pd.DataFrame:
    if not input_csv.exists():
        logger.error(f"Input CSV not found: {input_csv}")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    ocr_df = pd.read_csv(input_csv, encoding="utf-8-sig")
    logger.info(f"  Input: {len(ocr_df)} entries")

    # Resume: build set of already-processed source filenames
    existing_df: Optional[pd.DataFrame] = None
    processed: set[str] = set()
    if output_csv.exists():
        try:
            existing_df = pd.read_csv(output_csv, encoding="utf-8-sig")
            processed = set(existing_df["entry_img"].dropna().astype(str))
            logger.info(f"  Resuming: {len(processed)} entries already in output")
        except Exception as exc:
            logger.warning(f"  Could not read existing output ({exc}) — starting fresh")
            existing_df = None

    to_process = ocr_df[~ocr_df["filename"].isin(processed)]
    logger.info(f"  To parse: {len(to_process)}")

    if len(to_process) == 0:
        logger.info("  Nothing to do.")
        return existing_df if existing_df is not None else pd.DataFrame(columns=OUTPUT_COLUMNS)

    new_rows: list[dict] = []
    n_ok = n_fail = 0

    try:
        for _, row in tqdm(to_process.iterrows(), total=len(to_process), desc=f"Vol {volume}"):
            ocr_text = "" if pd.isna(row.get("ocr_text")) else str(row["ocr_text"])

            if len(ocr_text) < 20:
                new_rows.append(_failed_row(row))
                n_fail += 1
            else:
                result = parser.parse(ocr_text)
                if result is None:
                    new_rows.append(_failed_row(row))
                    n_fail += 1
                else:
                    new_rows.extend(_flatten_entry(row, result))
                    n_ok += 1

            if (n_ok + n_fail) % save_frequency == 0:
                _write_csv(existing_df, new_rows, output_csv, incremental=True)

    except KeyboardInterrupt:
        logger.warning("  Interrupted — saving progress")
        _write_csv(existing_df, new_rows, output_csv, incremental=False)
        raise

    result_df = _write_csv(existing_df, new_rows, output_csv, incremental=False)
    logger.info(f"  Done: {n_ok} parsed, {n_fail} failed → {len(result_df)} rows")
    _log_confidence(result_df)
    return result_df


def _write_csv(
    existing: Optional[pd.DataFrame],
    new_rows: list[dict],
    path: Path,
    incremental: bool,
) -> pd.DataFrame:
    parts = []
    if existing is not None:
        parts.append(existing)
    if new_rows:
        parts.append(pd.DataFrame(new_rows))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=OUTPUT_COLUMNS)
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[OUTPUT_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    if incremental:
        logger.info(f"  (incremental save: {len(df)} rows)")
    return df


def _log_confidence(df: pd.DataFrame) -> None:
    if df.empty:
        return
    counts = df.drop_duplicates("entry_img")["parse_confidence"].value_counts().to_dict()
    logger.info(f"  Confidence (per entry): {counts}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 03 — parse OCR entries with Qwen")
    ap.add_argument("--volumes", type=int, nargs="+", required=True,
                    help="Volume numbers to process (e.g. 1 2 3 4 5)")
    ap.add_argument("--model", default="Qwen/Qwen3-8B",
                    help="HuggingFace model ID (default: Qwen/Qwen3-8B)")
    ap.add_argument("--config", default="config/pipeline_config.yaml")
    ap.add_argument("--save-frequency", type=int, default=50,
                    help="Incremental CSV save every N entries (default: 50)")
    ap.add_argument("--device", default="",
                    help="Force device: cuda, mps, cpu (default: auto-detect)")
    args = ap.parse_args()

    config_path = Path(__file__).parent.parent / args.config
    config: dict = {}
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

    output_base = Path(__file__).parent.parent / config.get("output_base_dir", "output")

    logger.info("=" * 60)
    logger.info("STAGE 03 — PARSE OCR TEXT WITH QWEN")
    logger.info("=" * 60)
    logger.info(f"Model:   {args.model}")
    logger.info(f"Volumes: {args.volumes}")
    logger.info(f"Output:  {output_base}")
    logger.info("=" * 60)

    try:
        qwen = QwenParser(model_name=args.model, device=args.device or None)
    except Exception as exc:
        logger.error(f"Failed to load model: {exc}")
        return 1

    for vol in args.volumes:
        logger.info(f"\n── Volume {vol} ──────────────────────────────────")
        input_csv  = output_base / f"ocr_vol{vol}.csv"
        output_csv = output_base / f"parsed_vol{vol}.csv"
        try:
            process_volume(vol, qwen, input_csv, output_csv, args.save_frequency)
        except KeyboardInterrupt:
            logger.warning("Interrupted — progress saved.")
            break
        except Exception as exc:
            logger.error(f"Volume {vol} failed: {exc}")
            import traceback
            traceback.print_exc()

    # Merge all requested volumes into a single combined CSV.
    # Skip when only one volume was processed (e.g. HPC array job) to avoid
    # multiple tasks racing to overwrite parsed_all.csv.
    if len(args.volumes) > 1:
        parts = []
        for vol in args.volumes:
            p = output_base / f"parsed_vol{vol}.csv"
            if p.exists():
                parts.append(pd.read_csv(p, encoding="utf-8-sig"))
        if parts:
            merged = pd.concat(parts, ignore_index=True)
            merged_path = output_base / "parsed_all.csv"
            merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
            logger.info(f"\nMerged {len(merged)} total rows → {merged_path}")

    logger.info("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
