#!/usr/bin/env python3
"""
Stage 03 (ARC variant): Parse bibliographic entries via KCL ARC API.

Reads the OCR CSV produced by Stage 02 and sends each entry to the ARC API
(OpenAI-compatible endpoint) for structured JSON extraction.  Output schema
is identical to parse.py so downstream stages are unaffected.

Usage:
    export ARC_AI_API_KEY="sk-..."

    # OCR text mode (default)
    python 03_parse/parse_arc.py --volumes 1 --limit 50

    # Vision mode — send the entry PNG, no OCR text
    python 03_parse/parse_arc.py --volumes 1 --limit 50 --vision

    # Full run with parallelism
    python 03_parse/parse_arc.py --volumes 1 2 3 4 5 --model arc:nexus --workers 4
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

try:
    from openai import OpenAI, RateLimitError, APIStatusError, APIConnectionError, APITimeoutError
except ImportError:
    print("openai package not installed — run: pip install openai")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────

BASE_URL    = "https://api.ai.create.kcl.ac.uk/v1"
DEFAULT_MODEL = "arc:nexus"

MAX_RETRIES = 3
RETRY_DELAY = 5        # base seconds between per-request retries
CONSECUTIVE_LIMIT = 10 # consecutive failures before a long pause
CONSECUTIVE_PAUSE = 30 # seconds to wait after hitting that limit


class TransientError(Exception):
    """Raised when a request fails with a retryable error after all retries."""

# ── Output schema ─────────────────────────────────────────────────────────────
# Vision mode adds vlm_raw_text and vlm_catalogue_id over the base schema.

OUTPUT_COLUMNS = [
    "volume", "catalogue_id", "entry_type", "col_stem", "entry_img",
    "raw_ocr", "stitch_confidence", "is_stitched", "publication_index",
    "title_raw", "subtitle_raw",
    "author_raw", "translator_raw", "editor_raw", "other_contributors_raw",
    "is_cross_reference", "referenced_title_raw", "referenced_catalogue_id",
    "is_addendum", "addendum_for_id",
    "notes_raw",
    "place_of_publication", "publisher_raw", "date_raw", "date_gregorian",
    "edition_raw", "physical_description", "language", "script",
    "is_periodical", "periodical_type", "frequency_raw",
    "series_title_raw", "series_number_raw",
    "parse_confidence", "parse_notes",
]


_EMPTY_PUB: dict = {
    "edition_raw": "", "place_of_publication": "", "publisher_raw": "",
    "date_raw": "", "date_gregorian": None, "physical_description": "",
    "language": "", "script": "", "is_periodical": False,
    "periodical_type": "", "frequency_raw": "",
    "series_title_raw": "", "series_number_raw": "",
}

# ── Prompt (kept in sync with parse.py) ───────────────────────────────────────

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
    Strip it — do NOT include the catalogue number in physical_description.
    Example: "302 S. 20x14 16x9.5 2" → physical_description = "302 S. 20x14 16x9.5"

  MULTIPLE PUBLICATION BLOCKS:
  • If the entry records multiple editions/fascicles, produce one object
    per block. Implicit repetition ("– –") counts as a separate object.

  SERIES:
  • Series names follow the physical description, often as
    "Kütüphane-i X", "X Kütüphanesi", "X Serisi", or a numbered collection.
  • Only populate series_number_raw when a number is explicitly separated
    from the series title by ":" or "No." within the series phrase itself.

  LANGUAGE / SCRIPT:
  • language: "Ottoman Turkish", "French", "Arabic", "Greek", etc.
  • script:   "Ottoman" (Arabic script), "Latin", "Arabic", "Greek", etc.
  • Default: "Ottoman Turkish" / "Ottoman" unless text indicates otherwise.

═══════════════════════════════════════════════════
4. CONFIDENCE
═══════════════════════════════════════════════════

  "high"   — all important fields confidently identified, no ambiguity
  "medium" — most fields clear but at least one is uncertain or missing
  "low"    — significant uncertainty, multiple missing fields, or garbled OCR

═══════════════════════════════════════════════════
OUTPUT FORMAT
═══════════════════════════════════════════════════

Return exactly this JSON structure. Use "" for missing strings, null for
missing numbers, false for missing booleans. publications must have at
least one object. Do NOT include catalogue_id.

{{
  "title_raw": "",
  "subtitle_raw": "",
  "author_raw": "",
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
      "place_of_publication": "",
      "publisher_raw": "",
      "date_raw": "",
      "date_gregorian": null,
      "physical_description": "",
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

═══════════════════════════════════════════════════
OCR TEXT
═══════════════════════════════════════════════════

{ocr_text}

═══════════════════════════════════════════════════
RETURN JSON ONLY
═══════════════════════════════════════════════════
"""


def _build_prompt_vision() -> str:
    return """You are a specialist in reading and parsing Ottoman Turkish bibliographic catalogue entries from the Özege catalogue (Eski Harflerle Basılmış Türkçe Eserler Kataloğu).

The attached image shows a single cropped entry from a printed catalogue page. Your task has two parts:
  1. Transcribe the text exactly as printed (raw_text).
  2. Parse the transcribed text into structured JSON fields.

Return ONLY valid JSON — no explanation, no commentary.

═══════════════════════════════════════════════════
STEP 1 — TRANSCRIPTION
═══════════════════════════════════════════════════

Read the image carefully and transcribe ALL text verbatim into raw_text.
Include every word, number, punctuation mark, and symbol you can see.
Preserve the original line breaks as spaces. Do not correct OCR artefacts —
transcribe what is actually printed, even if it looks like a scanning error.

═══════════════════════════════════════════════════
STEP 2 — CATALOGUE NUMBER
═══════════════════════════════════════════════════

The catalogue number is the bare integer (1–5 digits, sometimes with a letter
suffix such as "1234A") printed at the very END of the entry, after all
physical description text. It is always the last token.

Extract it into catalogue_id as a string (e.g. "32", "1234A").
Do NOT include it in physical_description.

⚠ Cross-reference entries (BAK) have NO catalogue number — leave
catalogue_id as "".

═══════════════════════════════════════════════════
STEP 3 — ENTRY STRUCTURE
═══════════════════════════════════════════════════

Each entry follows this pattern:

  TITLE BLOCK → CONTRIBUTOR BLOCK → PUBLICATION BLOCK(S) → CATALOGUE NUMBER

Cross-reference entries begin with an ALL CAPS title followed immediately by
"BAK <other title>" and have no publication details and no catalogue number.

═══════════════════════════════════════════════════
STEP 4 — TITLE BLOCK
═══════════════════════════════════════════════════

  • The title is the ALL CAPS text at the very start of the entry.
  • title_raw ends where contributor or publication information begins.
  • subtitle_raw: parenthetical or lower-case explanatory phrase immediately
    after the title (e.g. "(Rehber ül-vuzu ves-salat)", "yani İNCİL-İ ŞERİF").
  • ⚠ A personal name is NEVER a subtitle — put it in author_raw.
  • ⚠ "TITLE - ANOTHER ALL-CAPS PHRASE" is a dual title, not a subtitle.
  • Cross-reference: "BAK <title>" → is_cross_reference=true,
    referenced_title_raw=<title>, catalogue_id="", leave publications as [{}].

═══════════════════════════════════════════════════
STEP 5 — CONTRIBUTOR BLOCK
═══════════════════════════════════════════════════

  AUTHOR — unlabelled personal name between title and first city/publisher.
    Ignore stray OCR characters around the name ("|", lone digits, etc.).
    Institutions and printing houses are NOT authors.

  PARENTHETICAL NOTES ON NAMES:
    A parenthetical element attached to a personal name is part of that name —
    keep the full form together. Do NOT split it into a separate field.
    Parentheticals serve two purposes:
      (a) Surname / family name added by the cataloguer:
          "Efdalettin (Tekiner)" → one person, author_raw = "Efdalettin (Tekiner)"
          "Rıza Tevfik (Bölükbaşı)" → author_raw = "Rıza Tevfik (Bölükbaşı)"
          "(Mehmed) İzzet" → author_raw = "(Mehmed) İzzet"
      (b) Clarifying note added by the cataloguer, e.g. "(Paşa)", "(Bey)":
          "Mustafa Hami (Paşa)" → author_raw = "Mustafa Hami (Paşa)"
    In both cases the parenthetical stays with the name. It is NEVER a
    separate contributor.

  TRANSLATOR — the pattern "X 'den Y" / "X'dan Y" / "X'ten Y" means:
    "translated into Turkish by Y, from the work by X"
      → translator_raw = Y  (the person who did the translating)
      → other_contributors_raw = "X (original author)"
    Example: "Corci Zeydan dan Hasan Bedrettin"
      → translator_raw = "Hasan Bedrettin"
      → other_contributors_raw = "Corci Zeydan (original author)"
    Example: "İvan Tourguéniev den Abdullah Zühdü"
      → translator_raw = "Abdullah Zühdü"
      → other_contributors_raw = "İvan Tourguéniev (original author)"
    Explicit labels: "tercüme", "mütercim", "çeviren", "mütercimidir".
    ⚠ The same person CANNOT appear in both author_raw and translator_raw.
      If the text suggests the same individual translated their own work,
      put them in translator_raw only and note it in parse_notes.

  EDITOR — explicit labels only: "hazırlayan", "derleyen", "neşreden",
    "tertib eden", "tab'a hazırlayan". Preserve the label with the name,
    e.g. editor_raw = "Tertib eden: Sadi".

  Multiple contributors: use "|" as delimiter within a field.

═══════════════════════════════════════════════════
STEP 6 — PUBLICATION BLOCKS
═══════════════════════════════════════════════════

Produce one object per distinct edition or physical volume.

  WHEN TO CREATE A NEW PUBLICATION OBJECT:
  • A new place / publisher / date combination signals a new edition.
  • "2. Bas.", "İkinci baskı", "Üçüncü tab'ı", etc. signal a new edition.
  • "– –" or "— —" (one or two dashes on their own line) means
    "same place and publisher as the previous block" — create a new object,
    copying place_of_publication and publisher_raw from the previous object.
    If no date follows the dashes, leave date_raw = "" (it is not shown —
    do not assume it is the same as the previous date).
  • A numbered volume ("1. Cilt", "2. Cilt") is a separate object; use
    edition_raw for the volume label (e.g. "1. Cilt").

  WHEN NOT TO CREATE A NEW OBJECT:
  • A trailing physical description line after a series of volume objects
    (e.g. "1204 S. 25x17 Resimli") applies to all volumes collectively —
    add it to the physical_description of the LAST volume object only.
    Do NOT create an extra empty publication object just for it.
  • Dimension / page / illustration data alone is never a new publication.

  PLACE AND PUBLISHER:
  • place_of_publication: city name only (first occurrence if duplicated).
  • publisher_raw: printing house / publisher name.
    Markers: "Matbaası", "Matbaa-i", "Basımevi", "Yayınevi", "Tabıhanesi",
             "Destgâhı", "Litoğrafyahanesi", "Litografya".

  DATE:
  • Preserve exact printed form in date_raw.
  • date_gregorian: integer Gregorian year, or null if uncertain.
  • Hijri → Gregorian: approx. H + 622; prefer the printed Gregorian if given.

  PHYSICAL DESCRIPTION:
  • Includes page counts ("194 S.", "69+3 S."), dimensions ("19x13"),
    plates ("32 L.E."), illustrations ("Resimli"), format notes ("Taş").
  • Single-page or broadsheet items may have only dimensions — this is valid.
  • ⚠ If the only text remaining after stripping the catalogue number is a
    bare dimension string (e.g. "14x9.5") with no page count, no plates, and
    no other physical note, and the entry has multiple publication objects,
    it almost certainly belongs to the previous publication object — do not
    create a new empty object for it.
  • Strip the catalogue number — do NOT include it here.

  SERIES:
  • "Kütüphane-i X", "X Kütüphanesi", "X Serisi", numbered collections.
  • series_number_raw only when explicitly separated by ":" or "No.".

  LANGUAGE / SCRIPT:
  • Default: language="Ottoman Turkish", script="Ottoman" (Arabic script).

═══════════════════════════════════════════════════
OUTPUT FORMAT
═══════════════════════════════════════════════════

Return exactly this JSON. Use "" for missing strings, null for missing
numbers, false for missing booleans. publications must have ≥1 object.

{
  "raw_text": "<verbatim transcription of everything visible in the image>",
  "catalogue_id": "<bare number or number+letter at end of entry>",
  "title_raw": "",
  "subtitle_raw": "",
  "author_raw": "",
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
    {
      "edition_raw": "",
      "place_of_publication": "",
      "publisher_raw": "",
      "date_raw": "",
      "date_gregorian": null,
      "physical_description": "",
      "language": "Ottoman Turkish",
      "script": "Ottoman",
      "is_periodical": false,
      "periodical_type": "",
      "frequency_raw": "",
      "series_title_raw": "",
      "series_number_raw": ""
    }
  ],
  "parse_confidence": "high",
  "parse_notes": ""
}

RETURN JSON ONLY
"""


# ── API parser ─────────────────────────────────────────────────────────────────

class ARCParser:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 4096):
        api_key = os.environ.get("ARC_AI_API_KEY", "")
        if not api_key:
            logger.error("ARC_AI_API_KEY environment variable not set")
            sys.exit(1)
        self.client     = OpenAI(base_url=BASE_URL, api_key=api_key)
        self.model      = model
        self.max_tokens = max_tokens
        logger.info(f"ARC parser ready — model: {model}, max_tokens: {max_tokens}")

    def _call(self, messages: list) -> Optional[dict]:
        """
        Send a chat completion request with retry logic.

        Retryable errors (connection drop, timeout, rate limit, 5xx):
            retried up to MAX_RETRIES times with exponential backoff.
        Non-retryable errors (4xx client errors):
            logged and returns None immediately.
        After all retries exhausted:
            raises TransientError so the caller can track consecutive failures.
        """
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                choice        = resp.choices[0]
                finish_reason = choice.finish_reason or ""
                content       = choice.message.content or ""
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                if finish_reason == "length":
                    logger.warning(
                        f"  Response truncated (finish_reason=length) — "
                        f"max_tokens={self.max_tokens} may be too low for this entry"
                    )
                    return None   # caller will retry at reduced scale or report failure
                return _extract_json(content)

            except (RateLimitError, APIConnectionError, APITimeoutError) as e:
                if attempt < MAX_RETRIES:
                    wait = RETRY_DELAY * attempt
                    logger.warning(f"  Transient error ({type(e).__name__}), retrying in {wait}s "
                                   f"(attempt {attempt}/{MAX_RETRIES})")
                    time.sleep(wait)
                else:
                    raise TransientError(str(e)) from e

            except APIStatusError as e:
                if e.status_code >= 500:
                    if attempt < MAX_RETRIES:
                        wait = RETRY_DELAY * attempt
                        logger.warning(f"  Server error {e.status_code}, retrying in {wait}s "
                                       f"(attempt {attempt}/{MAX_RETRIES})")
                        time.sleep(wait)
                    else:
                        raise TransientError(str(e)) from e
                else:
                    # 4xx — client error, not worth retrying
                    logger.error(f"  API client error {e.status_code}: {e}")
                    return None

            except Exception as e:
                if attempt < MAX_RETRIES:
                    wait = RETRY_DELAY * attempt
                    logger.warning(f"  Unexpected error ({e}), retrying in {wait}s "
                                   f"(attempt {attempt}/{MAX_RETRIES})")
                    time.sleep(wait)
                else:
                    raise TransientError(str(e)) from e

        return None  # unreachable but satisfies type checker

    def parse(self, ocr_text: str) -> Optional[dict]:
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
        return self._call(messages)

    def parse_vision(self, img_path: Path) -> Optional[dict]:
        if not img_path.exists():
            logger.warning(f"  Image not found: {img_path}")
            return None
        img_b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")
        messages = [
            {
                "role": "system",
                "content": (
                    "You extract structured JSON from Ottoman Turkish "
                    "bibliographic catalogue entries. Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                    {"type": "text", "text": _build_prompt_vision()},
                ],
            },
        ]
        return self._call(messages)

    def parse_vision_addendum(self, img_path: Path,
                              hint: str = "") -> Optional[dict]:
        """
        Like parse_vision but with an addendum-focused system prompt.
        The VLM is told explicitly that this entry is an addendum and asked
        to identify the catalogue ID(s) of the primary entry it supplements.

        hint  — optional free-text context, e.g. a list of known catalogue IDs
                 in the same volume, to help the model resolve the reference.
        """
        if not img_path.exists():
            logger.warning(f"  Image not found: {img_path}")
            return None
        img_b64 = base64.b64encode(img_path.read_bytes()).decode("utf-8")

        addendum_note = (
            "\n\nIMPORTANT — ADDENDUM ENTRY\n"
            "This image is an addendum (zeyl / ek) to an earlier catalogue entry.\n"
            "Set  is_addendum = true.\n"
            "At the BOTTOM of this image there is typically a catalogue number that\n"
            "is RIGHT-JUSTIFIED, printed in BOLD, and in a SLIGHTLY SMALLER FONT\n"
            "than the main text.  This number identifies the primary catalogue entry\n"
            "that this addendum belongs to.  Extract it and put it in\n"
            "addendum_for_id  (e.g. \"1234\" or \"1234A\").\n"
            "If no such number is visible, leave addendum_for_id as \"\" and note\n"
            "the reason in parse_notes.\n"
            "Otherwise parse the entry normally — record raw_ocr, title, author,\n"
            "edition, publication details etc. exactly as you would for any entry.\n"
        )
        if hint:
            addendum_note += f"\nContext hint from reviewer: {hint}\n"

        messages = [
            {
                "role": "system",
                "content": (
                    "You extract structured JSON from Ottoman Turkish "
                    "bibliographic catalogue entries. Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                    },
                    {"type": "text", "text": _build_prompt_vision() + addendum_note},
                ],
            },
        ]
        return self._call(messages)


# ── JSON extraction ────────────────────────────────────────────────────────────

def _extract_json(text: str) -> Optional[dict]:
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
            return None


# ── Row construction (identical logic to parse.py) ─────────────────────────────

def _flatten_entry(pipeline_row: pd.Series, llm: dict, vision: bool = False) -> list[dict]:
    base: dict = {
        "volume":                  pipeline_row["volume"],
        "catalogue_id":            pipeline_row["catalogue_id"],
        "entry_type":              pipeline_row.get("entry_type", ""),
        "col_stem":                pipeline_row.get("col_stem", ""),
        "entry_img":               pipeline_row.get("filename", ""),
        # In vision mode raw_ocr comes from the VLM transcription, not the CSV
        "raw_ocr":                 llm.get("raw_text", "") if vision else pipeline_row.get("ocr_text", ""),
        "stitch_confidence":       "" if vision else pipeline_row.get("confidence", ""),
        "is_stitched":             False if vision else bool(pipeline_row.get("is_stitched", False)),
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


def _failed_row(pipeline_row: pd.Series, vision: bool = False) -> dict:
    row: dict = {
        "volume":             pipeline_row["volume"],
        "catalogue_id":       pipeline_row["catalogue_id"],
        "entry_type":         pipeline_row.get("entry_type", ""),
        "col_stem":           pipeline_row.get("col_stem", ""),
        "entry_img":          pipeline_row.get("filename", ""),
        "raw_ocr":            "" if vision else pipeline_row.get("ocr_text", ""),
        "stitch_confidence":  "" if vision else pipeline_row.get("confidence", ""),
        "is_stitched":        False if vision else bool(pipeline_row.get("is_stitched", False)),
        "publication_index":  0,
        "is_cross_reference": False,
        "is_addendum":        False,
        "is_periodical":      False,
        "date_gregorian":     None,
        "parse_confidence":   "failed",
        "parse_notes":        "API returned no parseable JSON",
    }
    for col in OUTPUT_COLUMNS:
        row.setdefault(col, "")
    return row


# ── CSV I/O ────────────────────────────────────────────────────────────────────

def _write_csv(
    existing: Optional[pd.DataFrame],
    new_rows: list[dict],
    path: Path,
    incremental: bool = False,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    cols = columns or OUTPUT_COLUMNS
    parts = []
    if existing is not None:
        parts.append(existing)
    if new_rows:
        parts.append(pd.DataFrame(new_rows))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    for col in cols:
        if col not in df.columns:
            df[col] = ""
    df = df[cols]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    if incremental:
        logger.info(f"  (checkpoint: {len(df)} rows total)")
    return df


def _log_confidence(df: pd.DataFrame) -> None:
    if df.empty:
        return
    counts = df.drop_duplicates("entry_img")["parse_confidence"].value_counts().to_dict()
    logger.info(f"  Confidence (per entry): {counts}")


# ── Volume processing ──────────────────────────────────────────────────────────

def process_volume(
    volume: int,
    parser: ARCParser,
    input_csv: Path,
    output_csv: Path,
    save_frequency: int = 50,
    workers: int = 1,
    limit: int = 0,
    vision: bool = False,
    entries_dir: Optional[Path] = None,
) -> pd.DataFrame:
    cols = OUTPUT_COLUMNS

    existing_df: Optional[pd.DataFrame] = None
    processed: set[str] = set()
    if output_csv.exists():
        try:
            existing_df = pd.read_csv(output_csv, encoding="utf-8-sig")
            # Exclude transient errors so they are retried on the next run
            done = existing_df[existing_df["parse_confidence"] != "transient_error"]
            processed = set(done["entry_img"].dropna().astype(str))
            n_retry = len(existing_df) - len(done)
            logger.info(f"  Resuming: {len(processed)} done, {n_retry} transient errors will retry")
        except Exception as exc:
            logger.warning(f"  Could not read existing output ({exc}) — starting fresh")
            existing_df = None

    if vision:
        # Vision mode: source of truth is the filesystem, not the OCR CSV
        if entries_dir is None or not entries_dir.exists():
            logger.error(f"Entries directory not found: {entries_dir}")
            return pd.DataFrame(columns=cols)
        all_imgs = sorted(entries_dir.glob("*.png"))
        imgs_to_process = [p for p in all_imgs if p.name not in processed]
        if limit > 0:
            imgs_to_process = imgs_to_process[:limit]
        logger.info(f"  Images found: {len(all_imgs)}, to process: {len(imgs_to_process)}"
                    + (f" (capped at {limit})" if limit else ""))

        if not imgs_to_process:
            logger.info("  Nothing to do.")
            return existing_df if existing_df is not None else pd.DataFrame(columns=cols)

        new_rows: list[dict] = []
        n_ok = n_fail = n_transient = 0

        def _parse_img(img_path: Path) -> tuple[list[dict], bool]:
            """Returns (rows, transient_error)."""
            try:
                result = parser.parse_vision(img_path)
            except TransientError as e:
                logger.error(f"  Transient error for {img_path.name}: {e}")
                return ([{"volume": volume, "entry_img": img_path.name,
                          "parse_confidence": "transient_error",
                          "parse_notes": f"Server error after retries: {e}"}],
                        True)
            if result is None:
                return ([{"volume": volume, "entry_img": img_path.name,
                          "parse_confidence": "failed",
                          "parse_notes": "API returned no parseable JSON"}],
                        False)
            row: dict = {
                "volume":       volume,
                "entry_img":    img_path.name,
                "catalogue_id": str(result.get("catalogue_id", "")),
                "raw_ocr":      result.get("raw_text", ""),
                "title_raw":               result.get("title_raw", ""),
                "subtitle_raw":            result.get("subtitle_raw", ""),
                "author_raw":              result.get("author_raw", ""),
                "translator_raw":          result.get("translator_raw", ""),
                "editor_raw":              result.get("editor_raw", ""),
                "other_contributors_raw":  result.get("other_contributors_raw", ""),
                "is_cross_reference":      bool(result.get("is_cross_reference", False)),
                "referenced_title_raw":    result.get("referenced_title_raw", ""),
                "referenced_catalogue_id": result.get("referenced_catalogue_id", ""),
                "is_addendum":             bool(result.get("is_addendum", False)),
                "addendum_for_id":         result.get("addendum_for_id", ""),
                "notes_raw":               result.get("notes_raw", ""),
                "parse_confidence":        result.get("parse_confidence", ""),
                "parse_notes":             result.get("parse_notes", ""),
            }
            publications = result.get("publications") or [{}]
            rows = []
            for i, pub in enumerate(publications):
                r = dict(row)
                r["publication_index"] = i
                r.update({**_EMPTY_PUB, **pub})
                rows.append(r)
            return rows, False

        def _handle(result_rows: list[dict], transient: bool) -> None:
            nonlocal n_ok, n_fail, n_transient
            conf = result_rows[0].get("parse_confidence", "")
            if transient:
                n_transient += 1
                n_fail += 1
            elif conf == "failed":
                n_fail += 1
                n_transient = 0
            else:
                n_ok += 1
                n_transient = 0
            new_rows.extend(result_rows)
            if n_transient >= CONSECUTIVE_LIMIT:
                logger.warning(f"  {CONSECUTIVE_LIMIT} consecutive server errors — "
                               f"pausing {CONSECUTIVE_PAUSE}s")
                time.sleep(CONSECUTIVE_PAUSE)
                n_transient = 0
            if (n_ok + n_fail) % save_frequency == 0:
                _write_csv(existing_df, new_rows, output_csv, incremental=True, columns=cols)

        try:
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {pool.submit(_parse_img, p): p for p in imgs_to_process}
                    with tqdm(total=len(futures), desc=f"Vol {volume} [vision]") as pbar:
                        for fut in as_completed(futures):
                            result_rows, transient = fut.result()
                            _handle(result_rows, transient)
                            pbar.update(1)
            else:
                for img_path in tqdm(imgs_to_process, desc=f"Vol {volume} [vision]"):
                    result_rows, transient = _parse_img(img_path)
                    _handle(result_rows, transient)
        except KeyboardInterrupt:
            logger.warning("  Interrupted — saving progress")
            _write_csv(existing_df, new_rows, output_csv, columns=cols)
            raise

        result_df = _write_csv(existing_df, new_rows, output_csv, columns=cols)
        n_transient_total = len(result_df[result_df["parse_confidence"] == "transient_error"])
        logger.info(f"  Done: {n_ok} parsed, {n_fail} failed "
                    f"({n_transient_total} transient — re-run to retry) → {len(result_df)} rows")
        _log_confidence(result_df)
        return result_df

    # ── OCR text mode ─────────────────────────────────────────────────────────
    if not input_csv.exists():
        logger.error(f"Input CSV not found: {input_csv}")
        return pd.DataFrame(columns=cols)

    ocr_df = pd.read_csv(input_csv, encoding="utf-8-sig")
    logger.info(f"  Input: {len(ocr_df)} entries from {input_csv.name}")

    to_process = ocr_df[~ocr_df["filename"].isin(processed)].copy()
    if limit > 0:
        to_process = to_process.head(limit)
    logger.info(f"  To parse: {len(to_process)}" + (f" (capped at {limit})" if limit else ""))

    if to_process.empty:
        logger.info("  Nothing to do.")
        return existing_df if existing_df is not None else pd.DataFrame(columns=cols)

    new_rows: list[dict] = []
    n_ok = n_fail = 0

    def _parse_row(row: pd.Series) -> list[dict]:
        ocr_text = "" if pd.isna(row.get("ocr_text")) else str(row["ocr_text"])
        if len(ocr_text) < 20:
            return [_failed_row(row)]
        result = parser.parse(ocr_text)
        if result is None:
            return [_failed_row(row)]
        return _flatten_entry(row, result)

    try:
        rows_iter = [r for _, r in to_process.iterrows()]

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_parse_row, r): r for r in rows_iter}
                with tqdm(total=len(futures), desc=f"Vol {volume}") as pbar:
                    for fut in as_completed(futures):
                        result_rows = fut.result()
                        new_rows.extend(result_rows)
                        if result_rows[0]["parse_confidence"] == "failed":
                            n_fail += 1
                        else:
                            n_ok += 1
                        pbar.update(1)
                        if (n_ok + n_fail) % save_frequency == 0:
                            _write_csv(existing_df, new_rows, output_csv, incremental=True, columns=cols)
        else:
            for row in tqdm(rows_iter, desc=f"Vol {volume}"):
                result_rows = _parse_row(row)
                new_rows.extend(result_rows)
                if result_rows[0]["parse_confidence"] == "failed":
                    n_fail += 1
                else:
                    n_ok += 1
                if (n_ok + n_fail) % save_frequency == 0:
                    _write_csv(existing_df, new_rows, output_csv, incremental=True, columns=cols)

    except KeyboardInterrupt:
        logger.warning("  Interrupted — saving progress")
        _write_csv(existing_df, new_rows, output_csv, columns=cols)
        raise

    result_df = _write_csv(existing_df, new_rows, output_csv, columns=cols)
    logger.info(f"  Done: {n_ok} parsed, {n_fail} failed → {len(result_df)} rows")
    _log_confidence(result_df)
    return result_df


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 03 (ARC) — parse OCR entries via KCL ARC API")
    ap.add_argument("--volumes", type=int, nargs="+", required=True,
                    help="Volume numbers to process (e.g. 1 2 3 4 5)")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"ARC model alias (default: {DEFAULT_MODEL})")
    ap.add_argument("--output-dir", default="",
                    help="Override output directory (default: pipeline_v2/output/)")
    ap.add_argument("--save-frequency", type=int, default=50,
                    help="Checkpoint every N entries (default: 50)")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel API workers (default: 1; increase with caution)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Cap entries per volume for testing (default: 0 = no limit)")
    ap.add_argument("--vision", action="store_true",
                    help="Send entry PNGs instead of OCR text (VLM mode)")
    args = ap.parse_args()

    output_base = (
        Path(args.output_dir)
        if args.output_dir
        else Path(__file__).parent.parent / "output"
    )

    logger.info("=" * 60)
    logger.info("STAGE 03 (ARC) — PARSE ENTRIES VIA ARC API")
    logger.info("=" * 60)
    logger.info(f"Model:   {args.model}")
    logger.info(f"Mode:    {'vision (PNG)' if args.vision else 'OCR text'}")
    logger.info(f"Volumes: {args.volumes}")
    logger.info(f"Output:  {output_base}")
    logger.info("=" * 60)

    parser = ARCParser(model=args.model)

    for vol in args.volumes:
        logger.info(f"\n── Volume {vol} ──────────────────────────────────")
        input_csv   = output_base / f"ocr_vol{vol}.csv"
        suffix      = "vision" if args.vision else "arc"
        output_csv  = output_base / f"parsed_{suffix}_vol{vol}.csv"
        entries_dir = output_base / str(vol) / "entries"
        try:
            process_volume(
                vol, parser, input_csv, output_csv,
                save_frequency=args.save_frequency,
                workers=args.workers,
                limit=args.limit,
                vision=args.vision,
                entries_dir=entries_dir,
            )
        except KeyboardInterrupt:
            logger.warning("Interrupted — progress saved.")
            break
        except Exception as exc:
            logger.error(f"Volume {vol} failed: {exc}")
            import traceback
            traceback.print_exc()

    if len(args.volumes) > 1:
        suffix = "vision" if args.vision else "arc"
        parts = []
        for vol in args.volumes:
            p = output_base / f"parsed_{suffix}_vol{vol}.csv"
            if p.exists():
                parts.append(pd.read_csv(p, encoding="utf-8-sig"))
        if parts:
            merged = pd.concat(parts, ignore_index=True)
            merged_path = output_base / f"parsed_{suffix}_all.csv"
            merged.to_csv(merged_path, index=False, encoding="utf-8-sig")
            logger.info(f"\nMerged {len(merged)} total rows → {merged_path}")

    logger.info("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
