# Stage 03 — Parse

Extracts structured bibliographic metadata from entry image crops produced
by Stage 02, using a Vision Language Model (VLM) accessed via the KCL ARC API.

The VLM reads each entry image directly — no OCR text is passed in. It
simultaneously transcribes what it sees and parses the structured fields.
This avoids inheriting Tesseract errors in the parsed output.

> **Why Tesseract still matters.** Stage 02 uses Tesseract to detect ALL-CAPS
> title lines and trailing catalogue numbers, which is how it segments column
> images into individual entry crops. Without that segmentation, there are no
> individual images to send to the VLM. Tesseract drives segmentation;
> the VLM drives content extraction.

---

## Scripts

| Script | Purpose |
|---|---|
| `parse_arc.py` | **Primary.** VLM-based extraction via KCL ARC API — reads entry PNGs directly |
| `parse.py` | Legacy. Local HuggingFace LLM using Tesseract OCR text as input — retained for comparison |
| `test_arc_api.py` | API connectivity and model capability tests |

---

## Usage

```bash
export ARC_AI_API_KEY="sk-..."

# Test 50 entries first
python 03_parse/parse_arc.py --volumes 1 --limit 50 --vision

# Full volume run
python 03_parse/parse_arc.py --volumes 1 --vision

# All volumes
python 03_parse/parse_arc.py --volumes 1 2 3 4 5 --vision

# With parallelism (check rate limits before increasing workers)
python 03_parse/parse_arc.py --volumes 1 2 3 4 5 --vision --workers 3
```

Resume after interruption is automatic. On restart, entries already present
in the output CSV are skipped. Entries tagged `transient_error` (server
unavailable) are **not** skipped — they are retried automatically.

---

## Model

| Alias | Underlying model | Context |
|---|---|---|
| `arc:nexus` (default) | Qwen/Qwen3.6-35B-A3B | 262 144 tokens |
| `arc:lite` | Google/Gemma4:26b | 32 768 tokens |
| `arc:nano` | Google/Gemma4:e4b | 8 192 tokens |

`arc:nexus` is preferred: largest context, best instruction-following, and
confirmed multimodal support. Override with `--model arc:lite` if needed.

---

## What the VLM does

For each entry image the model is asked to:

1. **Transcribe** — output the full text visible in the image verbatim
   into `raw_ocr`. This provides a clean OCR-equivalent from the VLM.
2. **Identify the catalogue number** — the bare integer (sometimes with a
   letter suffix, e.g. `1234A`) always printed last in the entry. Stored in
   `catalogue_id`.
3. **Parse** — extract the full structured metadata schema below.

All three steps happen in one API call.

---

## Error handling

| Error type | Behaviour |
|---|---|
| Rate limit, connection drop, timeout | Retried up to 3× with exponential backoff (5 s, 10 s, 15 s) |
| Server error (5xx) | Same retry logic |
| Client error (4xx) | Logged, entry marked `failed`, no retry |
| All retries exhausted | Entry marked `transient_error` — retried on next run |
| 10 consecutive transient errors | 30-second pause before continuing |

Entries with `parse_confidence = "transient_error"` are excluded from the
resume set, so re-running the script automatically picks them up.

---

## Prompt design notes

The vision prompt was developed iteratively against Vol 1 entries. Key rules:

- **Transcription first** — the model commits to a raw reading before parsing,
  which grounds structural decisions in what is actually visible.
- **Catalogue number** — always the last bare number in the entry; explicitly
  stripped from `physical_description`.
- **Multiple publication objects** — one object per distinct edition or physical
  volume. `– –` (em-dash repeater) inherits place/publisher from the previous
  object. A trailing shared physical description after multiple volume objects
  goes onto the last volume row only — it does not create an extra empty object.
- **Contributor attribution** — unlabelled personal name between title and first
  city name is the author. `X'den Y` / `X'dan Y` patterns identify translators.
- **Dual titles** — `TITLE - ANOTHER ALL-CAPS PHRASE` is kept intact as
  `title_raw`, not split at the dash.

---

## Output schema

Output: `output/parsed_vision_vol{N}.csv`, merged into `parsed_vision_all.csv`.
One row per publication manifestation; a single catalogue entry with multiple
editions produces multiple rows distinguished by `publication_index`.

### Provenance

| Column | Source | Notes |
|---|---|---|
| `volume` | filesystem | Özege catalogue volume (1–5) |
| `catalogue_id` | VLM | Bare number/letter-suffix at end of entry |
| `entry_img` | filesystem | Entry crop filename |
| `raw_ocr` | VLM | Verbatim transcription of the image text |
| `publication_index` | pipeline | 0-based index for multi-edition entries |
| `entry_type` | Stage 02 CSV | `normal` / `cross_ref` / `fragment` / `stitched` |
| `col_stem` | Stage 02 CSV | Source column stem (for re-cropping) |
| `stitch_confidence` | Stage 02 CSV | OCR-mode only; blank in vision mode |
| `is_stitched` | Stage 02 CSV | OCR-mode only; blank in vision mode |

### Titles (MARC 245/246)

| Column | MARC | Notes |
|---|---|---|
| `title_raw` | 245 $a | Main title as printed |
| `subtitle_raw` | 245 $b | Parenthetical or explanatory subtitle |

### Contributors (MARC 100/700)

| Column | MARC | Notes |
|---|---|---|
| `author_raw` | 100 $a | Unlabelled name between title and first city |
| `translator_raw` | 700 $a $e "translator" | Identified by `X'den Y` pattern or explicit label |
| `editor_raw` | 700 $a $e "editor" | Explicit labels only: *hazırlayan*, *derleyen* |
| `other_contributors_raw` | 700 $a | Original authors of translated works, etc. |

Multiple contributors within a field are `|`-delimited.

### Publication and manifestation (MARC 260/264)

| Column | MARC | Notes |
|---|---|---|
| `edition_raw` | 250 $a | Edition or volume statement (*2. Bas.*, *1. Cilt*) |
| `place_of_publication` | 264 $a | City name only |
| `publisher_raw` | 264 $b | Printing house or publisher |
| `date_raw` | 264 $c | As printed (may be Hijri, dual-calendar, or Ottoman) |
| `date_gregorian` | 008 Date 1 | Inferred Gregorian year; null if uncertain |
| `physical_description` | 300 | Pages, dimensions, illustrations — catalogue number stripped |

### Language and script (MARC 041/008)

| Column | MARC | Notes |
|---|---|---|
| `language` | 041 $a | Default: `Ottoman Turkish` |
| `script` | 066 | Default: `Ottoman` (Arabic script); `Latin` where applicable |

### Serials (MARC 310/490/830)

| Column | MARC | Notes |
|---|---|---|
| `is_periodical` | Leader/07 | |
| `periodical_type` | Leader/07 + 022 | `newspaper` / `journal` / `magazine` |
| `frequency_raw` | 310 $a | As stated |
| `series_title_raw` | 490 $a | *Kütüphane-i X*, *X Kütüphanesi*, etc. |
| `series_number_raw` | 490 $v | Only when separated by `:` or `No.` |

### Cross-references (MARC 787)

| Column | MARC | Notes |
|---|---|---|
| `is_cross_reference` | 787 | True for BAK entries |
| `referenced_title_raw` | 787 $t | Target title |
| `referenced_catalogue_id` | 787 $o | Target ID if stated |

### Addenda

| Column | Notes |
|---|---|
| `is_addendum` | Editorial corrections and Vol 5 appendix entries |
| `addendum_for_id` | Catalogue ID being supplemented |

### Notes (MARC 500)

| Column | Notes |
|---|---|
| `notes_raw` | Additional content in the entry not captured elsewhere |

### Parse provenance

| Column | Values | Notes |
|---|---|---|
| `parse_confidence` | `high` / `medium` / `low` / `failed` / `transient_error` | |
| `parse_notes` | str | VLM comments on ambiguity; error details for failures |

---

## Out of scope for this stage

- Authority control: contributor names are captured as raw strings
- Variant/alternative titles (MARC 246): noted in `notes_raw` if present
- Parallel/multilingual titles (MARC 246 ind1=3)
- Institutional/corporate body modelling (MARC 110/710)
- Cross-reference resolution to graph edges
