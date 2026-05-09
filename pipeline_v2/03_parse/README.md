# Stage 03 — Parse

Extracts structured bibliographic metadata from the OCR text produced in Stage 02,
using an LLM (Qwen3) to interpret each entry and populate the output schema.

---

## Usage

```bash
# All volumes (Mac GPU)
python 03_parse/parse.py --volumes 1 2 3 4 5 --device mps

# Single volume for testing; interrupt with Ctrl+C to inspect partial output
python 03_parse/parse.py --volumes 1 --device mps

# Larger model or HPC
python 03_parse/parse.py --volumes 1 2 3 4 5 --model Qwen/Qwen3-14B --device cuda
```

Resume after interruption is automatic: already-parsed entries (matched by
`entry_img` filename) are skipped. Delete the per-volume CSV to force a full re-parse.

---

## Scripts

| Script | Purpose |
|---|---|
| `parse.py` | LLM-based extraction of structured metadata → per-volume CSVs |
| `validate_ids.py` | Catalogue ID sequence validation (port from v1 `05.2a`) |

---

## Prompt notes

The LLM prompt was tested against Vol 1 entries and revised to handle:

- **"X'den Y" translation pattern** — contributor info separated from title; original
  author goes to `other_contributors_raw`, translator to `translator_raw`
- **Unlabelled personal name after title** — treated as author
- **Catalogue number noise** — trailing digits stripped from `physical_description`
- **Repeated city name** (e.g. `"Kazan Kazan Üniversitesinin Tabıhanesi"`) — first
  occurrence taken as `place_of_publication`, remainder as `publisher_raw`
- **Subtitles** — parenthetical and inline explanatory text extracted to `subtitle_raw`
- **Series** — `Kütüphane-i X` / `X Kütüphanesi` patterns extracted to `series_title_raw`

**Known edge case**: a personal name followed by an OCR-artefact colon
(e.g. `"Şakir Can :"`) may be misclassified as `subtitle_raw` rather than `author_raw`.
Rare in practice; can be caught during review.

---

## Metadata Plan

The output schema is designed in accordance with the metadata plan documented in:

> **Metadata Schema and MARC21 Crosswalk for the Özege Catalogue Dataset**
> (`../Ayse_data/Metadata Schema and MARC21 Crosswalk for the Özege Catalogue.docx`)

That document establishes the conceptual framework for modelling the Özege catalogue as a
relational bibliographic structure. The key principles that shape this stage's output are:

### Work vs. Manifestation (§2.1)
A single catalogue entry frequently records multiple publication states of the same
intellectual work — different dates, printers, dimensions, or supplementary materials.
The output therefore uses **one row per manifestation**, not one row per catalogue entry.
A `publication_index` field distinguishes manifestations within a single entry.

### Raw vs. Normalised Metadata (§2.2)
All fields extracted by the LLM preserve the **raw catalogue form** (spellings,
abbreviations, Ottoman transliterations). Normalisation and authority control are
deferred to a later stage. `_raw` suffixes mark these fields explicitly.

### Authority Control (§2.3) — deferred
Contributor authority modelling (display / expanded / normalised forms for personal
names, pseudonyms, institutional names) is outside the scope of this stage. The raw
contributor strings are captured for later resolution.

### Cross-References (§2.4)
"Bak" references are modelled as relational edges: `is_cross_reference = True`,
`referenced_title_raw`, and `referenced_catalogue_id` capture the target. Only the
BAK pattern is confirmed so far; other shorthand forms will be checked after the
full OCR pass.

### Uncertainty and Editorial Intervention (§2.5)
`parse_confidence` and `parse_notes` preserve LLM-flagged ambiguity rather than
silently flattening uncertain records.

---

## Output Schema

Output: one CSV per volume (`parsed_vol{N}.csv`), merged into `parsed_all.csv`.

### Pipeline metadata
Populated from the Stage 02 segmentation CSV. Repeated for each manifestation row.

| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `volume` | int | — | Özege catalogue volume (1–5) |
| `catalogue_id` | str | 001 (Control Number) | Özege ID; string to preserve letter suffixes (`1234A`) |
| `entry_type` | str | Leader/06–07 | `entry` / `cross_reference` / `addendum` |
| `col_stem` | str | — | Source column image filename stem |
| `entry_img` | str | — | Path to entry crop image |
| `raw_ocr` | str | — | Full raw OCR text for the entry |
| `stitch_confidence` | str | — | `ok` / `low` / `fragment` (from Stage 02) |
| `is_stitched` | bool | — | Entry spans multiple columns |
| `publication_index` | int | — | 0-based index when one entry yields multiple rows |

### LLM-extracted fields

#### Identifiers
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `catalogue_id` | str | 001 | Özege catalogue number (already in pipeline metadata; repeated for clarity) |

#### Titles (§4, MARC 245/246)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `title_raw` | str | 245 $a | Main title as it appears in the catalogue |
| `subtitle_raw` | str | 245 $b | Subtitle or explanatory title (e.g. *yani İNCİL-İ ŞERİF*) |

#### Contributors (§5, MARC 100/700)
Authority control is deferred; these capture raw catalogue forms.

| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `author_raw` | str | 100 $a / 700 $a | Raw author name(s); `\|`-delimited if multiple |
| `translator_raw` | str | 700 $a $e "translator" | Raw translator name(s) |
| `editor_raw` | str | 700 $a $e "editor" | Raw editor name(s) |
| `other_contributors_raw` | str | 700 $a | Other contributors with roles as stated |

#### Publication and Manifestation (§6, MARC 260/264)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `place_of_publication` | str | 264 $a / 260 $a | Raw place name (e.g. *İstanbul*, *Dersaadet*) |
| `publisher_raw` | str | 264 $b / 260 $b | Raw publisher/printer name |
| `date_raw` | str | 264 $c / 260 $c | Date as it appears (may be Hijri/Ottoman) |
| `date_gregorian` | int/null | 008 (Date 1) | Inferred Gregorian year; null if uncertain |
| `edition_raw` | str | 250 $a | Edition statement (e.g. *İkinci baskı*, *2. Bas.*) |

#### Extent and Materiality (§7, MARC 300)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `physical_description` | str | 300 $a $b $c | Pages, size, illustrations as stated |

#### Language and Script (§9, MARC 041/008)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `language` | str | 041 $a / 008 Lang | Language of publication |
| `script` | str | 041 / 066 | `Ottoman` / `Latin` / `Arabic` / etc. |

#### Hierarchical and Serial Structures (§8, MARC 310/490/830)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `is_periodical` | bool | Leader/07 (`s` = serial) | |
| `periodical_type` | str | Leader/07 + 022 | `newspaper` / `journal` / `magazine` / null |
| `frequency_raw` | str | 310 $a | Publication frequency as stated |
| `series_title_raw` | str | 490 $a / 830 $a | Series name if part of a series |
| `series_number_raw` | str | 490 $v / 830 $v | Number within series |

#### Cross-References (§10, MARC 787)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `is_cross_reference` | bool | 787 ind1=0 | True for "Bak" entries |
| `referenced_title_raw` | str | 787 $t | Target title |
| `referenced_catalogue_id` | str | 787 $o | Target catalogue ID if stated |

#### Addenda (§12)
Addenda appear in Vol. 5 and in appendix sections; no direct MARC equivalent.

| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `is_addendum` | bool | 583 $a (editorial note) | Editorial correction or appendix entry |
| `addendum_for_id` | str | — | Catalogue ID being supplemented |

#### Notes (MARC 500)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `notes_raw` | str | 500 $a | Any additional notes or content in the entry |

#### Parse provenance (pipeline-only)
| Column | Type | MARC21 ref | Notes |
|---|---|---|---|
| `parse_confidence` | str | — | `high` / `medium` / `low` |
| `parse_notes` | str | — | LLM comments on parsing difficulty or ambiguity |

---

## Out of Scope for This Stage

- Authority control (§2.3, §5.2): normalised/expanded personal names, pseudonym resolution
- Variant/alternative titles (§4.3, MARC 246): captured in `notes_raw` if present; formal modelling deferred
- Parallel/multilingual titles (§4.4, MARC 246 ind1=3): deferred
- Institutional/corporate body modelling (§11, MARC 110/710): publishers captured as raw strings
- Hierarchical component linking (§8.1, MARC 774/773): cüz/cilt structure noted in `notes_raw`
- Relational network construction: cross-references are captured as fields but not resolved to graph edges here
