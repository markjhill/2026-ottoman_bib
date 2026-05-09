# Ottoman Bibliography Pipeline — Version 2

End-to-end pipeline for extracting structured bibliographic metadata from
Ottoman Turkish catalogue scans. Version 2 replaces all heuristic image
splitting with YOLO-based detection at every level.

## What changed from v1

| Step | v1 | v2 |
|------|----|----|
| Spread → pages | Heuristic midpoint split | YOLO page detector |
| Page → columns | Heuristic column divider | YOLO column detector |
| Column → entries | YOLO ✅ | YOLO ✅ (same model reusable) |
| Cross-segment entries | Manual review only | Auto-detected post-OCR |
| Cross-references (BAK.) | Parsed as normal entries | Flagged with `is_cross_reference` |
| Catalogue IDs | Regex `\d{1,5}` | Regex `\d{1,5}\s*[A-Z]?` (letter suffixes) |

## Pipeline stages

```
01_segment/    Spread → page → column → entry images (YOLO × 3)
02_ocr/        Entry images → OCR text + entry segmentation
03_parse/      OCR text → structured metadata (LLM)
lib/           Shared infrastructure: correction store, cascade runner
tools/         GUI and utilities: correction review tool (tkinter prototype)
apply_llm.py   Re-parse affected entries after human corrections
```

## Correction system

Human segmentation corrections (column boundary, entry boundary, rotation) are
stored in `data/corrections.db` and applied via a cascade that re-runs only the
affected pipeline steps.  See **[tools/README.md](tools/README.md)** for the full
workflow, database schema, and API reference.

## Quick start

```bash
# 1. Extract raw spread images from PDFs
python 01_segment/extract_spreads.py --volumes 1 2 3 4 5

# 2. Sample + annotate + train (repeat for each level)
python 01_segment/sample.py   --level spreads --n 50
python 01_segment/annotate.py --images output/samples/spreads --output data/annotations/pages --class-name page
python 01_segment/train.py    --annotations data/annotations/pages --model models/page_detector.pt

python 01_segment/sample.py   --level pages --n 50
python 01_segment/annotate.py --images output/samples/pages --output data/annotations/columns --class-name column
python 01_segment/train.py    --annotations data/annotations/columns --model models/column_detector.pt

python 01_segment/sample.py   --level columns --n 50
python 01_segment/annotate.py --images output/samples/columns --output data/annotations/entries --class-name entry
python 01_segment/train.py    --annotations data/annotations/entries --model models/entry_detector.pt

# 3. Run full segmentation
python 01_segment/segment.py --level pages   --volumes 1 2 3 4 5
python 01_segment/segment.py --level columns --volumes 1 2 3 4 5
python 01_segment/segment.py --level entries --volumes 1 2 3 4 5
```

See each stage's own README for full details.

## Output structure

```
output/
└── {vol}/
    ├── spreads/     S{spread:03d}.png
    ├── pages/       V_P{spread:03d}_{L|R}.png
    ├── columns/     V_P{spread:03d}_{L|R}_{L|R}.png
    └── entries/     V_P{spread:03d}_{L|R}_{L|R}_E_{entry:05d}.png
```

Filenames are identical to v1 from `pages/` onwards — downstream OCR and
parsing scripts are compatible without changes.

## Configuration

Copy and edit `config/pipeline_config.yaml` before running.
