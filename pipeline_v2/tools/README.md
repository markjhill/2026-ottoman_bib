# Tools — Parse & Segmentation Review

See the **[main README](../README.md)** for the full tool reference, including:

- GUI layout and keyboard shortcuts (§4)
- Action button reference (§4)
- Corrected CSV schema (§5)
- Addendum workflow (§6)
- Multi-volume mode (§7)
- Correction database schema (§8)
- Repair utility (`repair_parsed_csv.py`) (§8)

## Files in this directory

| File | Purpose |
|------|---------|
| `review_parsed.py` | Launch script — opens the two-tab GUI |
| `parse_pane.py` | Parse Review pane (entry list, column context, form) |
| `seg_pane.py` | Segmentation Review pane |
| `cascade_ops.py` | Shared data operations (split, merge, stitch, reparse, link) |
| `repair_parsed_csv.py` | CLI utility to audit and remove ghost CSV rows |

## Quick launch

```bash
python tools/review_parsed.py --vol 1
python tools/review_parsed.py --vol 3 --model arc:lite
```
