# Evaluation on synthetic photographed sheets

Sheets: 30 · questions per sheet: 30 · data: `data\test`

| Difficulty | Sheets | Sheet found | Max corner error (px) | Question accuracy | Student ID exact | Sheets with exact score |
|---|---|---|---|---|---|---|
| easy | 10 | 100.0% | 0.4 (worst 0.6) | 100.0% | 100.0% | 100.0% |
| medium | 10 | 100.0% | 0.4 (worst 0.7) | 100.0% | 100.0% | 100.0% |
| hard | 10 | 100.0% | 0.2 (worst 0.3) | 100.0% | 100.0% | 100.0% |
| **all** | 30 | 100.0% | | **100.0%** | 100.0% | 100.0% |

## Accuracy by mark type

| Mark type | Expected result | Count | Correct |
|---|---|---|---|
| single | letter | 759 | 100.0% |
| erased | new letter | 35 | 100.0% |
| blank | BLANK | 31 | 100.0% |
| multi | MULTI | 30 | 100.0% |
| faint | REVIEW | 23 | 100.0% |
| partial | REVIEW | 22 | 100.0% |

## Review flags (stretch goal)

- Flag precision: 100.0%  ·  flag recall: 100.0%
- Silent mis-grades (graded confidently but wrong): **0** of 900 questions

## Status confusion (rows = truth, cols = predicted)

| truth \ pred | OK | BLANK | MULTI | REVIEW |
|---|---|---|---|---|
| OK | 794 | 0 | 0 | 0 |
| BLANK | 0 | 31 | 0 | 0 |
| MULTI | 0 | 0 | 30 | 0 |
| REVIEW | 0 | 0 | 0 | 45 |
