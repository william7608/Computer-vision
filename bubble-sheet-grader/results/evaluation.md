# Evaluation on synthetic photographed sheets

Sheets: 150 · questions per sheet: 30 · data: `data\synthetic`

| Difficulty | Sheets | Sheet found | Max corner error (px) | Question accuracy | Student ID exact | Sheets with exact score |
|---|---|---|---|---|---|---|
| easy | 50 | 100.0% | 0.4 (worst 0.7) | 100.0% | 100.0% | 100.0% |
| medium | 50 | 100.0% | 0.4 (worst 0.9) | 100.0% | 100.0% | 100.0% |
| hard | 50 | 96.0% | 0.2 (worst 0.5) | 99.4% | 100.0% | 91.7% |
| **all** | 150 | 98.7% | | **99.8%** | 100.0% | 97.3% |

## Accuracy by mark type

| Mark type | Expected result | Count | Correct |
|---|---|---|---|
| single | letter | 3739 | 100.0% |
| erased | new letter | 193 | 95.3% |
| blank | BLANK | 173 | 100.0% |
| multi | MULTI | 124 | 100.0% |
| faint | REVIEW | 132 | 100.0% |
| partial | REVIEW | 79 | 100.0% |

## Review flags (stretch goal)

- Flag precision: 97.4%  ·  flag recall: 100.0%
- Silent mis-grades (graded confidently but wrong): **0** of 4440 questions

## Status confusion (rows = truth, cols = predicted)

| truth \ pred | OK | BLANK | MULTI | REVIEW |
|---|---|---|---|---|
| OK | 3923 | 0 | 0 | 9 |
| BLANK | 0 | 173 | 0 | 0 |
| MULTI | 0 | 0 | 124 | 0 |
| REVIEW | 0 | 0 | 0 | 211 |
