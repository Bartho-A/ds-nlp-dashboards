# GoEmotions Multi-label Emotion Classification (NLP)

## Problem
Multi-label emotion classification of Reddit comments (28 emotions) for fine-grained sentiment understanding.

## Dataset
- GoEmotions (Google) merged from 3 CSVs: 211,225 rater rows -> 58,009 unique texts (after removing unclear, aggregating rater votes by id). 28 emotion labels (+ neutral).

## ETL
- Merged 3 files; removed `example_very_unclear`; aggregated multi-rater labels by `id` (max vote); dropped empty texts.

## EDA
- Label frequencies are imbalanced (neutral/approval/admiration most common; grief/relief rare).
- Average ~1.2 labels per text (multi-label).

## Model
- TF-IDF (1-2 grams, 50k features) + One-vs-Rest Logistic Regression (balanced). Threshold = 0.35.

## Results (test split)
| Metric | Value |
|---|---:|
| Micro-F1 | 0.448 |
| Macro-F1 | 0.390 |
| Samples-F1 | 0.461 |
| Hamming loss | 0.035 |

## Findings
- Stronger on frequent emotions (gratitude, love, amusement) and weaker on rare/ambiguous ones (grief, relief, realization) — classic long-tail effect.
- Linear baseline is fast and interpretable; per-label F1 in `artifacts/per_label_metrics.csv`.
- Next steps: per-label threshold tuning, class-weight/oversampling for rare labels, transformer fine-tuning (distilbert) for macro-F1 lift.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/go-emotions-multilabel-nlp/requirements.txt
jupyter lab Practice/go-emotions-multilabel-nlp/notebook.ipynb
streamlit run Practice/go-emotions-multilabel-nlp/app.py
```
