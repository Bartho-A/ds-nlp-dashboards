# Romantic Text Classification (NLP)

## Problem
Classify romantic messages into intent/emotion categories (multi-class) to understand communication patterns.

## Dataset
- `romantic_dataset.csv` (14,000 rows). Fields: text, label (0-7), relationship_stage, medium, trigger.

## ETL
- Deduped, stripped text, validated labels; stratified train/test split (80/20).

## EDA
- Balanced-ish class distribution across 8 labels; text length varies by label.

## Models (TF-IDF bigrams + linear classifiers)
| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| MultinomialNB | 0.942 | 0.942 | 0.941 |
| Logistic Regression | 0.953 | 0.953 | 0.953 |
| LinearSVC (best) | **0.955** | **0.956** | **0.955** |

## Findings
- TF-IDF + LinearSVC performs strongly (macro-F1 ~0.96), indicating clear lexical signals per class.
- Top terms per class saved in `artifacts/top_terms.json` for interpretability.
- Next steps: try transformer fine-tuning (DistilBERT), calibrate probabilities, error analysis on confusions.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/romantic-text-classification/requirements.txt
jupyter lab Practice/romantic-text-classification/notebook.ipynb
streamlit run Practice/romantic-text-classification/app.py
```
