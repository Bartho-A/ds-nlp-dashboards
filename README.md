# ds-nlp-dashboards

Batch A NLP projects (ETL → EDA → baseline/model → evaluation) with a Streamlit dashboard per project.

## Projects
| Project | Task | Dataset(s) | Best result (test) |
|---|---|---|---|
| romantic-text-classification | 8-class intent/emotion classification | romantic_dataset.csv | LinearSVC + TF-IDF Macro-F1 0.956, Acc 0.955 |
| go-emotions-multilabel-nlp | 28-emotion multi-label classification | go_emotions_1-3.csv (merged) | TF-IDF+OvR(LogReg) Micro-F1 0.448, Macro-F1 0.390, Hamming 0.035 |

## Structure
Each project folder contains:
- `notebook.ipynb` — ETL, EDA, modeling, evaluation, findings
- `app.py` — Streamlit dashboard
- `artifacts/` — metrics.json, plots, per-label/sample outputs (model.joblib excluded from git due to size; regenerate via notebook)
- `requirements.txt`, `README.md`

## Run
```bash
cd /path/to/Projects
source .venv/bin/activate
pip install -r ds-nlp-dashboards/<project>/requirements.txt

jupyter lab ds-nlp-dashboards/<project>/notebook.ipynb
streamlit run ds-nlp-dashboards/<project>/app.py
```

Datasets are expected at `../../Datasets/` relative to a project folder (i.e. the shared `Projects/Datasets` directory).
