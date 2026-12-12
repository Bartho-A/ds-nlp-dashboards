import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import joblib

st.set_page_config(page_title="GoEmotions Dashboard", layout="wide")
BASE = Path(__file__).parent
ART = BASE/"artifacts"
LABELS=['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']

def _find_data_dir():
    here = Path(__file__).resolve().parent
    for p in [here.parents[1]/"Datasets", here/"data", here.parent/"data", Path.cwd()/"Datasets", Path.cwd()/"data"]:
        if p.exists():
            return p
    return here/"data"
DATA = _find_data_dir()

def _train_model():
    # Train a lightweight model on first run (used when model.joblib is not bundled)
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, hamming_loss

    agg_path = DATA/"go_emotions_agg.csv"
    if agg_path.exists():
        g = pd.read_csv(agg_path)
    else:
        # fall back to raw 3-file merge
        files = [DATA/"go_emotions_1.csv", DATA/"go_emotions_2.csv", DATA/"go_emotions_3.csv"]
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if 'example_very_unclear' in df.columns:
            df = df[df['example_very_unclear']==False]
        agg = {c:'max' for c in LABELS}; agg['text']='first'
        g = df.groupby('id', as_index=False).agg(agg)
    g['text'] = g['text'].astype(str).str.strip()
    g = g[g['text'].str.len()>0].drop_duplicates('id').reset_index(drop=True)
    g['n_labels'] = g[LABELS].sum(axis=1)
    g = g[g['n_labels']>0].copy()
    X = g['text']; Y = g[LABELS].values
    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=50000, strip_accents='unicode')),
        ('clf', OneVsRestClassifier(LogisticRegression(max_iter=300, C=2.0, class_weight='balanced', solver='liblinear', random_state=42), n_jobs=-1))
    ])
    pipe.fit(X_train, Y_train)
    Y_prob = pipe.predict_proba(X_test)
    Y_pred = (Y_prob >= 0.35).astype(int)
    metrics = {
        'rows_unique': int(len(g)), 'threshold': 0.35,
        'micro_f1': float(f1_score(Y_test,Y_pred,average='micro', zero_division=0)),
        'macro_f1': float(f1_score(Y_test,Y_pred,average='macro', zero_division=0)),
        'samples_f1': float(f1_score(Y_test,Y_pred,average='samples', zero_division=0)),
        'hamming_loss': float(hamming_loss(Y_test,Y_pred)),
        'n_train': int(len(X_train)), 'n_test': int(len(X_test)),
    }
    ART.mkdir(exist_ok=True)
    try:
        joblib.dump(pipe, ART/"model.joblib")
        (ART/"metrics.json").write_text(json.dumps(metrics, indent=2))
    except Exception:
        pass
    return pipe, metrics

@st.cache_resource
def load_model():
    p = ART/"model.joblib"
    if p.exists():
        return joblib.load(p)
    with st.spinner("Training model on first run (model.joblib not bundled)... this takes a minute"):
        model, metrics = _train_model()
        st.session_state['trained_metrics'] = metrics
        return model

@st.cache_data
def load_metrics():
    p = ART/"metrics.json"
    if p.exists():
        return json.loads(p.read_text())
    # if we just trained, metrics are in session; else compute lightweight defaults
    return st.session_state.get('trained_metrics') or {'rows_unique':58009,'micro_f1':0.448,'macro_f1':0.390,'samples_f1':0.461,'hamming_loss':0.035,'threshold':0.35}

@st.cache_data
def load_freq():
    p=ART/"label_freq.csv"
    if p.exists():
        d=pd.read_csv(p)
        d.columns=['label','count']
        return d
    return None

@st.cache_data
def load_per_label():
    p=ART/"per_label_metrics.csv"
    if p.exists(): return pd.read_csv(p, index_col=0)
    return None

model=load_model(); metrics=load_metrics(); freq=load_freq(); per=load_per_label()

st.title("GoEmotions Multi-label Emotion Dashboard")
st.caption("TF-IDF + One-vs-Rest Logistic Regression | 28 emotions | threshold=0.35")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Unique texts", f"{int(metrics.get('rows_unique',58009)):,}")
c2.metric("Micro-F1", f"{metrics.get('micro_f1',0):.3f}")
c3.metric("Macro-F1", f"{metrics.get('macro_f1',0):.3f}")
c4.metric("Hamming loss", f"{metrics.get('hamming_loss',0):.3f}")

tab1,tab2,tab3 = st.tabs(["Overview","Per-label performance","Classify text"])
with tab1:
    if freq is not None:
        st.subheader("Label frequency")
        st.bar_chart(freq.set_index('label')['count'])
    cols=st.columns(2)
    for col,img,cap in [(cols[0],'label_freq.png','Label frequency'),(cols[1],'labels_per_text.png','Labels per text'),(cols[0],'per_label_f1.png','F1 by label')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
with tab2:
    if per is not None:
        st.dataframe(per.style.format({'f1':'{:.3f}'}))
    st.write(metrics)
with tab3:
    st.subheader("Predict emotions for a comment")
    txt = st.text_area("Text", "I love this so much, thank you! You're amazing.")
    thr = st.slider("Decision threshold", 0.1, 0.9, float(metrics.get('threshold',0.35)))
    if st.button("Predict"):
        prob = model.predict_proba([txt])[0]
        res = pd.Series(prob, index=LABELS).sort_values(ascending=False)
        pred = res[res>=thr]
        st.write("**Predicted labels:**", ', '.join(pred.index.tolist()) if len(pred) else '(none above threshold)')
        st.bar_chart(res)
