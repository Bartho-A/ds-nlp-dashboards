import json
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import joblib

st.set_page_config(page_title="GoEmotions Dashboard", layout="wide")
BASE = Path(__file__).parent
ART = BASE/"artifacts"

@st.cache_resource
def load_model():
    return joblib.load(ART/"model.joblib")

@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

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
LABELS=['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']

st.title("GoEmotions Multi-label Emotion Dashboard")
st.caption("TF-IDF + One-vs-Rest Logistic Regression | 28 emotions | threshold=0.35")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Unique texts", f"{metrics['rows_unique']:,}")
c2.metric("Micro-F1", f"{metrics['micro_f1']:.3f}")
c3.metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
c4.metric("Hamming loss", f"{metrics['hamming_loss']:.3f}")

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
