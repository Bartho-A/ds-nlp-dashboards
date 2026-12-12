import json
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="Romantic Text Classifier", layout="wide")
BASE = Path(__file__).parent
ART = BASE/"artifacts"
def _find_data_dir():
    here = Path(__file__).resolve().parent
    candidates = [
        here.parents[1] / "Datasets",          # local: Projects/Datasets
        here / "data",                          # bundled with project
        here.parent / "data",                   # repo-level data folder
        Path.cwd() / "Datasets",
        Path.cwd() / "data",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]
DATA = _find_data_dir()

@st.cache_data
def load():
    return pd.read_csv(DATA/"romantic_dataset.csv")

@st.cache_resource
def load_model():
    p = ART/"model.joblib"
    if p.exists():
        return joblib.load(p)
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    df = load().drop_duplicates().dropna(subset=['text','label'])
    df['label']=df['label'].astype(int); df['text']=df['text'].astype(str).str.strip()
    X=df['text']; y=df['label']
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model = Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=30000)),('m',LinearSVC(random_state=42, class_weight='balanced'))])
    model.fit(X_train,y_train)
    return model

@st.cache_data
def load_metrics():
    return json.loads((ART/"metrics.json").read_text())

df=load(); model=load_model(); metrics=load_metrics()
st.title("Romantic Text Classification Dashboard")
best=metrics['best_model']
st.caption(f"Best model: {best} | Accuracy {metrics['results'][best]['accuracy']:.3f} | Macro-F1 {metrics['results'][best]['f1_macro']:.3f}")
c1,c2,c3 = st.columns(3)
c1.metric("Messages", f"{len(df):,}")
c2.metric("Classes", str(df['label'].nunique()))
c3.metric("Macro-F1", f"{metrics['results'][best]['f1_macro']:.3f}")

tab1,tab2,tab3 = st.tabs(["Overview","Performance","Classify text"])
with tab1:
    st.subheader("Class distribution")
    st.bar_chart(df['label'].value_counts().sort_index())
    st.subheader("By relationship stage / trigger")
    left,right = st.columns(2)
    left.bar_chart(df.groupby('relationship_stage')['label'].count())
    right.bar_chart(df.groupby('trigger')['label'].count())
    st.dataframe(df.head(50))
with tab2:
    st.dataframe(pd.DataFrame(metrics['results']).T.style.format('{:.3f}'))
    cols=st.columns(2)
    for col,img,cap in [(cols[0],'confusion_matrix.png','Confusion matrix'),(cols[1],'class_dist.png','Class distribution'),(cols[0],'text_len_by_label.png','Text length by label'),(cols[1],'text_len.png','Text length')]:
        p=ART/img
        if p.exists(): col.image(str(p), caption=cap, use_container_width=True)
    p=ART/'top_terms.json'
    if p.exists():
        st.subheader("Top terms per class")
        st.json(json.loads(p.read_text()))
with tab3:
    st.subheader("Classify a message")
    txt = st.text_area("Message text", "I miss you and can't wait to see you tonight")
    if st.button("Predict"):
        pred=model.predict([txt])[0]
        st.metric("Predicted label", str(pred))
        if hasattr(model,'decision_function'):
            scores=model.decision_function([txt])[0]
            if hasattr(scores,'__len__'):
                s=pd.Series(scores, index=model.classes_).sort_values(ascending=False)
                st.bar_chart(s)
        elif hasattr(model,'predict_proba'):
            proba=model.predict_proba([txt])[0]
            s=pd.Series(proba, index=model.classes_).sort_values(ascending=False)
            st.bar_chart(s)
