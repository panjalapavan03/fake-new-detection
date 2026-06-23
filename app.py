"""
Fake News Detector
-------------------
A Streamlit app that classifies news text as REAL or FAKE using
TF-IDF vectorization + a classic ML classifier (Logistic Regression / Linear SVM),
with NLTK-based text preprocessing.

Run:
    streamlit run app.py
"""

import re
import string
import pickle
import os

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

NLTK_DOWNLOADS = ["stopwords", "wordnet", "omw-1.4"]
for pkg in NLTK_DOWNLOADS:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
DATASET_PATH = "dataset/news.csv"


# --------------------------------------------------------------------------------
# Text preprocessing
# --------------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/numbers/urls, remove stopwords, lemmatize."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


# --------------------------------------------------------------------------------
# Model training / loading (cached so it only runs once per session)
# --------------------------------------------------------------------------------
@st.cache_resource(show_spinner=True)
def load_or_train_model(model_choice: str):
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=["text", "label"])
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    if model_choice == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    else:
        model = LinearSVC()

    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds)

    return model, vectorizer, acc, report, cm, len(df)


# --------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------
st.title("📰 Fake News Detector")
st.caption("NLP + Machine Learning system to classify news articles as REAL or FAKE")

with st.sidebar:
    st.header("⚙️ Settings")
    model_choice = st.selectbox("Classifier", ["Logistic Regression", "Linear SVM"])
    st.markdown("---")
    st.markdown(
        "**Pipeline:** Text Cleaning → Stopword Removal → Lemmatization → "
        "TF-IDF (uni+bi-grams) → Classifier"
    )

model, vectorizer, acc, report, cm, dataset_size = load_or_train_model(model_choice)

tab1, tab2, tab3 = st.tabs(["🔍 Check News", "📊 Model Performance", "ℹ️ About"])

# ---------------- Tab 1: Prediction ----------------
with tab1:
    st.subheader("Paste a news article or headline")
    user_input = st.text_area(
        "News text",
        height=200,
        placeholder="Paste the full article text or headline here...",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        check_clicked = st.button("Analyze", type="primary", use_container_width=True)

    if check_clicked:
        if not user_input.strip():
            st.warning("Please paste some text first.")
        else:
            cleaned = clean_text(user_input)
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(vec)[0]
                confidence = max(proba) * 100
            else:
                # LinearSVC has no predict_proba; use decision_function distance as a proxy
                score = model.decision_function(vec)[0]
                confidence = min(99.0, 50 + abs(score) * 10)

            st.markdown("---")
            if pred == 1:
                st.error(f"🚨 **FAKE NEWS** — Confidence: {confidence:.1f}%")
            else:
                st.success(f"✅ **REAL NEWS** — Confidence: {confidence:.1f}%")

            with st.expander("See preprocessed text used by the model"):
                st.code(cleaned if cleaned else "(empty after cleaning)")

# ---------------- Tab 2: Performance ----------------
with tab2:
    st.subheader("Model Evaluation")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{acc*100:.2f}%")
    c2.metric("Dataset Size", f"{dataset_size} articles")
    c3.metric("Classifier", model_choice)

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"], ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)

    with colB:
        st.markdown("**Classification Report**")
        report_df = pd.DataFrame(report).transpose().round(3)
        st.dataframe(report_df, use_container_width=True)

# ---------------- Tab 3: About ----------------
with tab3:
    st.markdown("""
    ### How it works
    1. **Preprocessing** — lowercasing, URL/HTML/punctuation removal, stopword removal, lemmatization (NLTK)
    2. **Feature extraction** — TF-IDF vectorization with unigrams + bigrams (Scikit-learn)
    3. **Classification** — Logistic Regression or Linear SVM trained on labeled news data
    4. **Evaluation** — accuracy, precision/recall/F1, confusion matrix

    ### Tech stack
    Python, Streamlit, Scikit-learn, NLTK, Pandas, Matplotlib, Seaborn

    ### Notes
    This demo ships with a starter dataset (`dataset/news.csv`). For production-grade
    accuracy, replace it with a larger labeled corpus (e.g. the Kaggle Fake and Real
    News Dataset) — the pipeline works unchanged, just swap the CSV.
    """)
