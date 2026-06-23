# 📰 Fake News Detector

An NLP + Machine Learning web app that classifies news text as **REAL** or **FAKE**,
built with Python, Scikit-learn, NLTK, and Streamlit.

## Features
- Text preprocessing pipeline: cleaning, stopword removal, lemmatization (NLTK)
- TF-IDF vectorization (unigrams + bigrams) for feature extraction
- Choice of classifier: Logistic Regression or Linear SVM
- Interactive dashboard: paste any article/headline and get an instant prediction with confidence score
- Model performance tab: accuracy, confusion matrix, full classification report
- Swappable dataset — works with the included starter dataset or any larger CSV (e.g. Kaggle Fake/Real News dataset)

## Tech Stack
Python · Streamlit · Scikit-learn · NLTK · Pandas · Matplotlib · Seaborn

## Project Structure
```
fake_news_detector/
├── app.py                  # Streamlit app (UI + model pipeline)
├── generate_dataset.py     # Generates a starter labeled dataset
├── requirements.txt
├── dataset/
│   └── news.csv            # text, label (0 = real, 1 = fake)
└── README.md
```

## Setup & Run

1. **Clone/download this folder**, then create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate the starter dataset** (already included, but you can regenerate it):
   ```bash
   python generate_dataset.py
   ```

4. **Run the app:**
   ```bash
   streamlit run app.py
   ```

5. Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Using a Larger / Real Dataset
The included `dataset/news.csv` is a synthetic starter set so the app works
immediately. For stronger, resume-worthy accuracy numbers:

1. Download the **Kaggle Fake and Real News Dataset** (or any labeled news CSV).
2. Format it with two columns: `text` and `label` (`0` = real, `1` = fake).
3. Replace `dataset/news.csv` with it.
4. Delete any cached model (the app auto-retrains via `st.cache_resource` on first
   run after a dataset change — just restart the app).

## Deploying (so you can link a live demo on your resume)
Push this folder to a GitHub repo, then deploy free on **Streamlit Community Cloud**:
1. Go to streamlit.io/cloud → "New app" → connect your GitHub repo
2. Set the main file to `app.py`
3. Deploy — you'll get a public URL like your Resume Analyzer

## How It Works (Pipeline)
1. **Clean text** — lowercase, strip URLs/HTML/punctuation/numbers
2. **Remove stopwords + lemmatize** using NLTK
3. **Vectorize** with TF-IDF (top 5,000 features, unigrams + bigrams)
4. **Classify** with Logistic Regression or Linear SVM
5. **Evaluate** with accuracy, precision/recall/F1, and a confusion matrix
