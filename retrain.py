"""
retrain.py — Merge original CSV data with resolved tickets from the DB,
then retrain and overwrite the saved model artifacts.
"""

import os
import sqlite3
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = os.path.join("data", "complaints.csv")
DB_PATH = "complaints.db"
MODEL_DIR = "model"
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")


def retrain():
    # Load original labelled dataset
    print(f"Loading original data from {DATA_PATH} ...")
    df_original = pd.read_csv(DATA_PATH)[["complaint", "category"]]
    print(f"  Original samples: {len(df_original)}")

    # Load resolved tickets from the database (human-verified labels)
    df_db = pd.DataFrame(columns=["complaint", "category"])
    if os.path.exists(DB_PATH):
        with sqlite3.connect(DB_PATH) as conn:
            df_db = pd.read_sql_query(
                "SELECT complaint, category FROM tickets WHERE status = 'resolved'",
                conn,
            )
        print(f"  Resolved tickets from DB: {len(df_db)}")
    else:
        print("  No database found — skipping resolved tickets.")

    # Merge and deduplicate
    df_merged = (
        pd.concat([df_original, df_db], ignore_index=True)
        .dropna(subset=["complaint", "category"])
        .drop_duplicates(subset=["complaint"])
    )
    total_samples = len(df_merged)
    print(f"  Total training samples after merge: {total_samples}")

    X = df_merged["complaint"].astype(str).values
    y = df_merged["category"].astype(str).values

    # Retrain from scratch on the full merged dataset
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=5000,
    )
    X_tfidf = vectorizer.fit_transform(X)

    clf = MultinomialNB(alpha=0.5)
    clf.fit(X_tfidf, y)

    # Overwrite existing model files
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, CLASSIFIER_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"Retrained model saved     : {CLASSIFIER_PATH}")
    print(f"Retrained vectorizer saved: {VECTORIZER_PATH}")
    print(f"Retraining complete. Used {total_samples} total samples.")


if __name__ == "__main__":
    retrain()
