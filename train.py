"""
train.py — Train TF-IDF + Naive Bayes classifier on complaints dataset.
Run this once before starting the Flask app.
"""

import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Paths
DATA_PATH = os.path.join("data", "complaints.csv")
MODEL_DIR = "model"
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")


def train():
    # Load dataset
    print(f"Loading data from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Total samples: {len(df)}")
    print(f"  Categories: {df['category'].unique().tolist()}")

    X = df["complaint"].astype(str).values
    y = df["category"].astype(str).values

    # Train / test split with stratification so each class is represented
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    # Vectoriser — bigrams, remove English stop-words, cap vocabulary at 5 000
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        max_features=5000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Classifier — Laplace smoothing alpha=0.5
    clf = MultinomialNB(alpha=0.5)
    clf.fit(X_train_tfidf, y_train)

    # Evaluation
    y_pred = clf.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Persist model artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, CLASSIFIER_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Model saved     : {CLASSIFIER_PATH}")
    print(f"Vectorizer saved: {VECTORIZER_PATH}")


if __name__ == "__main__":
    train()
