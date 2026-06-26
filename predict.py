"""
predict.py — Load trained model and classify a complaint text.
"""

import os
import joblib

MODEL_DIR = "model"
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

# Module-level cache so models are loaded only once per process
_clf = None
_vectorizer = None

CONFIDENCE_THRESHOLD = 0.75


def _load_models():
    """Load models from disk into module-level cache."""
    global _clf, _vectorizer
    if _clf is None or _vectorizer is None:
        if not os.path.exists(CLASSIFIER_PATH) or not os.path.exists(VECTORIZER_PATH):
            raise FileNotFoundError(
                "Model files not found. Please run train.py first."
            )
        _clf = joblib.load(CLASSIFIER_PATH)
        _vectorizer = joblib.load(VECTORIZER_PATH)


def predict_complaint(text: str) -> dict:
    """
    Classify a complaint string and return a structured result.

    Returns:
        {
            "category":     str   — predicted department,
            "confidence":   float — top-class probability (0–1, 3 d.p.),
            "all_probs":    dict  — {category: probability} for every class,
            "needs_review": bool  — True when confidence < CONFIDENCE_THRESHOLD,
        }
    """
    _load_models()

    text_tfidf = _vectorizer.transform([text])
    proba = _clf.predict_proba(text_tfidf)[0]
    classes = _clf.classes_

    category_index = proba.argmax()
    category = classes[category_index]
    confidence = round(float(proba[category_index]), 3)

    all_probs = {cls: round(float(p), 3) for cls, p in zip(classes, proba)}

    return {
        "category": category,
        "confidence": confidence,
        "all_probs": all_probs,
        "needs_review": confidence < CONFIDENCE_THRESHOLD,
    }
