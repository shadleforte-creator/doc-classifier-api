"""Document type classifier: TF-IDF features and logistic regression."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "classifier.joblib"

LOW_CONFIDENCE = 0.50


def normalize(text: str) -> str:
    """Lowercase and replace every digit with 0 so amounts and dates look alike to the model."""
    return re.sub(r"\d", "0", text.lower())


def build_pipeline() -> Pipeline:
    """Unfitted pipeline: word and bigram TF-IDF into logistic regression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=150_000),
            ),
            ("clf", LogisticRegression(max_iter=2000, C=5.0)),
        ]
    )


@dataclass
class Prediction:
    """Result of classifying one document."""

    label: str
    confidence: float
    probabilities: dict[str, float]

    @property
    def is_uncertain(self) -> bool:
        return self.confidence < LOW_CONFIDENCE

    @property
    def final_label(self) -> str:
        """The label to show. Documents the model is unsure about are reported as Other."""
        return "Other" if self.is_uncertain else self.label


class DocumentClassifier:
    """Thin wrapper that loads a saved pipeline and returns friendly predictions."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "DocumentClassifier":
        return cls(joblib.load(path))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    def predict(self, text: str) -> Prediction:
        """Classify one document and return the label, confidence and all class probabilities."""
        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        best = max(range(len(classes)), key=lambda i: probs[i])
        return Prediction(
            label=classes[best],
            confidence=float(probs[best]),
            probabilities={c: float(p) for c, p in zip(classes, probs)},
        )
