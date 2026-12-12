"""Train, evaluate and use the ticket classifiers.

Two models are trained on the same TF-IDF features:
  * category  - which team should handle the ticket
  * priority  - high / medium / low
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import clean_text


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


@dataclass
class EvalResult:
    target: str
    accuracy: float
    macro_f1: float
    report: str
    confusion: pd.DataFrame


def train_and_evaluate(df: pd.DataFrame, target: str, seed: int = 42) -> tuple[Pipeline, EvalResult]:
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df[target], test_size=0.2, random_state=seed, stratify=df[target]
    )
    model = build_pipeline()
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    labels = sorted(df[target].unique())
    result = EvalResult(
        target=target,
        accuracy=accuracy_score(y_test, preds),
        macro_f1=f1_score(y_test, preds, average="macro"),
        report=classification_report(y_test, preds, digits=3, zero_division=0),
        confusion=pd.DataFrame(confusion_matrix(y_test, preds, labels=labels), index=labels, columns=labels),
    )
    # Refit on all data for the saved model, after measuring on the held-out split.
    model.fit(df["text"], df[target])
    return model, result


class TicketClassifier:
    """Loads both trained models and predicts category and priority."""

    def __init__(self, category_model: Pipeline, priority_model: Pipeline):
        self.category_model = category_model
        self.priority_model = priority_model

    def predict(self, text: str) -> dict:
        cat_probs = self.category_model.predict_proba([text])[0]
        best = cat_probs.argmax()
        return {
            "category": str(self.category_model.classes_[best]),
            "confidence": round(float(cat_probs[best]), 3),
            "priority": str(self.priority_model.predict([text])[0]),
        }

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.category_model, folder / "category_model.joblib")
        joblib.dump(self.priority_model, folder / "priority_model.joblib")

    @classmethod
    def load(cls, folder: str | Path) -> "TicketClassifier":
        folder = Path(folder)
        return cls(joblib.load(folder / "category_model.joblib"), joblib.load(folder / "priority_model.joblib"))


def write_report(results: list[EvalResult], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Model evaluation", "", "Held-out test split: 20% of tickets, stratified.", ""]
    for r in results:
        lines += [
            f"## {r.target}",
            "",
            f"- Accuracy: {r.accuracy:.3f}",
            f"- Macro F1: {r.macro_f1:.3f}",
            "",
            "```",
            r.report.rstrip(),
            "```",
            "",
            "Confusion matrix (rows = actual, columns = predicted):",
            "",
            "```",
            r.confusion.to_string(),
            "```",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
