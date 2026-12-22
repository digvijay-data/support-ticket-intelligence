"""Intent detection for real customer messages, with a hand-off to a human when unsure.

The ShopNest models learn from synthetic tickets. This module is trained and tested on real ones:
BANKING77 (Casanueva et al., 2020, CC BY 4.0), 13,083 messages that customers sent to a bank,
labelled with 77 intents.

    python -m ticket_intel.real_intents       # train, score the official test split, save

A wrong automatic answer costs more than a human reading the ticket. So the model reports an
estimated chance of being right, and tickets below a threshold go to a person.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "banking77"
MODEL_PATH = ROOT / "models" / "real_intents.joblib"
REPORT_PATH = ROOT / "reports" / "banking77_metrics.json"
TARGET_ACCURACY = 0.97


def load_split(split: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{split}.csv")


def readable(intent: str) -> str:
    text = intent.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def build_classifier() -> Pipeline:
    return Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        ])),
        ("clf", LinearSVC(C=1.0)),
    ])


def _rank(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order of classes per row, and the margin between the best two."""
    order = np.argsort(scores, axis=1)[:, ::-1]
    rows = np.arange(len(scores))
    return order, scores[rows, order[:, 0]] - scores[rows, order[:, 1]]


@dataclass
class IntentPrediction:
    intent: str
    confidence: float
    alternatives: list[str]
    needs_human: bool


class IntentModel:
    """Linear SVM whose top-two margin is mapped to the observed chance of being right."""

    def __init__(self, target_accuracy: float = TARGET_ACCURACY):
        self.target_accuracy = target_accuracy
        self.classifier = build_classifier()
        self.calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.threshold = 1.0

    def fit(self, texts: pd.Series, labels: pd.Series, folds: int = 5) -> IntentModel:
        texts, labels = np.asarray(texts, dtype=object), np.asarray(labels, dtype=object)
        margins, correct = np.zeros(len(texts)), np.zeros(len(texts))
        for tr, va in StratifiedKFold(folds, shuffle=True, random_state=0).split(texts, labels):
            model = build_classifier().fit(texts[tr], labels[tr])
            order, margins[va] = _rank(model.decision_function(texts[va]))
            correct[va] = model.classes_[order[:, 0]] == labels[va]
        self.calibrator.fit(margins, correct)
        # Lowest confidence at which the automated share still meets the accuracy target.
        confidence = self.calibrator.predict(margins)
        levels = np.unique(confidence)
        good = [t for t in levels if correct[confidence >= t].mean() >= self.target_accuracy]
        self.threshold = float(min(good)) if good else 1.0
        self.classifier.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> list[IntentPrediction]:
        order, margins = _rank(self.classifier.decision_function(list(texts)))
        confidence = self.calibrator.predict(margins)
        names = self.classifier.classes_
        return [IntentPrediction(names[o[0]], round(float(c), 3), [names[i] for i in o[1:3]],
                                 bool(c < self.threshold))
                for o, c in zip(order, confidence)]


def evaluate(model: IntentModel) -> dict:
    test = load_split("test")
    started = time.perf_counter()
    preds = model.predict(test["text"].tolist())
    ms = (time.perf_counter() - started) / len(test) * 1000
    right = np.array([p.intent == y for p, y in zip(preds, test["category"])])
    top3 = np.array([y in (p.intent, *p.alternatives) for p, y in zip(preds, test["category"])])
    auto = np.array([not p.needs_human for p in preds])
    # Messages from another business entirely: every one of them should reach a person.
    shop = pd.read_csv(ROOT / "data" / "tickets.csv", keep_default_na=False).sample(1000, random_state=0)
    foreign = model.predict(shop["description"].tolist())
    return {
        "dataset": "BANKING77, official split", "test_messages": len(test), "intents": int(test["category"].nunique()),
        "accuracy": round(float(right.mean()), 4), "top3_accuracy": round(float(top3.mean()), 4),
        "target_accuracy": model.target_accuracy, "threshold": round(model.threshold, 3),
        "automated_share": round(float(auto.mean()), 4), "automated_accuracy": round(float(right[auto].mean()), 4),
        "handed_off_accuracy": round(float(right[~auto].mean()), 4),
        "off_topic_handed_off": round(float(np.mean([p.needs_human for p in foreign])), 4),
        "ms_per_message": round(ms, 2),
        "curve": [{"min_confidence": round(float(t), 2),
                   "automated_share": round(float(keep.mean()), 4),
                   "accuracy": round(float(right[keep].mean()), 4)}
                  for t in np.arange(0, 1.0, 0.05)
                  if (keep := np.array([p.confidence >= t for p in preds])).any()],
    }


def load_or_train(path: Path = MODEL_PATH) -> IntentModel:
    if path.exists():
        return joblib.load(path)
    train = load_split("train")
    model = IntentModel().fit(train["text"], train["category"])
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path, compress=3)
    return model


def main() -> None:
    MODEL_PATH.unlink(missing_ok=True)
    # Import through the package so the pickle refers to ticket_intel.real_intents, not __main__.
    from ticket_intel import real_intents
    model = real_intents.load_or_train()
    metrics = evaluate(model)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
