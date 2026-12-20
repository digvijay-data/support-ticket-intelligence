"""Model definitions and training routines."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from .synthetic import CATEGORIES, PRIORITIES

RANDOM_STATE = 42
META_CAT = ["customer_tier", "channel"]


def text_features(max_features: int = 40000) -> FeatureUnion:
    """Word n-grams + character n-grams: robust to typos and abbreviations."""
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features,
                                 sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 max_features=max_features, sublinear_tf=True)),
    ])


# --------------------------------------------------------------------------- category
def category_candidates() -> dict[str, Pipeline]:
    return {
        "TF-IDF + Complement NB": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("clf", ComplementNB(alpha=0.3)),
        ]),
        "TF-IDF + Logistic Regression": Pipeline([
            ("tfidf", text_features()),
            ("clf", LogisticRegression(max_iter=2000, alpha=1 / 8, class_weight="balanced")),
        ]),
        "TF-IDF (word+char) + Linear SVM": Pipeline([
            ("tfidf", text_features()),
            ("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)),
        ]),
    }


def evaluate_classifier(model, X_test, y_test, labels) -> dict:
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    latency_ms = (time.perf_counter() - t0) / max(len(X_test), 1) * 1000
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_test, pred, average="weighted"), 4),
        "latency_ms_per_ticket": round(latency_ms, 3),
        "report": classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "labels": labels,
    }


def train_category(train: pd.DataFrame, test: pd.DataFrame):
    results, fitted = {}, {}
    for name, pipe in category_candidates().items():
        t0 = time.perf_counter()
        pipe.fit(train["clean_text"], train["category"])
        res = evaluate_classifier(pipe, test["clean_text"], test["category"], CATEGORIES)
        res["train_seconds"] = round(time.perf_counter() - t0, 2)
        results[name], fitted[name] = res, pipe
    best = max(results, key=lambda k: results[k]["macro_f1"])
    return fitted[best], best, results


# --------------------------------------------------------------------------- priority
def priority_model() -> Pipeline:
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000),
         "clean_text"),
        ("meta", OneHotEncoder(handle_unknown="ignore"), META_CAT),
        ("num", StandardScaler(), ["n_words", "n_exclaim"]),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=3000, alpha=1 / 3, class_weight="balanced"))])


def train_priority(train: pd.DataFrame, test: pd.DataFrame):
    cols = ["clean_text", *META_CAT, "n_words", "n_exclaim"]
    model = priority_model().fit(train[cols], train["priority"])
    res = evaluate_classifier(model, test[cols], test["priority"], PRIORITIES)
    # Ordinal view: how often are we off by more than one level?
    order = {p: i for i, p in enumerate(PRIORITIES)}
    pred = model.predict(test[cols])
    dist = np.abs(np.array([order[p] for p in pred]) - test["priority"].map(order).to_numpy())
    res["within_one_level"] = round(float((dist <= 1).mean()), 4)
    # Recall on the most important class
    res["urgent_recall"] = round(res["report"]["Urgent"]["recall"], 4)
    return model, res


# --------------------------------------------------------------------------- sentiment
def sentiment_model() -> Pipeline:
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ("reg", Ridge(alpha=1.0))])


def sentiment_label(score: float) -> str:
    return "Negative" if score < -0.25 else "Positive" if score > 0.25 else "Neutral"


def train_sentiment(train: pd.DataFrame, test: pd.DataFrame):
    model = sentiment_model().fit(train["clean_text"], train["sentiment_score"])
    pred = np.clip(model.predict(test["clean_text"]), -1, 1)
    true_lbl = test["sentiment_score"].map(sentiment_label)
    pred_lbl = pd.Series(pred).map(sentiment_label)
    return model, {
        "mae": round(mean_absolute_error(test["sentiment_score"], pred), 4),
        "correlation": round(float(np.corrcoef(test["sentiment_score"], pred)[0, 1]), 4),
        "label_accuracy": round(accuracy_score(true_lbl, pred_lbl), 4),
    }


# --------------------------------------------------------------------------- SLA breach
SLA_FEATURES_CAT = ["category", "priority", "channel", "customer_tier"]
SLA_FEATURES_NUM = ["hour", "weekday", "is_weekend", "n_words", "has_secondary"]


def sla_model() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), SLA_FEATURES_CAT),
        ("num", "passthrough", SLA_FEATURES_NUM),
    ])
    return Pipeline([("pre", pre),
                     ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                            max_leaf_nodes=31, random_state=RANDOM_STATE))])


def add_sla_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["has_secondary"] = (out.get("secondary_category", "").fillna("") != "").astype(int) \
        if "secondary_category" in out else 0
    return out


def train_sla(train: pd.DataFrame, test: pd.DataFrame):
    train, test = add_sla_features(train), add_sla_features(test)
    cols = SLA_FEATURES_CAT + SLA_FEATURES_NUM
    model = sla_model().fit(train[cols], train["sla_breached"])
    proba = model.predict_proba(test[cols])[:, 1]
    pred = proba >= 0.5
    base_rate = float(test["sla_breached"].mean())
    return model, {
        "roc_auc": round(roc_auc_score(test["sla_breached"], proba), 4),
        "accuracy": round(accuracy_score(test["sla_breached"], pred), 4),
        "f1": round(f1_score(test["sla_breached"], pred), 4),
        "base_breach_rate": round(base_rate, 4),
    }


# --------------------------------------------------------------------------- topics & similarity
def fit_topics(texts: pd.Series, n_topics: int = 10, n_terms: int = 8):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5, stop_words="english",
                          token_pattern=r"(?u)\b[a-z][a-z]+\b")
    X = vec.fit_transform(texts)
    nmf = NMF(n_components=n_topics, random_state=RANDOM_STATE, init="nndsvda", max_iter=400)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    topics = [{"topic": i, "terms": terms[np.argsort(comp)[::-1][:n_terms]].tolist(),
               "share": round(float((W.argmax(1) == i).mean()), 4)}
              for i, comp in enumerate(nmf.components_)]
    return vec, nmf, topics


class SimilarTicketIndex:
    """Nearest-neighbour search over historical tickets (duplicate / similar-case lookup)."""

    def __init__(self, n_neighbors: int = 5):
        self.n_neighbors = n_neighbors
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.nn = NearestNeighbors(metric="cosine")
        self.meta: pd.DataFrame | None = None

    def fit(self, df: pd.DataFrame) -> SimilarTicketIndex:
        X = self.vec.fit_transform(df["clean_text"])
        self.nn.fit(X)
        keep = ["ticket_id", "subject", "description", "category", "priority", "resolution_hours"]
        self.meta = df[keep].reset_index(drop=True)
        return self

    def query(self, clean_text: str, k: int | None = None) -> list[dict]:
        k = k or self.n_neighbors
        dist, idx = self.nn.kneighbors(self.vec.transform([clean_text]), n_neighbors=k)
        out = []
        for d, i in zip(dist[0], idx[0]):
            row = self.meta.iloc[i].to_dict()
            row["similarity"] = round(1 - float(d), 3)
            out.append(row)
        return out


_STOP = ENGLISH_STOP_WORDS | {"hi", "hello", "hey", "dear", "pls", "please", "kindly", "thanks", "thank",
                              "regards", "team", "good", "morning", "help", "asap", "possible", "soon", "day", "days",
                              "namaste", "concern", "support", "worst", "pathetic", "totally", "snn", "came", "send"}


def _is_meaningful(term: str) -> bool:
    """Keep single, content-bearing words (bigrams mostly echo multi-topic noise)."""
    return " " not in term and not term.startswith("_") and term not in _STOP and len(term) > 2


def top_terms_per_class(pipe: Pipeline, n: int = 10) -> dict[str, list[str]]:
    """Explainability: strongest positive word features per category (LogReg / SVM pipelines)."""
    clf = pipe.named_steps["clf"]
    feats = pipe.named_steps["tfidf"]
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
        classes = clf.classes_
    elif hasattr(clf, "coef_"):
        coefs, classes = clf.coef_, clf.classes_
    else:
        return {}
    if isinstance(feats, FeatureUnion):
        names = np.concatenate([t.get_feature_names_out() for _, t in feats.transformer_list])
        word_n = len(feats.transformer_list[0][1].get_feature_names_out())
    else:
        names = feats.get_feature_names_out()
        word_n = len(names)
    # Ignore rare words (typos): keep words seen in at least ~25 tickets.
    word_vec = feats.transformer_list[0][1] if isinstance(feats, FeatureUnion) else feats
    idf = word_vec.idf_
    n_docs_plus1 = (1 + word_vec.min_df) * np.exp(idf.max() - 1)  # idf.max() belongs to a min_df word
    common = idf <= np.log(n_docs_plus1 / 26) + 1
    out = {}
    for c, row in zip(classes, coefs):
        word_row = np.where(common, row[:word_n], -np.inf)
        top = np.argsort(word_row)[::-1]
        out[c] = [names[i] for i in top if _is_meaningful(names[i])][:n]
    return out
