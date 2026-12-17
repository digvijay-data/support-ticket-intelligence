"""Train every model, write metrics + figures, and save one artifact bundle.

Usage:  python -m ticket_intel.train  [--n-tickets 8000] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from . import plots
from .models import (
    SimilarTicketIndex,
    fit_topics,
    top_terms_per_class,
    train_category,
    train_priority,
    train_sentiment,
    train_sla,
)
from .preprocess import prepare_frame
from .synthetic import GeneratorConfig, generate_tickets

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "tickets.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def load_or_generate(path: Path = DATA, n: int = 8000, seed: int = 42) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, parse_dates=["created_at"], keep_default_na=False)
    df = generate_tickets(GeneratorConfig(n_tickets=n, seed=seed))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-tickets", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    raw = load_or_generate(n=args.n_tickets, seed=args.seed)
    df = prepare_frame(raw)
    train, test = train_test_split(df, test_size=0.2, random_state=args.seed, stratify=df["category"])
    print(f"Loaded {len(df):,} tickets  (train {len(train):,} / test {len(test):,})")

    cat_model, best_name, cat_results = train_category(train, test)
    print(f"Category: best = {best_name}  macro-F1 = {cat_results[best_name]['macro_f1']}")
    pri_model, pri_res = train_priority(train, test)
    print(f"Priority: macro-F1 = {pri_res['macro_f1']}  within-one-level = {pri_res['within_one_level']}")
    sent_model, sent_res = train_sentiment(train, test)
    print(f"Sentiment: MAE = {sent_res['mae']}  r = {sent_res['correlation']}")
    sla_model_, sla_res = train_sla(train, test)
    print(f"SLA breach: ROC-AUC = {sla_res['roc_auc']}")
    _, _, topics = fit_topics(df["clean_text"])
    index = SimilarTicketIndex().fit(df)

    # Refit the chosen category model on all data for the shipped artifact
    final_cat = cat_model.fit(df["clean_text"], df["category"])
    terms = top_terms_per_class(final_cat)

    MODELS.mkdir(exist_ok=True)
    joblib.dump({
        "category_model": final_cat, "category_model_name": best_name,
        "priority_model": pri_model, "sentiment_model": sent_model, "sla_model": sla_model_,
        "similar_index": index, "topics": topics, "top_terms": terms,
    }, MODELS / "artifacts.joblib", compress=3)

    def slim(r: dict) -> dict:
        return {k: v for k, v in r.items() if k not in ("report", "confusion_matrix", "labels")}

    metrics = {
        "dataset": {"n_tickets": len(df), "n_train": len(train), "n_test": len(test),
                    "categories": int(df["category"].nunique())},
        "category": {"best_model": best_name, "models": {k: slim(v) for k, v in cat_results.items()},
                     "per_class": {c: {m: round(v, 4) for m, v in r.items()}
                                   for c, r in cat_results[best_name]["report"].items()
                                   if c in cat_results[best_name]["labels"]}},
        "priority": slim(pri_res),
        "sentiment": sent_res,
        "sla_breach": sla_res,
        "topics": topics,
        "top_terms": terms,
        "train_seconds_total": round(time.perf_counter() - t0, 1),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if not args.no_figures:
        figs = REPORTS / "figures"
        plots.category_distribution(df, figs / "category_distribution.png")
        plots.model_comparison(cat_results, figs / "model_comparison.png")
        plots.confusion(cat_results[best_name], figs / "category_confusion_matrix.png",
                        "Category classifier: confusion matrix (test set)")
        plots.confusion(pri_res, figs / "priority_confusion_matrix.png",
                        "Priority model: confusion matrix (test set)")
        plots.per_class_f1(cat_results[best_name], figs / "per_class_f1.png")
        plots.sla_by_priority_channel(df, figs / "sla_breach_heatmap.png")
        plots.monthly_volume(df, figs / "monthly_volume.png")
    print(f"Done in {metrics['train_seconds_total']} s -> {MODELS / 'artifacts.joblib'}")
    return metrics


if __name__ == "__main__":
    main()
