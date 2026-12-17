"""End-to-end inference: one object that triages a ticket."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .llm import LLMAssistant, TicketInsight
from .models import SLA_FEATURES_CAT, SLA_FEATURES_NUM, sentiment_label
from .preprocess import clean_text, combine_fields
from .signals import detect_signals, escalation_score
from .synthetic import SLA_HOURS, TEAM

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = ROOT / "models" / "artifacts.joblib"


@dataclass
class TicketAnalysis:
    category: str
    category_confidence: float
    category_top3: list[tuple[str, float]]
    priority: str
    priority_proba: dict[str, float]
    sentiment_score: float
    sentiment: str
    assigned_team: str
    sla_hours: int
    sla_breach_risk: float
    escalation_score: float
    signals: list[dict]
    similar_tickets: list[dict] = field(default_factory=list)
    insight: dict | None = None
    insight_source: str = "none"

    def to_dict(self) -> dict:
        return asdict(self)


class TicketIntelligence:
    def __init__(self, artifacts: dict, llm: LLMAssistant | None = None):
        self.a = artifacts
        self.llm = llm or LLMAssistant()

    @classmethod
    def load(cls, path: str | Path = DEFAULT_ARTIFACTS, llm: LLMAssistant | None = None) -> TicketIntelligence:
        return cls(joblib.load(path), llm=llm)

    # ------------------------------------------------------------------ single
    def analyze(self, description: str, subject: str = "", customer_tier: str = "Standard",
                channel: str = "Email", created_at: pd.Timestamp | None = None,
                with_llm: bool = True, n_similar: int = 3) -> TicketAnalysis:
        frame = pd.DataFrame([{"subject": subject, "description": description,
                               "customer_tier": customer_tier, "channel": channel,
                               "created_at": created_at or pd.Timestamp.now()}])
        return self._analyze_frame(frame, with_llm=with_llm, n_similar=n_similar)[0]

    # ------------------------------------------------------------------ batch
    def analyze_batch(self, df: pd.DataFrame, with_llm: bool = False) -> pd.DataFrame:
        res = self._analyze_frame(df, with_llm=with_llm, n_similar=0)
        out = df.copy()
        out["pred_category"] = [r.category for r in res]
        out["category_confidence"] = [r.category_confidence for r in res]
        out["pred_priority"] = [r.priority for r in res]
        out["pred_sentiment"] = [r.sentiment for r in res]
        out["pred_sentiment_score"] = [r.sentiment_score for r in res]
        out["routed_team"] = [r.assigned_team for r in res]
        out["sla_breach_risk"] = [r.sla_breach_risk for r in res]
        out["escalation_score"] = [r.escalation_score for r in res]
        out["signals"] = [", ".join(s["signal"] for s in r.signals) for r in res]
        return out

    # ------------------------------------------------------------------ internals
    def _analyze_frame(self, frame: pd.DataFrame, with_llm: bool, n_similar: int) -> list[TicketAnalysis]:
        f = frame.copy()
        for col, default in (("subject", ""), ("customer_tier", "Standard"), ("channel", "Email")):
            if col not in f:
                f[col] = default
            f[col] = f[col].fillna(default)
        if "created_at" not in f:
            f["created_at"] = pd.Timestamp.now()
        f["text"] = [combine_fields(s, d) for s, d in zip(f["subject"], f["description"])]
        f["clean_text"] = f["text"].map(clean_text)
        f["n_words"] = f["description"].fillna("").str.split().str.len()
        f["n_exclaim"] = f["description"].fillna("").str.count("!")
        ts = pd.to_datetime(f["created_at"])
        f["hour"], f["weekday"] = ts.dt.hour, ts.dt.day_of_week
        f["is_weekend"] = (f["weekday"] >= 5).astype(int)
        f["has_secondary"] = f["clean_text"].str.contains(r"\balso\b").astype(int)

        cat_model, pri_model = self.a["category_model"], self.a["priority_model"]
        cat_proba = cat_model.predict_proba(f["clean_text"])
        cat_classes = cat_model.classes_
        pri_proba = pri_model.predict_proba(f[["clean_text", "customer_tier", "channel", "n_words", "n_exclaim"]])
        pri_classes = pri_model.classes_
        sent = np.clip(self.a["sentiment_model"].predict(f["clean_text"]), -1, 1)

        f["category"] = cat_classes[cat_proba.argmax(1)]
        f["priority"] = pri_classes[pri_proba.argmax(1)]
        sla_risk = self.a["sla_model"].predict_proba(f[SLA_FEATURES_CAT + SLA_FEATURES_NUM])[:, 1]

        results = []
        for i in range(len(f)):
            top = np.argsort(cat_proba[i])[::-1][:3]
            pdist = {c: round(float(p), 3) for c, p in zip(pri_classes, pri_proba[i])}
            sigs = detect_signals(f["text"].iloc[i])
            category, priority = f["category"].iloc[i], f["priority"].iloc[i]
            # Business rule: security / legal signals are never below High
            if any(s["signal"] in ("security_risk", "legal_threat") for s in sigs) and priority in ("Low", "Medium"):
                priority = "High"
            r = TicketAnalysis(
                category=category,
                category_confidence=round(float(cat_proba[i].max()), 3),
                category_top3=[(cat_classes[j], round(float(cat_proba[i][j]), 3)) for j in top],
                priority=priority,
                priority_proba=pdist,
                sentiment_score=round(float(sent[i]), 3),
                sentiment=sentiment_label(float(sent[i])),
                assigned_team=TEAM.get(category, "Tech Support L1"),
                sla_hours=SLA_HOURS[priority],
                sla_breach_risk=round(float(sla_risk[i]), 3),
                escalation_score=escalation_score(sigs, pdist, float(sent[i])),
                signals=sigs,
            )
            if n_similar and "similar_index" in self.a:
                r.similar_tickets = self.a["similar_index"].query(f["clean_text"].iloc[i], k=n_similar)
            if with_llm:
                insight, source = self.llm.analyze(f["text"].iloc[i], category, priority, float(sent[i]), sigs)
                r.insight, r.insight_source = insight.model_dump(), source
            results.append(r)
        return results


__all__ = ["TicketAnalysis", "TicketInsight", "TicketIntelligence"]
