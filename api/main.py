"""REST API for ticket triage (FastAPI).

Run:  uvicorn api.main:app --reload     then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ticket_intel import __version__, real_intents
from ticket_intel.pipeline import DEFAULT_ARTIFACTS, TicketIntelligence

app = FastAPI(title="Support Ticket Intelligence API", version=__version__,
              description="Classify, prioritise, route and draft replies for customer-support tickets.")


class TicketIn(BaseModel):
    description: str = Field(..., min_length=3, examples=["I was charged twice for my order, please refund"])
    subject: str = ""
    customer_tier: str = "Standard"
    channel: str = "Email"
    with_llm: bool = False
    n_similar: int = Field(3, ge=0, le=10)


class BatchIn(BaseModel):
    tickets: list[TicketIn] = Field(..., max_length=1000)


@lru_cache(maxsize=1)
def engine() -> TicketIntelligence:
    if not DEFAULT_ARTIFACTS.exists():
        from ticket_intel.train import main as train_main
        train_main(["--no-figures"])
    return TicketIntelligence.load(DEFAULT_ARTIFACTS)


@app.get("/health")
def health() -> dict:
    e = engine()
    return {"status": "ok", "version": __version__, "llm_available": e.llm.available,
            "category_model": e.a.get("category_model_name")}


@app.post("/v1/tickets/analyze")
def analyze(t: TicketIn) -> dict:
    r = engine().analyze(t.description, subject=t.subject, customer_tier=t.customer_tier,
                         channel=t.channel, with_llm=t.with_llm, n_similar=t.n_similar)
    return r.to_dict()


@app.post("/v1/tickets/batch")
def batch(b: BatchIn) -> list[dict]:
    import pandas as pd
    df = pd.DataFrame([t.model_dump(exclude={"with_llm", "n_similar"}) for t in b.tickets])
    out = engine().analyze_batch(df)
    cols = ["pred_category", "category_confidence", "pred_priority", "pred_sentiment", "routed_team",
            "sla_breach_risk", "escalation_score", "signals"]
    return out[cols].to_dict(orient="records")


class MessagesIn(BaseModel):
    messages: list[str] = Field(..., min_length=1, max_length=1000,
                                examples=[["Why was I charged twice for the same payment?"]])


@lru_cache(maxsize=1)
def intent_model() -> real_intents.IntentModel:
    return real_intents.load_or_train()


@app.post("/v1/intents")
def intents(body: MessagesIn) -> list[dict]:
    """Banking intent per message, with ``needs_human`` set when the model is not confident enough."""
    return [asdict(p) for p in intent_model().predict(body.messages)]
