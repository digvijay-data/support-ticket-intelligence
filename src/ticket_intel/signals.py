"""Rule-based escalation signals.

These complement the ML models with transparent, auditable flags that
support leads can trust (for example: legal threats or account takeover
must always be escalated, whatever the classifier says).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    name: str
    pattern: re.Pattern
    weight: float
    description: str


SIGNALS = [
    Signal("legal_threat", re.compile(r"consumer court|legal action|lawyer|sue\b|complaint in", re.IGNORECASE), 0.35,
           "Customer mentions legal action"),
    Signal("security_risk", re.compile(r"hack|someone else logged|unauthori[sz]ed|fraud|scam|secure it", re.IGNORECASE), 0.4,
           "Possible account takeover or fraud"),
    Signal("money_lost", re.compile(r"charged twice|debited|deducted|not received (?:my )?refund|money has not", re.IGNORECASE), 0.2,
           "Customer's money is stuck or lost"),
    Signal("repeat_contact", re.compile(r"third time|again and again|multiple times|already contacted|still not", re.IGNORECASE), 0.15,
           "Repeat contact about the same issue"),
    Signal("explicit_urgency", re.compile(r"urgent|asap|immediately|today\b|right now", re.IGNORECASE), 0.2,
           "Customer explicitly asks for urgency"),
    Signal("churn_risk", re.compile(r"delete my account|never (?:buy|order)|switch(?:ing)? to|uninstall|worst", re.IGNORECASE), 0.2,
           "Customer may churn"),
    Signal("data_privacy", re.compile(r"personal data|another customer'?s name|privacy|gdpr|dpdp", re.IGNORECASE), 0.3,
           "Personal-data or privacy concern"),
]


def detect_signals(text: str) -> list[dict]:
    """Return the escalation signals that fire on ``text``."""
    return [
        {"signal": s.name, "weight": s.weight, "description": s.description}
        for s in SIGNALS if s.pattern.search(text or "")
    ]


def escalation_score(signals: list[dict], priority_proba: dict[str, float], sentiment: float) -> float:
    """Blend ML outputs and rule signals into a single 0..1 escalation score."""
    ml = priority_proba.get("Urgent", 0) + 0.5 * priority_proba.get("High", 0)
    rules = min(sum(s["weight"] for s in signals), 0.6)
    mood = max(0.0, -sentiment) * 0.25
    return round(min(1.0, 0.55 * ml + rules + mood), 3)
