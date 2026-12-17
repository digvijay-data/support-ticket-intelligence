"""Text normalisation shared by training and inference."""

from __future__ import annotations

import re

import pandas as pd

_ABBREVIATIONS = {
    "pls": "please", "plz": "please", "u": "you", "r": "are", "ur": "your",
    "bcoz": "because", "msg": "message", "recvd": "received", "acct": "account",
    "thx": "thanks", "asap": "as soon as possible", "otp": "otp",
}

_ORDER_RE = re.compile(r"\bsn\d{5,}\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"\b(?:rs\.?|inr|₹)\s?\d[\d,]*(?:\.\d+)?", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+\b")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE_RE = re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b")
_NON_ALNUM_RE = re.compile(r"[^a-z_\s!?]")
_SPACE_RE = re.compile(r"\s+")


def mask_pii(text: str) -> str:
    """Replace emails and Indian phone numbers with placeholders.

    Used before any text is sent to an external LLM.
    """
    text = _EMAIL_RE.sub("[EMAIL]", text)
    return _PHONE_RE.sub("[PHONE]", text)


def clean_text(text: str) -> str:
    """Lowercase, mask entities (order ids, money, numbers) and expand SMS abbreviations."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = _EMAIL_RE.sub(" _email_ ", t)
    t = _ORDER_RE.sub(" _orderid_ ", t)
    t = _MONEY_RE.sub(" _amount_ ", t)
    t = _NUM_RE.sub(" _num_ ", t)
    t = _NON_ALNUM_RE.sub(" ", t)
    words = [_ABBREVIATIONS.get(w, w) for w in t.split()]
    return _SPACE_RE.sub(" ", " ".join(words)).strip()


def combine_fields(subject: str | None, description: str | None) -> str:
    return f"{subject or ''}. {description or ''}".strip(". ")


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add model-ready columns to a raw ticket frame (returns a copy)."""
    out = df.copy()
    out["text"] = [combine_fields(s, d) for s, d in zip(out["subject"], out["description"])]
    out["clean_text"] = out["text"].map(clean_text)
    out["n_words"] = out["description"].fillna("").str.split().str.len()
    out["n_exclaim"] = out["description"].fillna("").str.count("!")
    if "created_at" in out:
        ts = pd.to_datetime(out["created_at"])
        out["hour"] = ts.dt.hour
        out["weekday"] = ts.dt.day_of_week
        out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    return out
