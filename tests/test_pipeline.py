import pandas as pd
import pytest

CASES = [
    ("I was charged twice, Rs 999 debited two times from my UPI", "Billing & Payments"),
    ("Tracking shows delivered but I never received the package", "Shipping & Delivery"),
    ("I cannot log in, it says invalid password even after reset", "Account & Login"),
    ("It would be great if you could add dark mode in the app", "Feature Request"),
    ("I returned the shoes 10 days ago but no refund yet", "Refund & Returns"),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_category_predictions(engine, text, expected):
    assert engine.analyze(text, with_llm=False, n_similar=0).category == expected


def test_analysis_shape(engine):
    r = engine.analyze("App keeps crashing on checkout page!!", channel="Chat", with_llm=True)
    d = r.to_dict()
    assert 0 <= d["category_confidence"] <= 1
    assert abs(sum(d["priority_proba"].values()) - 1) < 0.01
    assert d["sentiment"] in {"Negative", "Neutral", "Positive"}
    assert len(d["similar_tickets"]) == 3
    assert d["insight_source"] == "rules"  # offline fallback
    assert "Team ShopNest" in d["insight"]["suggested_reply"]


def test_security_ticket_is_never_low_priority(engine):
    r = engine.analyze("someone else logged into my account. secure it", customer_tier="Free", with_llm=False)
    assert r.priority in {"High", "Urgent"}
    assert any(s["signal"] == "security_risk" for s in r.signals)


def test_batch(engine):
    df = pd.DataFrame({"description": ["refund not received", "love the app, add dark mode"]})
    out = engine.analyze_batch(df)
    assert len(out) == 2
    assert {"pred_category", "pred_priority", "escalation_score"} <= set(out.columns)
