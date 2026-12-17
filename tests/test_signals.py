from ticket_intel.signals import detect_signals, escalation_score


def test_security_and_legal_signals():
    names = {s["signal"] for s in detect_signals("My account is hacked, I will go to consumer court")}
    assert {"security_risk", "legal_threat"} <= names


def test_no_signals_on_neutral_text():
    assert detect_signals("What is the warranty period for the air fryer?") == []


def test_escalation_score_bounds():
    sigs = detect_signals("hacked! urgent! consumer court! charged twice! worst")
    s = escalation_score(sigs, {"Urgent": 1.0}, -1.0)
    assert 0 <= s <= 1
    assert escalation_score([], {"Low": 1.0}, 0.5) < 0.1
