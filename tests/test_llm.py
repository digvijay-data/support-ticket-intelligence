from types import SimpleNamespace

from ticket_intel.llm import LLMAssistant, TicketInsight, rule_based_insight


def test_rule_based_insight_valid():
    ins = rule_based_insight("Money deducted but order failed. Very bad.", "Billing & Payments", "Urgent", -0.7,
                             [{"signal": "legal_threat", "description": "Customer mentions legal action"}])
    assert isinstance(ins, TicketInsight)
    assert ins.next_actions[0].startswith("Escalate")
    assert "apologise" in ins.suggested_reply


def test_llm_success_path_uses_structured_output():
    fake = TicketInsight(summary="s", customer_intent="i", root_cause_hypothesis="r", next_actions=["a"],
                         suggested_reply="hello", tone="calm")
    llm = LLMAssistant()
    calls = {}

    def parse(**kw):
        calls.update(kw)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=fake)

    llm.client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    ins, src = llm.analyze("call me at 9876543210", "Technical Issue", "Low", 0.0)
    assert src == "llm" and ins == fake
    assert calls["output_format"] is TicketInsight
    assert "9876543210" not in calls["messages"][0]["content"]  # PII masked before sending


def test_llm_falls_back_on_error():
    llm = LLMAssistant()

    def boom(**kw):
        raise ConnectionError("offline")

    llm.client = SimpleNamespace(messages=SimpleNamespace(parse=boom))
    _ins, src = llm.analyze("app crash", "Technical Issue", "Low", 0.0)
    assert src == "rules" and "ConnectionError" in llm.last_error


def test_llm_falls_back_on_refusal():
    llm = LLMAssistant()
    llm.client = SimpleNamespace(messages=SimpleNamespace(
        parse=lambda **kw: SimpleNamespace(stop_reason="refusal", parsed_output=None)))
    _, src = llm.analyze("x", "Technical Issue", "Low", 0.0)
    assert src == "rules"
