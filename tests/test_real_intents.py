import json

import numpy as np
import pytest

from ticket_intel import real_intents


@pytest.fixture(scope="module")
def model():
    return real_intents.load_or_train()


def test_official_split_sizes():
    train, test = real_intents.load_split("train"), real_intents.load_split("test")
    assert (len(train), len(test), train["category"].nunique()) == (10003, 3080, 77)
    assert not set(train["text"]) & set(test["text"])


def test_quality_gate_on_real_messages(model):
    m = real_intents.evaluate(model)
    assert m["accuracy"] >= 0.90
    assert m["automated_share"] >= 0.80
    assert m["automated_accuracy"] >= 0.96
    assert m["handed_off_accuracy"] < m["automated_accuracy"]


def test_published_report_matches_model(model):
    report = json.loads(real_intents.REPORT_PATH.read_text())
    assert report["accuracy"] == pytest.approx(real_intents.evaluate(model)["accuracy"], abs=0.005)


def test_clear_message_is_automated_and_vague_one_is_not(model):
    clear, vague = model.predict(["Why was I charged twice for the same payment?", "It is not working"])
    assert clear.intent == "transaction_charged_twice" and not clear.needs_human
    assert vague.needs_human


def test_confidence_rises_with_margin(model):
    values = model.calibrator.predict(np.linspace(0, 2, 50))
    assert np.all(np.diff(values) >= 0)
