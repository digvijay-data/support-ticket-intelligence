from ticket_intel.synthetic import CATEGORIES, PRIORITIES, GeneratorConfig, generate_tickets


def test_generator_is_deterministic():
    a = generate_tickets(GeneratorConfig(n_tickets=200, seed=1))
    b = generate_tickets(GeneratorConfig(n_tickets=200, seed=1))
    assert a.equals(b)


def test_generator_schema_and_values():
    df = generate_tickets(GeneratorConfig(n_tickets=500, seed=3))
    assert len(df) == 500 and df["ticket_id"].is_unique
    assert set(df["category"]) <= set(CATEGORIES)
    assert set(df["priority"]) <= set(PRIORITIES)
    assert df["sentiment_score"].between(-1, 1).all()
    assert df["csat"].between(1, 5).all()
    assert (df["resolution_hours"] > 0).all()
