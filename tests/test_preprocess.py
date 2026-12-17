from ticket_intel.preprocess import clean_text, mask_pii


def test_clean_text_masks_entities():
    out = clean_text("Rs 2,999 debited twice for order SN1234567, pls help!!")
    assert "_amount_" in out and "_orderid_" in out
    assert "please" in out  # abbreviation expanded
    assert "2999" not in out


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""


def test_mask_pii():
    out = mask_pii("Call me on +91 9876543210 or mail a.b@example.com")
    assert "[PHONE]" in out and "[EMAIL]" in out
    assert "9876543210" not in out
