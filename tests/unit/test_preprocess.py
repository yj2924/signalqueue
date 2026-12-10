import pandas as pd
import pytest

from signalqueue.preprocess import (
    LABEL_INDEX,
    PRODUCT_GROUPS,
    add_model_columns,
    clean_narrative,
    is_severe,
    product_group,
    severity_flags,
)


@pytest.mark.parametrize(
    ("raw", "group"),
    [
        (
            "Credit reporting, credit repair services, or other personal consumer reports",
            "credit_reporting",
        ),
        ("Credit reporting or other personal consumer reports", "credit_reporting"),
        ("Checking or savings account", "bank_account"),
        ("Bank account or service", "bank_account"),
        ("Money transfer, virtual currency, or money service", "payments"),
        ("Payday loan, title loan, personal loan, or advance loan", "personal_loan"),
        ("  MORTGAGE ", "mortgage"),
        ("Something new", "other"),
        (None, "other"),
    ],
)
def test_product_group_handles_renamed_categories(raw, group):
    assert product_group(raw) == group


def test_clean_narrative_masks_and_amounts():
    text = "On XX/XX/XXXX they charged {$1,250.00} and did NOT refund XXXX."
    out = clean_narrative(text)
    assert "xx" not in out
    assert "amount_token" in out
    assert "did not refund" in out  # negation kept
    assert out == out.lower()
    assert clean_narrative(None) == ""


def test_severity_flags():
    flags = severity_flags("Someone opened an account using my stolen identity.")
    assert flags["fraud_or_identity_theft"]
    assert not flags["home_or_wage_loss"]
    assert severity_flags("They froze my account for 3 weeks")["account_frozen"]
    assert severity_flags("I never received my refund")["money_lost"]
    assert severity_flags("my wages are being garnished")["home_or_wage_loss"]
    assert not is_severe("The letter had a typo in my address.")


def test_add_model_columns_drops_empty_and_labels():
    df = pd.DataFrame(
        {
            "narrative": ["They refused to fix my report", "", None, "XXXX XXXX"],
            "product_group": ["credit_reporting", "mortgage", "mortgage", "payments"],
        }
    )
    out = add_model_columns(df)
    assert len(out) == 1
    assert out.loc[0, "label"] == LABEL_INDEX["credit_reporting"]
    assert out.loc[0, "label_name"] == "credit_reporting"
    assert sorted(LABEL_INDEX.values()) == list(range(len(PRODUCT_GROUPS)))
