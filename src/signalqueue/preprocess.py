"""Preprocessing: consolidated product groups, light narrative cleaning, severity flags.

The CFPB renamed its product categories several times (2017, 2022, 2024), so the raw
`product` field is mapped to stable product groups before any modelling.

Narrative cleaning is deliberately light: negations ("not", "never", "didn't") and
punctuation stay, because "they did not refund" and "they refunded" are different problems.
Only CFPB redaction masks (XXXX) and formatted amounts ({$1,250.00}) are normalised.
"""

from __future__ import annotations

import re

import pandas as pd

PRODUCT_MAP = {
    "credit reporting, credit repair services, or other personal consumer reports": (
        "credit_reporting"
    ),
    "credit reporting or other personal consumer reports": "credit_reporting",
    "credit reporting": "credit_reporting",
    "credit repair services": "credit_reporting",
    "debt collection": "debt_collection",
    "debt or credit management": "debt_collection",
    "mortgage": "mortgage",
    "credit card": "credit_card",
    "credit card or prepaid card": "credit_card",
    "checking or savings account": "bank_account",
    "bank account or service": "bank_account",
    "money transfer, virtual currency, or money service": "payments",
    "money transfers": "payments",
    "virtual currency": "payments",
    "prepaid card": "payments",
    "other financial service": "payments",
    "student loan": "student_loan",
    "vehicle loan or lease": "vehicle_loan",
    "consumer loan": "vehicle_loan",
    "payday loan, title loan, or personal loan": "personal_loan",
    "payday loan, title loan, personal loan, or advance loan": "personal_loan",
    "payday loan": "personal_loan",
}

PRODUCT_GROUPS = sorted(set(PRODUCT_MAP.values()) | {"other"})

# Severity terms: money lost, access to money blocked, fraud / identity theft, loss of home.
SEVERITY_PATTERNS = {
    "fraud_or_identity_theft": (
        r"\b(identity theft|stolen identity|fraud\w*|scam\w*|unauthori[sz]ed)\b"
    ),
    "money_lost": r"\b(lost (my )?money|never (got|received) (my )?(money|refund|funds)|"
    r"stole|missing funds|charged twice|double charged)\b",
    "account_frozen": r"\b(froze|frozen|freez\w*|locked out|account (was )?(closed|restricted)|"
    r"hold on (my )?(funds|account))\b",
    "home_or_wage_loss": r"\b(foreclos\w*|evict\w*|garnish\w*|repossess\w*)\b",
}
_SEVERITY_RE = {k: re.compile(v, re.IGNORECASE) for k, v in SEVERITY_PATTERNS.items()}

_REDACTION_RE = re.compile(r"\b[xX]{2,}(?:/[xX]{2,})*\b")
_AMOUNT_RE = re.compile(r"\{\$[\d,]+(?:\.\d+)?\}")
_SPACE_RE = re.compile(r"\s+")


def product_group(product: object) -> str:
    """Map a raw CFPB product name to a stable product group ('other' if unknown)."""
    if product is None or (isinstance(product, float) and pd.isna(product)):
        return "other"
    return PRODUCT_MAP.get(str(product).strip().lower(), "other")


def clean_narrative(text: object) -> str:
    """Lower-case, replace redaction masks and amounts by tokens, squeeze spaces.

    Negations and punctuation are kept on purpose.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = _AMOUNT_RE.sub(" amount_token ", str(text))
    s = _REDACTION_RE.sub(" ", s)
    s = s.lower()
    return _SPACE_RE.sub(" ", s).strip()


def severity_flags(text: object) -> dict[str, bool]:
    """Which severity categories a complaint narrative mentions."""
    s = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    return {k: bool(r.search(s)) for k, r in _SEVERITY_RE.items()}


def is_severe(text: object) -> bool:
    """True if the narrative mentions at least one severity category."""
    return any(severity_flags(text).values())


def add_model_columns(df: pd.DataFrame, target: str = "product_group") -> pd.DataFrame:
    """Keep complaints with a narrative, add the cleaned 'text' and the integer 'label'."""
    out = df[df["narrative"].fillna("").str.strip().str.len() > 0].copy()
    out["text"] = out["narrative"].map(clean_narrative)
    out = out[out["text"].str.len() > 0]
    if "product_group" not in out:
        out["product_group"] = out["product"].map(product_group)
    out["label_name"] = out[target]
    out["label"] = out[target].map(LABEL_INDEX).astype(int)
    return out.reset_index(drop=True)


LABEL_INDEX = {g: i for i, g in enumerate(PRODUCT_GROUPS)}
LABEL_NAMES = dict(enumerate(PRODUCT_GROUPS))
