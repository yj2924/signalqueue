import numpy as np
import pandas as pd

from signalqueue.topics import (
    GroupTopicModel,
    ctfidf_terms,
    n_topics_for,
    purity,
    theme_id,
    theme_name,
    week_start,
)


def two_topic_corpus(n: int = 80) -> pd.Series:
    rng = np.random.default_rng(0)
    a = [
        "zelle transfer scam sent money stranger never refunded",
        "zelle scam transfer stranger money refunded never",
    ]
    b = [
        "escrow shortage mortgage servicer raised monthly escrow",
        "mortgage escrow analysis shortage servicer monthly increase",
    ]
    docs = [a[i % 2] + f" note{rng.integers(5)}" for i in range(n)]
    docs += [b[i % 2] + f" note{rng.integers(5)}" for i in range(n)]
    return pd.Series(docs)


def test_group_topic_model_separates_clear_topics():
    texts = two_topic_corpus()
    model = GroupTopicModel(n_topics=2, svd_components=5, seed=0)
    model.vectorizer.set_params(min_df=1)
    clusters = model.fit(texts, top_terms=5)
    assert len(set(clusters[:80])) == 1 and len(set(clusters[80:])) == 1
    assert clusters[0] != clusters[-1]
    topic, sim = model.assign(pd.Series(["my escrow shortage went up", "zelle scam money"]))
    assert topic[0] == clusters[-1] and topic[1] == clusters[0]
    assert ((sim > 0) & (sim <= 1.0001)).all()
    terms = " ".join(model.terms[clusters[0]])
    assert "zelle" in terms or "scam" in terms


def test_ctfidf_prefers_distinctive_terms():
    texts = pd.Series(["fee fee overdraft", "fee overdraft", "fee escrow", "fee escrow escrow"])
    vocab = {"fee": 0, "overdraft": 1, "escrow": 2}
    terms = ctfidf_terms(texts, np.array([0, 0, 1, 1]), vocab, (1, 1), top_n=1)
    assert terms == {0: ["overdraft"], 1: ["escrow"]}


def test_purity_and_helpers():
    assert purity(np.array([0, 0, 1, 1]), pd.Series(["a", "a", "b", "c"])) == 0.75
    assert n_topics_for(300, 12) == 2
    assert n_topics_for(100_000, 12) == 12
    assert theme_id("payments", 3) == "payments:03"
    assert theme_name(["zelle", "zelle scam", "refund", "bank"]) == "zelle / refund / bank"
    weeks = week_start(pd.Series(pd.to_datetime(["2024-01-03", "2024-01-07", "2024-01-08"])))
    assert weeks.dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-01-01", "2024-01-08"]
