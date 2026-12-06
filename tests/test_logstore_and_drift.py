import pandas as pd

import drift
import logstore


def test_empty_summary(tmp_path):
    assert logstore.summary(tmp_path / "a.db")["requests"] == 0


def test_summary_and_clear(tmp_path):
    db = tmp_path / "a.db"
    for label, conf, unc in (("NDA", 0.9, False), ("Other", 0.3, True), ("NDA", 0.8, False)):
        logstore.log_request(label, conf, unc, 500, 12.0, db)
    s = logstore.summary(db)
    assert s["requests"] == 3
    assert s["by_label"] == {"NDA": 2, "Other": 1}
    assert s["uncertain_rate"] == round(1 / 3, 3)
    logstore.clear(db)
    assert logstore.summary(db)["requests"] == 0


def frame(before_conf, now_conf, before_unc=0.0, now_unc=0.0, latency=10.0, n=30):
    rows = [(before_conf, int(i < before_unc * n), latency) for i in range(n)]
    rows += [(now_conf, int(i < now_unc * n), latency) for i in range(n)]
    return pd.DataFrame(rows, columns=["confidence", "uncertain", "latency_ms"])


def test_not_enough_data():
    alerts = drift.check(frame(0.9, 0.9).head(20))
    assert alerts[0].title == "Collecting data"


def test_all_clear():
    assert drift.check(frame(0.9, 0.88))[0].title == "All clear"


def test_confidence_drop_is_flagged():
    titles = [a.title for a in drift.check(frame(0.9, 0.6))]
    assert "Confidence is dropping" in titles


def test_more_uncertain_documents_are_flagged():
    titles = [a.title for a in drift.check(frame(0.9, 0.9, before_unc=0.05, now_unc=0.5))]
    assert "More documents fall into Other" in titles


def test_slow_responses_are_flagged():
    titles = [a.title for a in drift.check(frame(0.9, 0.9, latency=900.0))]
    assert "Responses are slow" in titles


def test_other_labels_are_flagged_even_when_confident():
    rows = [("Invoice", 0.9, 0, 20.0)] * 40 + [("Other", 0.9, 0, 20.0)] * 30
    df = pd.DataFrame(rows, columns=["label", "confidence", "uncertain", "latency_ms"])
    titles = [a.title for a in drift.check(df)]
    assert "More documents fall into Other" in titles
