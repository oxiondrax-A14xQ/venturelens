import pandas as pd
from fastapi.testclient import TestClient

from api.main import app, bucket, risk_label
from src.data_prep import label_success
from src.train import bucket_rare_categories, time_based_split


def test_risk_label_thresholds():
    assert risk_label(0.9) == "Lower risk"
    assert risk_label(0.6) == "Moderate risk"
    assert risk_label(0.3) == "Elevated risk"
    assert risk_label(0.1) == "High risk"


def test_bucket_falls_back_to_other():
    assert bucket("Software", ["Software", "Biotechnology"]) == "Software"
    assert bucket("Underwater Basket Weaving", ["Software"]) == "Other"


def test_label_success_rules():
    df = pd.DataFrame(
        {
            "status": ["acquired", "ipo", "closed", "operating", "operating"],
            "founded_year": [2005, 2008, 2010, 2009, 2015],
        }
    )
    labels = label_success(df)
    assert labels.tolist()[:4] == [1, 1, 0, 1]
    # founded < 2 years before the snapshot -> outcome unknown, dropped later
    assert pd.isna(labels.iloc[4])


def test_time_based_split_has_no_overlap():
    df = pd.DataFrame({"founded_year": list(range(2000, 2015)) * 10, "success": 1})
    train, test, cutoff = time_based_split(df)
    assert train["founded_year"].max() < cutoff <= test["founded_year"].min()
    assert len(train) + len(test) == len(df)


def test_rare_categories_are_bucketed():
    df = pd.DataFrame(
        {
            "industry": [f"ind_{i}" for i in range(50)] + ["Software"] * 50,
            "country": ["USA"] * 100,
        }
    )
    out = bucket_rare_categories(df)
    assert out["industry"].nunique() <= 31  # top 30 + "Other"
    assert "Other" in set(out["industry"])


def test_health_endpoint():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
