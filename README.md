# VentureLens

[![CI](https://github.com/oxiondrax-A14xQ/venturelens/actions/workflows/ci.yml/badge.svg)](https://github.com/oxiondrax-A14xQ/venturelens/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)

Can you tell, from a startup's funding history alone, whether it is likely to
get acquired, IPO, or at least survive? VentureLens is my attempt at answering
that with real data: an end-to-end pipeline that goes from raw Crunchbase
exports to a calibrated model, a REST API, and an interactive dashboard.

**Stack:** pandas · scikit-learn · FastAPI · Streamlit · Plotly · Docker

## Results

Evaluated on a **time-based holdout** (companies founded in 2012 or later,
model trained only on older companies), so the score reflects predicting
forward in time rather than interpolating within it.

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Random Forest + isotonic calibration (selected) | **0.796** | 0.974 | 0.068 |
| Logistic Regression (baseline) | 0.759 | 0.968 | 0.069 |

Trained on ~36,500 companies. The positive class is ~91% of the data, which is
why I report ROC-AUC / PR-AUC / Brier instead of accuracy: predicting
"success" for everyone would already be 91% accurate and completely useless.

## Data

1. **[Crunchbase 2015 data export](https://github.com/notpeter/crunchbase-data)**
   (companies, funding rounds, investments for ~66k startups). CC-BY-NC 4.0,
   non-commercial use only.
2. **[Our World in Data CO2 & energy dataset](https://github.com/owid/co2-data)**,
   used only for GDP and population by country and year (World Bank / Maddison
   Project sourced). CC BY 4.0. Joined onto each company by home country and
   founding year.

`src/data_prep.py` is the ETL step that turns the raw exports into the cleaned,
feature-engineered `data/startups.csv` that is checked into the repo.

### Label

The raw `status` field has four values: `operating`, `acquired`, `ipo`,
`closed`.

| status | rule | success |
|---|---|---|
| acquired / ipo | always | 1 |
| closed | always | 0 |
| operating | founded ≥ 2 years before the Dec 2015 snapshot | 1 (survival milestone) |
| operating | founded < 2 years before the snapshot | dropped (outcome not knowable yet) |

### Features (24 + target)

| Group | Features |
|---|---|
| Company | `industry`, `num_categories`, `country`, `state_code`, `region`, `founded_year` |
| Funding scale | `funding_total_usd`, `funding_rounds`, `avg_round_size_usd` |
| Funding timing | `time_to_first_funding_days`, `funding_span_days` |
| Financing mix | `num_round_types`, `has_seed`, `has_venture`, `has_angel`, `has_private_equity`, `has_debt_financing`, `has_grant`, `has_equity_crowdfunding`, `has_convertible_note` |
| Investors | `investor_count`, `foreign_investor_pct` |
| Home-country macro | `gdp_per_capita_usd`, `population` |

Everything is derivable from records that existed before the outcome, so there
is no target leakage from post-outcome fields.

## Project structure

```
venturelens/
├── api/main.py          FastAPI service: /predict plus /stats/* endpoints
├── dashboard/app.py     Streamlit app (Predict · Data Insights · Model tabs)
├── data/startups.csv    cleaned training data (output of data_prep.py)
├── src/
│   ├── data_prep.py     raw Crunchbase + OWID CSVs -> data/startups.csv
│   └── train.py         trains and compares models, writes models/*.joblib
├── tests/               unit tests (pytest), run in CI on every push
├── Dockerfile, Dockerfile.streamlit, docker-compose.yml
└── requirements.txt
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

python -m src.train              # ~1-2 min, writes models/model.joblib
uvicorn api.main:app --reload --port 8000
streamlit run dashboard/app.py   # in a second terminal
```

Or with Docker (trains the model during the image build):

```bash
docker compose up --build
```

Dashboard: http://localhost:8501 · API docs: http://localhost:8000/docs

### Example request

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "industry": "Software", "country": "IND", "founded_year": 2012,
  "total_funding_usd": 2000000, "funding_rounds": 2, "investor_count": 3,
  "has_seed": true, "has_venture": true
}'
```

```json
{"probability": 0.9444, "risk_label": "Lower risk",
 "peer_stats": {"industry_bucket": "Software", "country_bucket": "IND",
                "peer_success_rate": 0.958, "peer_n": 48, "overall_success_rate": 0.912}}
```

## Dashboard

- **Predict**: enter a startup's details and get a calibrated probability, a
  risk label, and a comparison against its industry + country peers.
- **Data Insights**: success rate by industry, a country choropleth, founding
  volume vs. success rate over time, and funding decile vs. success rate.
- **Model**: model comparison table, ROC curves, confusion matrix, and feature
  importances.

## Rebuilding the dataset

The raw exports aren't committed (the Crunchbase license is
redistribution-sensitive). To rebuild `data/startups.csv` from scratch:

```bash
mkdir data_raw
curl -o data_raw/companies.csv   https://raw.githubusercontent.com/notpeter/crunchbase-data/master/companies.csv
curl -o data_raw/rounds.csv      https://raw.githubusercontent.com/notpeter/crunchbase-data/master/rounds.csv
curl -o data_raw/investments.csv https://raw.githubusercontent.com/notpeter/crunchbase-data/master/investments.csv
curl -o data_raw/owid_co2_data.csv https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv

python -m src.data_prep
python -m src.train
```

## Tests

```bash
pip install pytest httpx
pytest -q
```

## Limitations

- **Old snapshot.** The Crunchbase data stops in December 2015.
- **Reporting bias.** Crunchbase is community-maintained and skews toward
  VC-backed, US / English-speaking startups. Closures are almost certainly
  under-reported.
- **Survival ≠ success.** Counting "still operating after 2 years" as a success
  is a simplification (see the label table).
- **Noisy dates.** Some funding dates precede the founding date in the source.
  Gaps outside a 0 to 10 year window are treated as missing.
- **Associations, not causation.** Nothing here is a forecast or investment
  advice.

## What I'd do next

- Try gradient boosting (LightGBM / XGBoost) and SHAP values for per-prediction
  explanations.
- Swap the 2-year survival rule for a proper survival model (time-to-event).

## License

Code is MIT. The Crunchbase-derived data in `data/` stays under CC-BY-NC 4.0.
