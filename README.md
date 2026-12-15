# Crypto Market Anomalies Detector

[![CI](https://github.com/RodQM/Crypto_currencys_AI/actions/workflows/ci.yml/badge.svg)](https://github.com/RodQM/Crypto_currencys_AI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

An end-to-end data project that pulls cryptocurrency market data from the [CoinGecko API](https://www.coingecko.com/en/api), cleans it with **pandas**, stores it in **SQLite**, finds unusual market days with an **Isolation Forest** model (scikit-learn), and shows the results in an interactive **Streamlit** dashboard.

![Dashboard screenshot](docs/dashboard.png)

## Highlights

- **ETL pipeline:** extract, transform and load steps as separate, testable modules.
- **Idempotent loading:** running the pipeline twice never duplicates rows. Snapshots use `INSERT OR IGNORE` and the daily history uses an upsert (`ON CONFLICT ... DO UPDATE`).
- **Anomaly detection without labels:** an Isolation Forest scores every day of the last year for each coin, so crashes, rallies and volume spikes stand out without anyone labelling them first.
- **Market-wide events:** when two or more coins are anomalous on the same day, the day is marked as an event affecting the whole market, not just one coin.
- **Resilient:** if the API fails for one coin (for example, rate limits), the download logs the error and continues with the rest. Days with zero trading volume are dropped from the model so they cannot break it.
- **Interactive dashboard:** price chart with the anomalous days marked, a heatmap of anomaly scores for every coin, and a sortable table.
- **Quality checks:** 29 pytest tests (offline, on synthetic data and temporary databases), ruff for linting and formatting, and GitHub Actions running everything on Python 3.11–3.13.

## How it works

```
CoinGecko API ──► extract.py ──► transform.py ──► load.py ──► SQLite (data/crypto.db)
                                                                  │
                                                                  ▼
                                    anomaly.py (Isolation Forest) ──► app.py (Streamlit)
```

| Stage | Module | What it does |
|---|---|---|
| Extract | `extract.py` | Calls `/coins/markets` (current snapshot) and `/coins/{id}/market_chart` (365 days of daily history). |
| Transform | `transform.py` | Checks the API response, keeps the useful columns, sets data types, removes duplicates and drops the incomplete current day. |
| Load | `load.py` | Writes to two SQLite tables, `market_snapshots` and `price_history`, inside transactions. |
| Model | `anomaly.py` | Builds features, then trains one Isolation Forest per coin, gives each day an anomaly score and marks market-wide events. |
| Dashboard | `app.py` | Streamlit and Plotly front end, with a button to refresh the data from CoinGecko. |

### Features used by the model

| Feature | Meaning |
|---|---|
| `return_1d` | Daily log return: how much the price moved since the previous day. |
| `volatility_7d` | Standard deviation of daily returns over the last 7 days. |
| `volume_ratio_30d` | Log of today's volume divided by its 30-day average (above 0 means more trading than usual). |
| `price_vs_ma_30d` | Distance of the price from its 30-day moving average. |

The features are standardized (`StandardScaler`) before they go into the model. `contamination=0.03` flags about 3% of days, roughly 11 per coin per year. You can change this value with a slider in the dashboard.

## Sample findings

Results for Bitcoin, Ethereum, Solana, XRP and BNB over the last year. These are the five most anomalous days:

| Coin | Date | Price (USD) | Daily return | Volume vs 30-day avg | Anomaly score |
|---|---|---:|---:|---:|---:|
| bitcoin | 2026-02-06 | 62,778.22 | −14.1% | ×2.7 | 0.758 |
| binancecoin | 2026-02-06 | 606.90 | −12.8% | ×4.7 | 0.750 |
| bitcoin | 2026-02-07 | 70,272.52 | +11.9% | ×2.5 | 0.744 |
| ripple | 2026-02-07 | 1.46 | +20.5% | ×3.6 | 0.741 |
| ripple | 2026-02-06 | 1.21 | −20.1% | ×2.7 | 0.740 |

The model is trained separately for each coin. Even so, all five coins were flagged on 6–9 February 2026, a sharp crash followed by a rebound across the whole market. A second market-wide event shows up around 20–23 August 2026. Both appear as dark vertical bands in the dashboard's heatmap.

**Limitations to keep in mind**

- `contamination` sets *how many* days get flagged, not *whether* a day is truly abnormal. A calm year still gets about 11 flagged days per coin, so the anomaly score is more informative than the yes/no flag.
- Rolling features stay high for several days after a shock, so one event often flags a few consecutive days.
- This is an exploratory tool, not trading advice.

## Tech stack

Python 3.11+ · requests · pandas · NumPy · scikit-learn · SQLite · Streamlit · Plotly · pytest · ruff · GitHub Actions

## Getting started

```bash
git clone https://github.com/RodQM/Crypto_currencys_AI.git
cd Crypto_currencys_AI

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

### Run

```bash
# Interactive dashboard (downloads the data on first use)
streamlit run app.py

# Command line: download one year of daily history and print the anomalies
python -m crypto_pipeline.anomaly

# Save a snapshot of the top 100 coins to SQLite
python -m crypto_pipeline.pipeline
```

The database is created at `data/crypto.db`. The free CoinGecko API is rate-limited, so the history download waits a few seconds between coins.

### Test and lint

```bash
pytest
ruff check .
ruff format --check .
```

## Deploy

The dashboard is ready for [Streamlit Community Cloud](https://streamlit.io/cloud): create a new app from this repository with `app.py` as the entry point. `requirements.txt` installs the project and its dependencies. The database is not stored in Git, so the deployed app asks to download the data on its first run.

## Project structure

```
├── app.py                  # Streamlit dashboard
├── src/crypto_pipeline/
│   ├── extract.py          # CoinGecko API calls
│   ├── transform.py        # Cleaning and typing with pandas
│   ├── load.py             # SQLite storage
│   ├── pipeline.py         # Runs extract → transform → load
│   └── anomaly.py          # Features, Isolation Forest, market-wide events
├── tests/                  # pytest suite
├── .github/workflows/      # CI: ruff + pytest
├── data/                   # Local SQLite database (not tracked by Git)
├── docs/                   # README images
└── pyproject.toml          # Dependencies and tool configuration
```

## Roadmap

- [x] Extract, transform and load to SQLite
- [x] Test suite with pytest
- [x] Anomaly detection with Isolation Forest
- [x] Interactive dashboard with Streamlit and Plotly
- [x] CI with GitHub Actions and ruff
- [ ] Public deployment on Streamlit Community Cloud
- [ ] Scheduled daily data refresh

## License

[MIT](LICENSE)
