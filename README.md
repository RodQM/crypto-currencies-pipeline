# Crypto Market Anomalies Detector

[![CI](https://github.com/RodQM/crypto-currencies-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/RodQM/crypto-currencies-pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://crypto-currencies-pipeline-k85tnu2c7vyglt8mbpa9ff.streamlit.app)

An end-to-end data project that pulls cryptocurrency market data from the [CoinGecko API](https://www.coingecko.com/en/api), cleans it with **pandas**, stores it in **SQLite**, finds unusual market days with an **Isolation Forest** model (scikit-learn), and shows the results in an interactive **Streamlit** dashboard.

**▶ Live demo: [crypto-currencies-pipeline-k85tnu2c7vyglt8mbpa9ff.streamlit.app](https://crypto-currencies-pipeline-k85tnu2c7vyglt8mbpa9ff.streamlit.app)**, no installation needed. The data is updated every day.

[![Dashboard screenshot](docs/dashboard.png)](https://crypto-currencies-pipeline-k85tnu2c7vyglt8mbpa9ff.streamlit.app)

## Highlights

- **ETL pipeline:** extract, transform and load steps as separate, testable modules.
- **Idempotent loading:** running the pipeline twice never duplicates rows. Snapshots use `INSERT OR IGNORE` and the daily history uses an upsert (`ON CONFLICT ... DO UPDATE`).
- **Anomaly detection without labels:** an Isolation Forest scores every day of the last year for each coin, so crashes, rallies and volume spikes stand out without anyone labelling them first.
- **Any coin you want:** analyzes the top 10 coins by market cap out of the box, and the dashboard lets you remove coins or add any coin listed on CoinGecko.
- **Market-wide events:** when at least a quarter of the analyzed coins (minimum 2) are anomalous on the same day, the day is marked as an event affecting the whole market, not just one coin.
- **Resilient:** when CoinGecko's rate limit kicks in, requests are retried automatically with increasing waits. If a coin still fails, the download logs it and continues with the rest. Days with zero trading volume are dropped so they cannot break the model.
- **Interactive dashboard:** price chart with the anomalous days marked, a heatmap of anomaly scores for every coin, and a sortable table.
- **Daily open dataset:** a scheduled GitHub Actions job downloads the new data every day and publishes it as CSV on the [`data` branch](https://github.com/RodQM/crypto-currencies-pipeline/tree/data). The dashboard reads it from there, so visitors don't use up the CoinGecko rate limit.
- **Quality checks:** 55 pytest tests (offline, on synthetic data and temporary databases), ruff for linting and formatting, and GitHub Actions running everything on Python 3.11–3.13.

## How it works

```
CoinGecko API ──► extract.py ──► transform.py ──► load.py ──► SQLite (data/crypto.db)
                                                                  │
                                                                  ▼
                                    anomaly.py (Isolation Forest) ──► app.py (Streamlit)

Every day (GitHub Actions):
CoinGecko API ──► dataset.py ──► history.csv + coins.csv on the `data` branch ──► app.py
```

| Stage | Module | What it does |
|---|---|---|
| Extract | `extract.py` | Calls `/coins/markets` (snapshot and coin names), `/coins/{id}/market_chart` (365 days of daily history) and `/search`. Retries on rate limits and sends an optional API key. |
| Transform | `transform.py` | Checks the API response, keeps the useful columns, sets data types, removes duplicates and drops the incomplete current day. |
| Load | `load.py` | Writes to three SQLite tables, `market_snapshots`, `price_history` and `coins`, inside transactions. |
| Model | `anomaly.py` | Builds features, then trains one Isolation Forest per coin, gives each day an anomaly score and marks market-wide events. |
| Dataset | `dataset.py` | Keeps the daily CSV dataset: reads it, adds the new days and writes it back. |
| Dashboard | `app.py` | Streamlit and Plotly front end: choose the coins, add new ones, tune the model and refresh the data. |

### Features used by the model

| Feature | Meaning |
|---|---|
| `return_1d` | Daily log return: how much the price moved since the previous day. |
| `volatility_7d` | Standard deviation of daily returns over the last 7 days. |
| `volume_ratio_30d` | Log of today's volume divided by its 30-day average (above 0 means more trading than usual). |
| `price_vs_ma_30d` | Distance of the price from its 30-day moving average. |

The features are standardized (`StandardScaler`) before they go into the model. `contamination=0.03` flags about 3% of days, roughly 11 per coin per year. You can change this value with a slider in the dashboard.

## Coins analyzed

By default, the top 10 coins by market cap on CoinGecko (December 2026), **excluding stablecoins and assets pegged to ~1 USD** (Tether, USDC, Figure Heloc). Their price barely moves, so the model would learn nothing useful from them:

Bitcoin · Ethereum · BNB · XRP · Solana · TRON · Hyperliquid · Zcash · LEO Token · Dogecoin

In the dashboard you can remove any of them, add any other coin with the search box ("➕ Add any coin") or go back to the default list. In code, pass your own list of [CoinGecko coin ids](https://docs.coingecko.com/reference/coins-list):

```python
from crypto_pipeline.anomaly import analyze, update_history

update_history(["cardano", "chainlink", "monero"])
results = analyze(["cardano", "chainlink", "monero"])
```

## Sample findings

Results for the default 10 coins over the last year. These are the five most anomalous days:

| Coin | Date | Price (USD) | Daily return | Volume vs 30-day avg | Anomaly score | Coins anomalous that day |
|---|---|---:|---:|---:|---:|---:|
| LEO Token | 2026-02-06 | 6.82 | −23.0% | ×3.5 | 0.814 | 8 of 10 |
| LEO Token | 2026-02-07 | 7.91 | +16.0% | ×1.0 | 0.754 | 8 of 10 |
| XRP | 2026-02-07 | 1.46 | +20.5% | ×3.6 | 0.740 | 8 of 10 |
| TRON | 2026-11-01 | 0.30 | −7.8% | ×2.3 | 0.737 | 1 of 10 |
| XRP | 2026-02-06 | 1.21 | −20.1% | ×2.7 | 0.731 | 8 of 10 |

The model is trained separately for each coin, yet **8 of the 10 coins** were flagged on 6–7 February 2026, a sharp crash followed by a rebound across the whole market. Other market-wide events appear around 20–23 August 2026 and on 5 December 2026 (6 coins, Bitcoin −14.2%). TRON on 1 November 2026 is the opposite case: an anomaly in a single coin while the rest of the market was calm. Market-wide events show up as dark vertical bands in the dashboard's heatmap.

**Limitations to keep in mind**

- `contamination` sets *how many* days get flagged, not *whether* a day is truly abnormal. A calm year still gets about 11 flagged days per coin, so the anomaly score is more informative than the yes/no flag.
- Rolling features stay high for several days after a shock, so one event often flags a few consecutive days.
- This is an exploratory tool, not trading advice.

## Daily dataset

The history of the default 10 coins is published as plain CSV files and updated every day at 01:17 UTC by [`.github/workflows/update-data.yml`](.github/workflows/update-data.yml). You can use the files directly, without installing anything:

| File | Columns |
|---|---|
| [`history.csv`](https://raw.githubusercontent.com/RodQM/crypto-currencies-pipeline/data/history.csv) | `coin_id`, `date` (UTC, `YYYY-MM-DD`), `price`, `market_cap`, `total_volume` (USD) |
| [`coins.csv`](https://raw.githubusercontent.com/RodQM/crypto-currencies-pipeline/data/coins.csv) | `coin_id`, `symbol`, `name` |

```python
import pandas as pd

url = "https://raw.githubusercontent.com/RodQM/crypto-currencies-pipeline/data/history.csv"
history = pd.read_csv(url, parse_dates=["date"])
```

The files live on a separate `data` branch so the daily automatic commits never mix with the code history on `main`. Data provided by [CoinGecko](https://www.coingecko.com/): check their terms of use before reusing it.

## Tech stack

Python 3.11+ · requests · pandas · NumPy · scikit-learn · SQLite · Streamlit · Plotly · pytest · ruff · GitHub Actions

## Getting started

```bash
git clone https://github.com/RodQM/crypto-currencies-pipeline.git
cd crypto-currencies-pipeline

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

The database is created at `data/crypto.db`. The free CoinGecko API is rate-limited, so the history download waits a few seconds between coins (about 30 s for 10 coins, longer if the API asks to slow down).

### Configuration

All settings are optional environment variables:

| Variable | What it does |
|---|---|
| `COINGECKO_API_KEY` | A free [CoinGecko Demo API key](https://www.coingecko.com/en/api/pricing). Raises the rate limit, so downloads fail less often. |
| `CRYPTO_PIPELINE_DB` | Path of the SQLite database used by the dashboard (default: `data/crypto.db`). |
| `CRYPTO_PIPELINE_DATASET` | Where the dashboard loads the daily dataset from: a URL or a local folder (default: the `data` branch on GitHub). |

```powershell
# Windows (PowerShell)
$env:COINGECKO_API_KEY = "your-key"
```
```bash
# macOS / Linux
export COINGECKO_API_KEY="your-key"
```

### Test and lint

```bash
pytest
ruff check .
ruff format --check .
```

## Deploy

The [live demo](https://crypto-currencies-pipeline-k85tnu2c7vyglt8mbpa9ff.streamlit.app) runs on [Streamlit Community Cloud](https://streamlit.io/cloud). To deploy your own copy, create a new app from this repository with `app.py` as the entry point. `requirements.txt` installs the project and its dependencies. On startup the app loads the daily dataset from the `data` branch, so visitors see the top 10 without any call to the CoinGecko API.

To use an API key there, add it under the app's **Settings → Secrets**:

```toml
COINGECKO_API_KEY = "your-key"
```

Locally, the same line can go in `.streamlit/secrets.toml`, which is ignored by Git.

The daily data job also accepts an optional key: add it as a repository secret named `COINGECKO_API_KEY` (**Settings → Secrets and variables → Actions**). To run the job by hand, open the **Actions** tab, choose **Update dataset** and click **Run workflow**.

## Project structure

```
├── app.py                  # Streamlit dashboard
├── src/crypto_pipeline/
│   ├── extract.py          # CoinGecko API calls (with retries)
│   ├── transform.py        # Cleaning and typing with pandas
│   ├── load.py             # SQLite storage
│   ├── pipeline.py         # Runs extract → transform → load
│   ├── anomaly.py          # Features, Isolation Forest, market-wide events
│   └── dataset.py          # Daily CSV dataset (used by GitHub Actions)
├── tests/                  # pytest suite
├── .github/workflows/      # CI (ruff + pytest) and the daily data update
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
- [x] Configurable coins (top 10 by default, add any coin from the dashboard)
- [x] Public deployment on [Streamlit Community Cloud](https://crypto-currencies-pipeline-k85tnu2c7vyglt8mbpa9ff.streamlit.app)
- [x] Scheduled daily data refresh (GitHub Actions → `data` branch)

## License

[MIT](LICENSE)
