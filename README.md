# Crypto Market Pipeline

Pipeline ETL that extract crypto currencies from a public API: [CoinGecko](https://www.coingecko.com/en/api), cleans it with **pandas**, saves them on **SQLite**.
After that it uses an AI model to detect anomalys on the cryptos.




## AI Model
For this project im gonna use Insolation Forest


## Instalación

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```
