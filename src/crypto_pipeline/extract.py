"""Etapa 1 - Extract: use CoinGecko as an api to get data about the market."""

import requests

BASE_URL = "https://api.coingecko.com/api/v3"
TIMEOUT_SECONDS = 10


def fetch_markets(vs_currency: str = "usd", per_page: int = 50) -> list[dict]:
    """Devuelve la lista de criptomonedas con sus datos de mercado."""
    url = f"{BASE_URL}/coins/markets"
    params = {
        "vs_currency": vs_currency,
        "per_page": per_page,
        "page": 1,
    }
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


def fetch_market_chart(coin_id: str, vs_currency: str = "usd", days: int = 365) -> dict:
    """Devuelve el histórico diario de precio, capitalización y volumen de una moneda."""
    url = f"{BASE_URL}/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days, "interval": "daily"}
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    data = fetch_markets(per_page=3)
    print(data[0].keys())
    print(data[0]["name"], data[0]["current_price"])
