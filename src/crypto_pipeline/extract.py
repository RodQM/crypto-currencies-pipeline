"""Etapa 1 - Extract: obtiene datos del mercado cripto desde la API de CoinGecko.

API key opcional: si defines la variable de entorno COINGECKO_API_KEY con una clave
"Demo" gratuita de CoinGecko, se envía en cada petición y el límite de peticiones sube.
"""

import logging
import os
import time
from typing import Any

import requests

BASE_URL = "https://api.coingecko.com/api/v3"
TIMEOUT_SECONDS = 10
API_KEY_ENV = "COINGECKO_API_KEY"

# Reintentos cuando la API responde 429 (demasiadas peticiones): espera 15 s, 30 s, 60 s...
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 15
MAX_WAIT_SECONDS = 60

logger = logging.getLogger(__name__)


def _headers() -> dict[str, str]:
    """Cabeceras de la petición: incluye la API key solo si está configurada."""
    key = os.environ.get(API_KEY_ENV, "").strip()
    return {"x-cg-demo-api-key": key} if key else {}


def _retry_wait(response: requests.Response, attempt: int) -> float:
    """Segundos de espera: los que pida la API (Retry-After) o una espera que se duplica."""
    retry_after = response.headers.get("Retry-After", "")
    wait = float(retry_after) if retry_after.isdigit() else RETRY_BASE_SECONDS * 2**attempt
    return min(wait, MAX_WAIT_SECONDS)


def _get(path: str, params: dict) -> Any:
    """GET a la API con timeout, cabeceras, reintentos ante 429 y control de errores HTTP."""
    for attempt in range(MAX_RETRIES + 1):
        response = requests.get(
            f"{BASE_URL}{path}", params=params, headers=_headers(), timeout=TIMEOUT_SECONDS
        )
        if response.status_code != 429 or attempt == MAX_RETRIES:
            break
        wait = _retry_wait(response, attempt)
        logger.warning("Límite de peticiones de CoinGecko: reintentando en %.0f s...", wait)
        time.sleep(wait)
    response.raise_for_status()
    return response.json()


def fetch_markets(
    vs_currency: str = "usd", per_page: int = 50, ids: list[str] | None = None
) -> list[dict]:
    """Devuelve la lista de criptomonedas con sus datos de mercado.

    Con `ids` devuelve solo esas monedas (los ids que no existen simplemente no aparecen).
    """
    params = {"vs_currency": vs_currency, "per_page": per_page, "page": 1}
    if ids:
        params["ids"] = ",".join(ids)
        params["per_page"] = max(per_page, len(ids))
    return _get("/coins/markets", params)


def fetch_market_chart(coin_id: str, vs_currency: str = "usd", days: int = 365) -> dict:
    """Devuelve el histórico diario de precio, capitalización y volumen de una moneda."""
    params = {"vs_currency": vs_currency, "days": days, "interval": "daily"}
    return _get(f"/coins/{coin_id}/market_chart", params)


def search_coins(query: str, limit: int = 10) -> list[dict]:
    """Busca monedas por nombre o símbolo. Devuelve id, name, symbol y market_cap_rank."""
    coins = _get("/search", {"query": query}).get("coins", [])
    return [
        {
            "id": c["id"],
            "name": c["name"],
            "symbol": c["symbol"].upper(),
            "market_cap_rank": c.get("market_cap_rank"),
        }
        for c in coins[:limit]
    ]


if __name__ == "__main__":
    data = fetch_markets(per_page=3)
    print(data[0].keys())
    print(data[0]["name"], data[0]["current_price"])
