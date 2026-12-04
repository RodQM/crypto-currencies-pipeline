"""Fixtures compartidas por todos los tests."""

import pytest


@pytest.fixture
def raw_markets() -> list[dict]:
    """Respuesta falsa de la API con el mismo formato que /coins/markets."""
    return [
        {
            "id": "ethereum",
            "symbol": "eth",
            "name": "Ethereum",
            "image": "https://example.com/eth.png",
            "current_price": 1620.5,
            "market_cap": 195000000000,
            "market_cap_rank": 2,
            "total_volume": 9000000000,
            "high_24h": 1700.0,
            "low_24h": 1600.0,
            "price_change_percentage_24h": -1.47,
            "last_updated": "2026-12-03T23:42:52.000Z",
        },
        {
            "id": "bitcoin",
            "symbol": "btc",
            "name": "Bitcoin",
            "image": "https://example.com/btc.png",
            "current_price": 52984.0,
            "market_cap": 1050000000000,
            "market_cap_rank": 1,
            "total_volume": 30000000000,
            "high_24h": 59000.0,
            "low_24h": 52000.0,
            "price_change_percentage_24h": -10.13,
            "last_updated": "2026-12-03T23:42:52.000Z",
        },
    ]
