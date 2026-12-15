"""Tests de la etapa Extract. La API se simula: no se hace ninguna petición real."""

import pytest
import requests

from crypto_pipeline import extract


class FakeResponse:
    """Imita al objeto Response de requests con lo mínimo que usa fetch_markets."""

    def __init__(self, payload, status_code=200, headers=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error")


def test_fetch_markets_returns_api_data(monkeypatch, raw_markets):
    monkeypatch.setattr(extract.requests, "get", lambda *args, **kwargs: FakeResponse(raw_markets))

    result = extract.fetch_markets()

    assert result == raw_markets


@pytest.fixture
def captured(monkeypatch):
    """Simula requests.get, guarda lo que se envió y devuelve `captured["payload"]`."""
    data = {"payload": []}

    def fake_get(url, params, headers, timeout):
        data.update(url=url, params=params, headers=headers, timeout=timeout)
        return FakeResponse(data["payload"])

    monkeypatch.setattr(extract.requests, "get", fake_get)
    monkeypatch.delenv(extract.API_KEY_ENV, raising=False)
    return data


def test_fetch_markets_sends_correct_request(captured):
    extract.fetch_markets(vs_currency="eur", per_page=5)

    assert captured["url"] == f"{extract.BASE_URL}/coins/markets"
    assert captured["params"] == {"vs_currency": "eur", "per_page": 5, "page": 1}
    assert captured["headers"] == {}  # sin API key no se envía cabecera
    assert captured["timeout"] == extract.TIMEOUT_SECONDS


def test_fetch_markets_filters_by_ids(captured):
    extract.fetch_markets(ids=["bitcoin", "dogecoin"], per_page=1)

    assert captured["params"]["ids"] == "bitcoin,dogecoin"
    assert captured["params"]["per_page"] == 2  # que quepan todas las pedidas


def test_api_key_is_sent_when_configured(captured, monkeypatch):
    monkeypatch.setenv(extract.API_KEY_ENV, " my-key ")

    extract.fetch_market_chart("bitcoin")

    assert captured["headers"] == {"x-cg-demo-api-key": "my-key"}


def test_search_coins_returns_compact_results(captured):
    captured["payload"] = {
        "coins": [
            {
                "id": "dogecoin",
                "name": "Dogecoin",
                "symbol": "doge",
                "market_cap_rank": 13,
                "thumb": "x",
            },
            {"id": "baby-doge-coin", "name": "Baby Doge Coin", "symbol": "BABYDOGE"},
        ]
    }

    result = extract.search_coins("doge", limit=1)

    assert captured["params"] == {"query": "doge"}
    assert result == [
        {"id": "dogecoin", "name": "Dogecoin", "symbol": "DOGE", "market_cap_rank": 13}
    ]


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    """Sustituye time.sleep para que los tests no esperen; guarda cuánto se habría esperado."""
    waited: list[float] = []
    monkeypatch.setattr(extract.time, "sleep", waited.append)
    return waited


def test_fetch_markets_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(
        extract.requests, "get", lambda *args, **kwargs: FakeResponse({}, status_code=500)
    )

    with pytest.raises(requests.HTTPError):
        extract.fetch_markets()


def test_rate_limit_is_retried_until_it_works(monkeypatch, sleeps):
    responses = iter(
        [
            FakeResponse({}, status_code=429, headers={"Retry-After": "7"}),
            FakeResponse({}, status_code=429),
            FakeResponse(["ok"]),
        ]
    )
    monkeypatch.setattr(extract.requests, "get", lambda *args, **kwargs: next(responses))

    assert extract.fetch_markets() == ["ok"]
    # 1º: lo que pide la API (Retry-After). 2º: espera base duplicada (15 s * 2).
    assert sleeps == [7, extract.RETRY_BASE_SECONDS * 2]


def test_rate_limit_gives_up_after_max_retries(monkeypatch, sleeps):
    monkeypatch.setattr(
        extract.requests, "get", lambda *args, **kwargs: FakeResponse({}, status_code=429)
    )

    with pytest.raises(requests.HTTPError):
        extract.fetch_markets()
    assert len(sleeps) == extract.MAX_RETRIES
    assert max(sleeps) <= extract.MAX_WAIT_SECONDS
