"""Tests de la etapa Extract. La API se simula: no se hace ninguna petición real."""

import pytest
import requests

from crypto_pipeline import extract


class FakeResponse:
    """Imita al objeto Response de requests con lo mínimo que usa fetch_markets."""

    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error")


def test_fetch_markets_returns_api_data(monkeypatch, raw_markets):
    monkeypatch.setattr(extract.requests, "get", lambda *args, **kwargs: FakeResponse(raw_markets))

    result = extract.fetch_markets()

    assert result == raw_markets


def test_fetch_markets_sends_correct_request(monkeypatch):
    captured = {}

    def fake_get(url, params, timeout):
        captured.update(url=url, params=params, timeout=timeout)
        return FakeResponse([])

    monkeypatch.setattr(extract.requests, "get", fake_get)

    extract.fetch_markets(vs_currency="eur", per_page=5)

    assert captured["url"] == f"{extract.BASE_URL}/coins/markets"
    assert captured["params"] == {"vs_currency": "eur", "per_page": 5, "page": 1}
    assert captured["timeout"] == extract.TIMEOUT_SECONDS


def test_fetch_markets_raises_on_http_error(monkeypatch):
    monkeypatch.setattr(
        extract.requests, "get", lambda *args, **kwargs: FakeResponse({}, status_code=429)
    )

    with pytest.raises(requests.HTTPError):
        extract.fetch_markets()
