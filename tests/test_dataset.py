"""Tests del dataset público en CSV (exportar, importar y actualización diaria)."""

import urllib.error

import numpy as np
import pandas as pd
import pytest
import requests

from crypto_pipeline import anomaly, dataset
from crypto_pipeline.dataset import (
    COINS_FILE,
    HISTORY_FILE,
    export_dataset,
    import_dataset,
    latest_date,
    update_dataset,
)
from crypto_pipeline.load import load_coins, load_price_history, read_coins, read_price_history

DAY_MS = 86_400_000


def fake_history(coin_id: str, days: int = 5, start: str = "2026-01-01") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "coin_id": coin_id,
            "date": pd.date_range(start, periods=days, tz="UTC"),
            "price": np.linspace(100, 104, days),
            "market_cap": 1e9,
            "total_volume": 1_000.0,
        }
    )


@pytest.fixture
def db_with_data(tmp_path):
    db_path = tmp_path / "source.db"
    load_price_history(pd.concat([fake_history("bitcoin"), fake_history("other")]), db_path)
    load_coins(
        pd.DataFrame(
            {"coin_id": ["bitcoin", "other"], "symbol": ["BTC", "OTH"], "name": ["Bitcoin", "X"]}
        ),
        db_path,
    )
    return db_path


def test_export_writes_sorted_csv_only_for_requested_coins(db_with_data, tmp_path):
    out = tmp_path / "dataset"

    rows = export_dataset(db_with_data, out, coins=["bitcoin"])

    history = pd.read_csv(out / HISTORY_FILE)
    assert rows == 5
    assert history.columns.tolist() == dataset.HISTORY_COLUMNS
    assert set(history["coin_id"]) == {"bitcoin"}
    assert history["date"].tolist() == sorted(history["date"])  # diff de Git pequeño
    assert history["date"].iloc[0] == "2026-01-01"
    assert pd.read_csv(out / COINS_FILE)["name"].tolist() == ["Bitcoin"]


def test_export_then_import_roundtrip(db_with_data, tmp_path):
    out = tmp_path / "dataset"
    export_dataset(db_with_data, out, coins=["bitcoin"])
    new_db = tmp_path / "new.db"

    rows = import_dataset(new_db, out)

    assert rows == 5
    original = read_price_history("bitcoin", db_with_data)
    restored = read_price_history("bitcoin", new_db)
    pd.testing.assert_frame_equal(original, restored)
    assert read_coins(new_db)["name"].tolist() == ["Bitcoin"]


def test_import_without_csv_does_nothing(tmp_path):
    assert import_dataset(tmp_path / "test.db", tmp_path / "missing") == 0


def test_import_from_url_builds_file_urls(monkeypatch, db_with_data, tmp_path):
    out = tmp_path / "dataset"
    export_dataset(db_with_data, out, coins=["bitcoin"])
    requested = []
    real_read_csv = pd.read_csv  # guardamos la original antes de sustituirla

    def fake_read_csv(url):
        requested.append(url)
        return real_read_csv(out / url.rsplit("/", 1)[1])  # sirve el archivo local

    monkeypatch.setattr(dataset.pd, "read_csv", fake_read_csv)

    rows = import_dataset(tmp_path / "new.db", "https://example.com/data/")

    assert rows == 5
    assert requested == [
        "https://example.com/data/history.csv",
        "https://example.com/data/coins.csv",
    ]


def test_import_from_url_without_internet_returns_zero(monkeypatch, tmp_path):
    def offline(url):
        raise urllib.error.URLError("no internet")

    monkeypatch.setattr(dataset.pd, "read_csv", offline)

    assert import_dataset(tmp_path / "test.db", "https://example.com/data") == 0


def test_latest_date(db_with_data, tmp_path):
    assert latest_date(db_with_data) == "2026-01-05"
    assert latest_date(tmp_path / "empty.db") is None


# --- actualización diaria ------------------------------------------------------


def chart_for_days(days: int, start_ms: int = 1_767_225_600_000) -> dict:
    """Respuesta falsa de /market_chart con `days` días (desde 2026-01-01 00:00 UTC)."""
    times = [start_ms + i * DAY_MS for i in range(days)]
    return {
        "prices": [[t, 100.0 + i] for i, t in enumerate(times)],
        "market_caps": [[t, 1e9] for t in times],
        "total_volumes": [[t, 1_000.0] for t in times],
    }


@pytest.fixture
def fake_api(monkeypatch):
    """CoinGecko simulado: 'bitcoin' devuelve 7 días; 'broken' falla siempre."""

    def fake_markets(ids):
        return [{"id": c, "symbol": c[:3], "name": c.title()} for c in ids if c != "broken"]

    def fake_chart(coin_id):
        if coin_id == "broken":
            raise requests.HTTPError("429 Too Many Requests")
        return chart_for_days(7)

    monkeypatch.setattr(anomaly, "fetch_markets", fake_markets)
    monkeypatch.setattr(anomaly, "fetch_market_chart", fake_chart)


def test_update_dataset_adds_new_days_to_existing_csv(fake_api, tmp_path):
    data_dir = tmp_path / "dataset"
    # El CSV del repositorio ya tenía 5 días; la API devuelve 7 (2 nuevos).
    seed_db = tmp_path / "seed.db"
    load_price_history(fake_history("bitcoin", days=5), seed_db)
    export_dataset(seed_db, data_dir, coins=["bitcoin"])

    failed = update_dataset(tmp_path / "work.db", data_dir, coins=["bitcoin"], pause=0)

    history = pd.read_csv(data_dir / HISTORY_FILE)
    assert failed == []
    assert len(history) == 7
    assert history["date"].iloc[-1] == "2026-01-07"
    assert pd.read_csv(data_dir / COINS_FILE)["name"].tolist() == ["Bitcoin"]


def test_update_dataset_keeps_old_data_when_a_coin_fails(fake_api, tmp_path):
    data_dir = tmp_path / "dataset"
    seed_db = tmp_path / "seed.db"
    load_price_history(fake_history("broken", days=5), seed_db)
    export_dataset(seed_db, data_dir, coins=["broken"])

    failed = update_dataset(tmp_path / "work.db", data_dir, coins=["bitcoin", "broken"], pause=0)

    history = pd.read_csv(data_dir / HISTORY_FILE)
    assert failed == ["broken"]
    assert (history["coin_id"] == "broken").sum() == 5  # no se pierde lo que ya había
    assert (history["coin_id"] == "bitcoin").sum() == 7


@pytest.mark.parametrize(("failed", "exit_code"), [([], 0), (["bitcoin"], 0), ("all", 1)])
def test_main_fails_only_if_every_coin_failed(monkeypatch, tmp_path, capsys, failed, exit_code):
    failed = list(anomaly.DEFAULT_COINS) if failed == "all" else failed
    monkeypatch.setattr(dataset, "update_dataset", lambda db_path, data_dir: failed)

    code = dataset.main(["update", "--data-dir", str(tmp_path)])

    assert code == exit_code
    assert ("::warning::" in capsys.readouterr().out) == bool(failed)
