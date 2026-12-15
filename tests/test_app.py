"""Test de humo del dashboard: la página se ejecuta sin errores, con y sin datos."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from crypto_pipeline import anomaly
from crypto_pipeline.load import load_price_history

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def use_db(monkeypatch):
    """Hace que el dashboard lea de una base de datos de pruebas."""

    def _use(db_path: Path) -> None:
        monkeypatch.setattr(anomaly, "analyze", partial(anomaly.analyze, db_path=db_path))
        st.cache_data.clear()  # que no reutilice resultados de otro test

    return _use


def fake_history(coin_id: str, days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(len(coin_id))
    return pd.DataFrame(
        {
            "coin_id": coin_id,
            "date": pd.date_range("2026-01-01", periods=days, tz="UTC"),
            "price": 100 * np.exp(np.cumsum(rng.normal(0, 0.02, days))),
            "market_cap": 1e9,
            "total_volume": rng.normal(1_000, 100, days),
        }
    )


def test_dashboard_without_data_asks_to_download(tmp_path, use_db):
    use_db(tmp_path / "empty.db")

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    assert "no data yet" in at.info[0].value
    assert any(b.label == "Download data" for b in at.button)


def test_dashboard_with_data_shows_metrics_and_charts(tmp_path, use_db):
    db_path = tmp_path / "test.db"
    for coin_id in ["bitcoin", "ethereum"]:
        load_price_history(fake_history(coin_id), db_path)
    use_db(db_path)

    at = AppTest.from_file(APP_PATH, default_timeout=30).run()

    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Days analyzed"] == str(120 - 29)
    assert len(at.get("plotly_chart")) == 2

    at.selectbox(key="coin").select("ethereum").run()
    assert not at.exception
