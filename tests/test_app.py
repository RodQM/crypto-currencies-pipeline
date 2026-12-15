"""Tests de humo del dashboard: la página se ejecuta sin errores en distintos escenarios."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from crypto_pipeline.anomaly import DEFAULT_COINS
from crypto_pipeline.dataset import export_dataset
from crypto_pipeline.load import load_coins, load_price_history

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def db_path(tmp_path, monkeypatch) -> Path:
    """Base de datos de pruebas, vacía; el dashboard la usa a través de CRYPTO_PIPELINE_DB."""
    path = tmp_path / "test.db"
    monkeypatch.setenv("CRYPTO_PIPELINE_DB", str(path))
    # Dataset en una carpeta local (vacía salvo que el test exporte uno): sin internet.
    monkeypatch.setenv("CRYPTO_PIPELINE_DATASET", str(tmp_path / "dataset"))
    st.cache_data.clear()  # que no reutilice resultados de otro test
    st.cache_resource.clear()
    return path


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


def store(db_path: Path, coins: dict[str, str]) -> None:
    """Guarda histórico falso y nombre para cada moneda {coin_id: nombre}."""
    for coin_id in coins:
        load_price_history(fake_history(coin_id), db_path)
    load_coins(
        pd.DataFrame({"coin_id": list(coins), "symbol": "X", "name": list(coins.values())}),
        db_path,
    )


def run_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def test_without_data_offers_to_download_the_top_10(db_path):
    at = run_app()

    assert not at.exception
    assert at.multiselect(key="coins").value == DEFAULT_COINS
    assert "No data yet" in at.info[0].value
    assert "LEO Token" in at.info[0].value  # nombre de respaldo antes de descargar
    assert any(b.label == "Download data for 10 coins" for b in at.button)


def test_with_data_shows_metrics_charts_and_coin_names(db_path):
    store(db_path, {"bitcoin": "Bitcoin", "ripple": "XRP"})

    at = run_app()

    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Days analyzed"] == str(120 - 29)
    assert len(at.get("plotly_chart")) == 2
    # Monedas del top 10 sin datos: se avisa, pero se muestra lo que sí hay.
    assert "No data yet" in at.info[0].value
    assert at.selectbox(key="coin").options == ["Bitcoin", "XRP"]  # nombres, no ids

    at.selectbox(key="coin").select("ripple").run()
    assert not at.exception
    assert at.subheader[0].value == "XRP price and anomalous days"


def test_user_can_choose_coins_and_reset(db_path):
    store(db_path, {"bitcoin": "Bitcoin", "ripple": "XRP", "my-coin": "My Coin"})

    at = run_app()
    # Las opciones incluyen monedas añadidas antes (AppTest muestra la etiqueta visible).
    assert "My Coin" in at.multiselect(key="coins").options

    at.multiselect(key="coins").set_value(["my-coin", "ripple"]).run()
    assert not at.exception
    assert not at.info  # todas las elegidas tienen datos
    assert at.selectbox(key="coin").options == ["My Coin", "XRP"]

    next(b for b in at.button if b.label == "Reset to top 10").click().run()
    assert at.multiselect(key="coins").value == DEFAULT_COINS


def test_empty_selection_asks_for_a_coin(db_path):
    at = run_app()

    at.multiselect(key="coins").set_value([]).run()

    assert not at.exception
    assert "Select at least one coin" in at.info[0].value


def test_dashboard_loads_the_csv_dataset_without_calling_the_api(db_path, tmp_path):
    # Se prepara un dataset en CSV en otra base de datos y se exporta.
    source_db = tmp_path / "source.db"
    store(source_db, {"bitcoin": "Bitcoin", "ethereum": "Ethereum"})
    export_dataset(source_db, tmp_path / "dataset", coins=["bitcoin", "ethereum"])

    at = run_app()

    assert not at.exception
    assert at.selectbox(key="coin").options == ["Bitcoin", "Ethereum"]
    assert {m.label: m.value for m in at.metric}["Days analyzed"] == str(120 - 29)
