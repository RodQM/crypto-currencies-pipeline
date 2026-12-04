"""Tests del histórico diario y del modelo de detección de anomalías."""

import numpy as np
import pandas as pd
import pytest

from crypto_pipeline.anomaly import FEATURES, build_features, detect_anomalies
from crypto_pipeline.load import load_price_history, read_price_history
from crypto_pipeline.transform import transform_market_chart

DAY_MS = 86_400_000


@pytest.fixture
def raw_chart() -> dict:
    """Respuesta falsa de /market_chart: 3 días + un punto 'actual' del día 3."""
    t0 = 1_764_892_800_000  # 2025-12-05 00:00 UTC
    times = [t0, t0 + DAY_MS, t0 + 2 * DAY_MS, t0 + 2 * DAY_MS + 3_600_000]
    return {
        "prices": [[t, p] for t, p in zip(times, [100.0, 110.0, 105.0, 999.0])],
        "market_caps": [[t, p * 1000] for t, p in zip(times, [100.0, 110.0, 105.0, 999.0])],
        "total_volumes": [[t, v] for t, v in zip(times, [50.0, 60.0, 55.0, 70.0])],
    }


def make_history(days: int = 200, spike_day: int | None = None) -> pd.DataFrame:
    """Histórico sintético: precio con ruido pequeño y, opcionalmente, un día de pánico."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, days)
    volume = rng.normal(1_000, 50, days)
    if spike_day is not None:
        returns[spike_day] = -0.30  # caída del ~26% en un día
        volume[spike_day] = 8_000  # volumen 8 veces el normal
    return pd.DataFrame(
        {
            "coin_id": "testcoin",
            "date": pd.date_range("2025-01-01", periods=days, tz="UTC"),
            "price": 100 * np.exp(np.cumsum(returns)),
            "market_cap": 1e9,
            "total_volume": volume,
        }
    )


# --- transform_market_chart --------------------------------------------------


def test_market_chart_one_row_per_day(raw_chart):
    df = transform_market_chart(raw_chart, "testcoin")

    assert len(df) == 3
    assert df["price"].tolist() == [100.0, 110.0, 105.0]  # el punto 999 (día incompleto) se descarta
    assert (df["coin_id"] == "testcoin").all()
    assert str(df["date"].dt.tz) == "UTC"


def test_market_chart_raises_if_key_missing(raw_chart):
    del raw_chart["total_volumes"]

    with pytest.raises(ValueError, match="total_volumes"):
        transform_market_chart(raw_chart, "testcoin")


# --- load / read price_history -----------------------------------------------


def test_price_history_roundtrip_and_upsert(tmp_path, raw_chart):
    db_path = tmp_path / "test.db"
    df = transform_market_chart(raw_chart, "testcoin")

    load_price_history(df, db_path)
    df.loc[2, "price"] = 200.0  # el último día cambia de precio
    load_price_history(df, db_path)

    stored = read_price_history("testcoin", db_path)
    assert len(stored) == 3  # no se duplicó nada
    assert stored["price"].tolist() == [100.0, 110.0, 200.0]  # pero sí se actualizó


# --- modelo ------------------------------------------------------------------


def test_build_features_creates_columns_without_nans():
    features = build_features(make_history(days=100))

    assert set(FEATURES) <= set(features.columns)
    assert not features[FEATURES].isna().any().any()
    # La media de 30 días tiene su primer valor en el día 30 (índice 29): se pierden 29 días.
    assert len(features) == 100 - 29


def test_detects_injected_crash():
    history = make_history(days=200, spike_day=150)

    result = detect_anomalies(build_features(history))

    crash_date = history.loc[150, "date"]
    crash = result[result["date"] == crash_date].iloc[0]
    assert crash["is_anomaly"]
    assert crash["anomaly_score"] == result["anomaly_score"].max()


def test_contamination_controls_number_of_anomalies():
    features = build_features(make_history(days=230))

    result = detect_anomalies(features, contamination=0.05)

    assert result["is_anomaly"].sum() == pytest.approx(len(features) * 0.05, abs=1)


def test_results_are_reproducible():
    features = build_features(make_history(days=200))

    a = detect_anomalies(features, random_state=1)
    b = detect_anomalies(features, random_state=1)

    pd.testing.assert_series_equal(a["anomaly_score"], b["anomaly_score"])
