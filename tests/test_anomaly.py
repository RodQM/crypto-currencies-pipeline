"""Tests del histórico diario y del modelo de detección de anomalías."""

import numpy as np
import pandas as pd
import pytest
import requests

from crypto_pipeline import anomaly
from crypto_pipeline.anomaly import (
    FEATURES,
    add_market_events,
    analyze,
    build_features,
    detect_anomalies,
    market_event_threshold,
    update_history,
)
from crypto_pipeline.load import load_price_history, read_coins, read_price_history
from crypto_pipeline.transform import transform_market_chart

DAY_MS = 86_400_000


@pytest.fixture
def raw_chart() -> dict:
    """Respuesta falsa de /market_chart: 3 días + un punto 'actual' del día 3."""
    t0 = 1_764_892_800_000  # 2025-12-05 00:00 UTC
    times = [t0, t0 + DAY_MS, t0 + 2 * DAY_MS, t0 + 2 * DAY_MS + 3_600_000]
    return {
        "prices": [[t, p] for t, p in zip(times, [100.0, 110.0, 105.0, 999.0], strict=True)],
        "market_caps": [
            [t, p * 1000] for t, p in zip(times, [100.0, 110.0, 105.0, 999.0], strict=True)
        ],
        "total_volumes": [[t, v] for t, v in zip(times, [50.0, 60.0, 55.0, 70.0], strict=True)],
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
    # El punto 999 (día incompleto) se descarta.
    assert df["price"].tolist() == [100.0, 110.0, 105.0]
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


def test_zero_volume_day_does_not_break_the_model():
    history = make_history(days=100)
    history.loc[60, "total_volume"] = 0  # log(0) = -inf

    features = build_features(history)
    result = detect_anomalies(features)

    assert np.isfinite(features[FEATURES]).all().all()
    assert history.loc[60, "date"] not in set(features["date"])  # ese día se descarta
    assert len(result) == len(features)


# --- analyze / eventos de mercado --------------------------------------------


def test_analyze_returns_empty_frame_without_data(tmp_path):
    result = analyze(["bitcoin"], db_path=tmp_path / "empty.db")

    assert result.empty
    assert {"anomaly_score", "is_anomaly", "market_event"} <= set(result.columns)


def test_analyze_flags_crash_shared_by_several_coins(tmp_path):
    db_path = tmp_path / "test.db"
    for coin_id, seed_shift in [("coin_a", 0), ("coin_b", 1)]:
        history = make_history(days=200, spike_day=150).assign(coin_id=coin_id)
        history["price"] *= 1 + seed_shift  # precios distintos, mismo día de pánico
        load_price_history(history, db_path)

    result = analyze(["coin_a", "coin_b"], db_path=db_path)

    crash = result[result["date"] == make_history(200).loc[150, "date"]]
    assert crash["market_event"].all()
    assert (crash["coins_anomalous"] == 2).all()


def test_add_market_events_needs_at_least_two_coins():
    day1, day2 = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC")
    results = pd.DataFrame(
        {
            "coin_id": ["a", "b", "a", "b"],
            "date": [day1, day1, day2, day2],
            "is_anomaly": [True, True, True, False],
        }
    )

    out = add_market_events(results)

    assert out["coins_anomalous"].tolist() == [2, 2, 1, 1]
    assert out["market_event"].tolist() == [True, True, False, False]


# --- update_history ----------------------------------------------------------


@pytest.fixture
def fake_api(monkeypatch, raw_chart):
    """Simula CoinGecko: existen 'testcoin' y 'broken'; 'broken' falla al pedir el histórico."""
    catalog = {
        "testcoin": {"id": "testcoin", "symbol": "tst", "name": "Test Coin"},
        "broken": {"id": "broken", "symbol": "brk", "name": "Broken Coin"},
    }

    def fake_markets(ids):
        return [catalog[c] for c in ids if c in catalog]

    def fake_chart(coin_id):
        if coin_id == "broken":
            raise requests.HTTPError("429 Too Many Requests")
        return raw_chart

    monkeypatch.setattr(anomaly, "fetch_markets", fake_markets)
    monkeypatch.setattr(anomaly, "fetch_market_chart", fake_chart)


def test_update_history_continues_when_a_coin_fails(fake_api, tmp_path):
    db_path = tmp_path / "test.db"

    failed = update_history(["broken", "testcoin"], db_path=db_path, pause=0)

    assert failed == ["broken"]
    assert len(read_price_history("testcoin", db_path)) == 3


def test_update_history_saves_names_and_skips_unknown_coins(fake_api, tmp_path):
    db_path = tmp_path / "test.db"

    failed = update_history(["testcoin", "does-not-exist"], db_path=db_path, pause=0)

    assert failed == ["does-not-exist"]
    assert read_coins(db_path).to_dict("records") == [
        {"coin_id": "testcoin", "symbol": "TST", "name": "Test Coin"}
    ]


def test_update_history_works_without_catalog(monkeypatch, tmp_path, raw_chart):
    def markets_down(ids):
        raise requests.ConnectionError("no internet")

    monkeypatch.setattr(anomaly, "fetch_markets", markets_down)
    monkeypatch.setattr(anomaly, "fetch_market_chart", lambda coin_id: raw_chart)

    failed = update_history(["testcoin"], db_path=tmp_path / "test.db", pause=0)

    assert failed == []


@pytest.mark.parametrize(("n_coins", "expected"), [(1, 2), (5, 2), (8, 2), (10, 3), (20, 5)])
def test_market_event_threshold_grows_with_number_of_coins(n_coins, expected):
    assert market_event_threshold(n_coins) == expected
