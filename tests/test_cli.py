"""Tests del comando `crypto-anomalies`. No usan internet: datos falsos en una BD temporal."""

import json

import numpy as np
import pandas as pd
import pytest

from crypto_pipeline import cli
from crypto_pipeline.anomaly import DEFAULT_COINS
from crypto_pipeline.dataset import export_dataset
from crypto_pipeline.load import load_price_history


def fake_history(coin_id: str, days: int = 120, crash_day: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(len(coin_id))
    returns = rng.normal(0, 0.01, days)
    volume = rng.normal(1_000, 50, days)
    if crash_day is not None:
        returns[crash_day], volume[crash_day] = -0.30, 8_000
    return pd.DataFrame(
        {
            "coin_id": coin_id,
            "date": pd.date_range("2026-01-01", periods=days, tz="UTC"),
            "price": 100 * np.exp(np.cumsum(returns)),
            "market_cap": 1e9,
            "total_volume": volume,
        }
    )


@pytest.fixture
def db(tmp_path):
    """BD con 3 monedas que sufren la misma caída el día 100 (un evento de mercado)."""
    path = tmp_path / "test.db"
    for coin_id in ["coin-a", "coin-b", "coin-c"]:
        load_price_history(fake_history(coin_id, crash_day=100), path)
    return path


def run(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


COINS = ["--coins", "coin-a,coin-b", "coin-c"]


# --- argumentos --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (None, DEFAULT_COINS),
        (["bitcoin"], ["bitcoin"]),
        (["bitcoin,dogecoin", "Solana"], ["bitcoin", "dogecoin", "solana"]),
        (["bitcoin, bitcoin", "bitcoin"], ["bitcoin"]),  # sin duplicados
    ],
)
def test_parse_coins(values, expected):
    assert cli.parse_coins(values) == expected


@pytest.mark.parametrize("value", ["0", "-0.1", "0.6"])
def test_invalid_contamination_is_rejected(capsys, value):
    with pytest.raises(SystemExit):
        cli.main(["analyze", "--contamination", value])
    assert "between 0 and 0.5" in capsys.readouterr().err


def test_update_and_offline_cannot_be_combined(capsys):
    with pytest.raises(SystemExit):
        cli.main(["analyze", "--update", "--offline"])
    assert "not allowed" in capsys.readouterr().err


# --- analyze / events ----------------------------------------------------------------


def test_analyze_prints_the_crash_first(capsys, db):
    code, out, _ = run(capsys, "analyze", "--offline", "--db", str(db), "--top", "3", *COINS)

    assert code == 0
    assert "(3 coins, data up to 2026-04-30)" in out
    first_row = out.splitlines()[4]  # resumen, línea vacía, título, cabecera, 1ª fila
    assert "2026-04-11" in first_row  # día 100 = la caída
    assert "-25.9%" in first_row


def test_analyze_saves_csv_and_json(capsys, db, tmp_path):
    for name in ["out.csv", "nested/out.json"]:
        path = tmp_path / name
        code, out, _ = run(capsys, "analyze", "--offline", "--db", str(db), "-o", str(path), *COINS)

        assert code == 0
        assert f"to {path}" in out
        rows = (
            pd.read_csv(path)
            if path.suffix == ".csv"
            else pd.DataFrame(json.loads(path.read_text()))
        )
        assert len(rows) == 3 * (120 - 29)
        assert {"daily_return", "anomaly_score", "market_event"} <= set(rows.columns)


def test_events_lists_the_shared_crash(capsys, db):
    code, out, _ = run(capsys, "events", "--offline", "--db", str(db), *COINS)

    assert code == 0
    assert "days when 2 or more of the 3 coins" in out
    assert "2026-04-11  (3) coin-a, coin-b, coin-c" in out


def test_analyze_without_data_fails_with_a_hint(capsys, tmp_path):
    code, _, err = run(capsys, "analyze", "--offline", "--db", str(tmp_path / "e.db"), *COINS)

    assert code == 1
    assert "--update" in err


def test_analyze_warns_about_coins_without_data(capsys, db):
    code, _, err = run(capsys, "analyze", "--offline", "--db", str(db), "--coins", "coin-a,nope")

    assert code == 0
    assert "no data for nope" in err


def test_analyze_uses_the_daily_dataset_by_default(capsys, db, tmp_path):
    dataset_dir = tmp_path / "dataset"
    export_dataset(db, dataset_dir, coins=["coin-a"])
    empty_db = tmp_path / "new.db"

    code, out, _ = run(
        capsys, "analyze", "--db", str(empty_db), "--dataset", str(dataset_dir), "--coins", "coin-a"
    )

    assert code == 0
    assert "(1 coin, data up to 2026-04-30)" in out


def test_update_option_downloads_first(capsys, monkeypatch, db):
    calls = []
    monkeypatch.setattr(cli, "update_history", lambda coins, db_path: calls.append(coins) or [])

    code, _, err = run(capsys, "analyze", "--update", "--db", str(db), "--coins", "coin-a")

    assert code == 0
    assert calls == [["coin-a"]]
    assert "Downloading 1 coin(s)" in err


# --- update / dashboard ------------------------------------------------------------------


@pytest.mark.parametrize(("failed", "code"), [([], 0), (["b"], 0), (["a", "b"], 1)])
def test_update_fails_only_if_nothing_was_downloaded(capsys, monkeypatch, tmp_path, failed, code):
    monkeypatch.setattr(cli, "update_history", lambda coins, db_path: failed)

    result, out, _ = run(capsys, "update", "--coins", "a,b", "--db", str(tmp_path / "t.db"))

    assert result == code
    assert f"Updated {2 - len(failed)} of 2 coins" in out


def test_dashboard_runs_streamlit_headless_and_opens_the_browser(monkeypatch):
    launched, opened = [], []

    class FakeServer:
        def __init__(self, command):
            launched.append(command)

        def wait(self):
            return 0

    monkeypatch.setattr(cli.subprocess, "Popen", FakeServer)
    monkeypatch.setattr(cli, "wait_until_ready", lambda url: True)
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)

    assert cli.main(["dashboard", "--port", "9000"]) == 0

    command = launched[0]
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert command[4].endswith("dashboard.py")
    assert command[7:9] == ["--server.headless", "true"]
    assert opened == ["http://localhost:9000"]


def test_dashboard_no_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda command: type("S", (), {"wait": lambda self: 0})()
    )
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)

    assert cli.main(["dashboard", "--no-browser"]) == 0
    assert opened == []


def test_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert capsys.readouterr().out.startswith("crypto-anomalies ")
