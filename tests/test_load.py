"""Tests de la etapa Load. Cada test usa una base de datos temporal y desechable."""

import sqlite3

from crypto_pipeline.load import load_snapshots
from crypto_pipeline.transform import transform_markets


def _query(db_path, sql):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_inserts_rows(tmp_path, raw_markets):
    db_path = tmp_path / "test.db"
    df = transform_markets(raw_markets)

    inserted = load_snapshots(df, db_path)

    assert inserted == 2
    rows = _query(db_path, "SELECT coin_id, symbol, current_price FROM market_snapshots")
    assert sorted(rows) == [("bitcoin", "BTC", 52984.0), ("ethereum", "ETH", 1620.5)]


def test_does_not_duplicate_same_snapshot(tmp_path, raw_markets):
    db_path = tmp_path / "test.db"
    df = transform_markets(raw_markets)

    load_snapshots(df, db_path)
    inserted_again = load_snapshots(df, db_path)

    assert inserted_again == 0
    assert _query(db_path, "SELECT COUNT(*) FROM market_snapshots") == [(2,)]


def test_new_update_is_added_to_history(tmp_path, raw_markets):
    db_path = tmp_path / "test.db"
    load_snapshots(transform_markets(raw_markets), db_path)

    for coin in raw_markets:
        coin["last_updated"] = "2026-12-04T00:00:00.000Z"
    inserted = load_snapshots(transform_markets(raw_markets), db_path)

    assert inserted == 2
    assert _query(db_path, "SELECT COUNT(*) FROM market_snapshots") == [(4,)]


def test_missing_values_are_stored_as_null(tmp_path, raw_markets):
    db_path = tmp_path / "test.db"
    raw_markets[0]["market_cap_rank"] = None

    load_snapshots(transform_markets(raw_markets), db_path)

    sql = "SELECT market_cap_rank FROM market_snapshots WHERE coin_id = 'ethereum'"
    rows = _query(db_path, sql)
    assert rows == [(None,)]
