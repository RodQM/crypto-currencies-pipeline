"""Tests de la etapa Transform."""

import pandas as pd
import pytest

from crypto_pipeline.transform import COLUMNS, transform_markets


def test_keeps_only_expected_columns(raw_markets):
    df = transform_markets(raw_markets)

    assert list(df.columns) == COLUMNS + ["extracted_at"]
    assert "image" not in df.columns


def test_sorts_by_rank_and_uppercases_symbol(raw_markets):
    df = transform_markets(raw_markets)

    assert df["symbol"].tolist() == ["BTC", "ETH"]
    assert df.index.tolist() == [0, 1]


def test_converts_types(raw_markets):
    df = transform_markets(raw_markets)

    assert pd.api.types.is_float_dtype(df["current_price"])
    assert df["market_cap_rank"].dtype == "Int64"
    assert pd.api.types.is_datetime64_any_dtype(df["last_updated"])
    assert str(df["last_updated"].dt.tz) == "UTC"


def test_handles_missing_rank(raw_markets):
    raw_markets[0]["market_cap_rank"] = None

    df = transform_markets(raw_markets)

    assert df["market_cap_rank"].isna().sum() == 1


def test_drops_rows_without_price(raw_markets):
    raw_markets[0]["current_price"] = None

    df = transform_markets(raw_markets)

    assert df["id"].tolist() == ["bitcoin"]


def test_drops_duplicates(raw_markets):
    df = transform_markets(raw_markets + [raw_markets[0]])

    assert len(df) == 2


def test_raises_if_columns_missing(raw_markets):
    for coin in raw_markets:
        del coin["current_price"]

    with pytest.raises(ValueError, match="current_price"):
        transform_markets(raw_markets)
