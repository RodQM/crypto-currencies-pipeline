"""Etapa 2 - Transform: limpia los datos crudos de la API y los convierte en un DataFrame."""

from datetime import datetime, timezone

import pandas as pd

# Columnas que nos interesa conservar de las 26 que devuelve la API.
COLUMNS = [
    "id",
    "symbol",
    "name",
    "current_price",
    "market_cap",
    "market_cap_rank",
    "total_volume",
    "high_24h",
    "low_24h",
    "price_change_percentage_24h",
    "last_updated",
]

NUMERIC_COLUMNS = [
    "current_price",
    "market_cap",
    "total_volume",
    "high_24h",
    "low_24h",
    "price_change_percentage_24h",
]


def transform_markets(raw: list[dict]) -> pd.DataFrame:
    """Convierte la respuesta de /coins/markets en un DataFrame limpio y tipado."""
    df = pd.DataFrame(raw)

    # 1. Validar que la API trajo las columnas que esperamos.
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en los datos de la API: {sorted(missing)}")

    # 2. Quedarnos solo con las columnas útiles.
    df = df[COLUMNS].copy()

    # 3. Convertir tipos de datos.
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["market_cap_rank"] = pd.to_numeric(df["market_cap_rank"], errors="coerce").astype("Int64")
    df["last_updated"] = pd.to_datetime(df["last_updated"], utc=True)

    # 4. Normalizar texto.
    df["symbol"] = df["symbol"].str.upper()

    # 5. Eliminar filas inválidas y duplicadas.
    df = df.dropna(subset=["id", "current_price"])
    df = df.drop_duplicates(subset="id")

    # 6. Registrar cuándo extrajimos los datos (clave para el histórico).
    df["extracted_at"] = datetime.now(timezone.utc)

    # 7. Ordenar y reiniciar el índice.
    return df.sort_values("market_cap_rank").reset_index(drop=True)


def transform_market_chart(raw: dict, coin_id: str) -> pd.DataFrame:
    """Convierte la respuesta de /coins/{id}/market_chart en una fila por día."""
    series = {}
    for key, column in (
        ("prices", "price"),
        ("market_caps", "market_cap"),
        ("total_volumes", "total_volume"),
    ):
        if key not in raw:
            raise ValueError(f"Falta '{key}' en los datos de la API")
        # Cada elemento es [timestamp_en_milisegundos, valor].
        s = pd.DataFrame(raw[key], columns=["timestamp", column]).set_index("timestamp")[column]
        series[column] = s

    df = pd.DataFrame(series).reset_index()
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.normalize()

    # La API añade un último punto con la hora actual (día incompleto):
    # nos quedamos con el primer punto de cada día, el de las 00:00 UTC.
    df = df.sort_values("timestamp").drop_duplicates(subset="date", keep="first")
    df = df.dropna(subset=["price"])

    df.insert(0, "coin_id", coin_id)
    return df[["coin_id", "date", "price", "market_cap", "total_volume"]].reset_index(drop=True)


if __name__ == "__main__":
    from crypto_pipeline.extract import fetch_markets

    raw = fetch_markets(per_page=10)
    df = transform_markets(raw)
    print(df[["market_cap_rank", "symbol", "name", "current_price", "price_change_percentage_24h"]])
    print()
    print(df.dtypes)
