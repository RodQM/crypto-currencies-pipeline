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


if __name__ == "__main__":
    from crypto_pipeline.extract import fetch_markets

    raw = fetch_markets(per_page=10)
    df = transform_markets(raw)
    print(df[["market_cap_rank", "symbol", "name", "current_price", "price_change_percentage_24h"]])
    print()
    print(df.dtypes)
