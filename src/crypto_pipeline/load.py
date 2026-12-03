"""Etapa 3 - Load: guarda los datos limpios en una base de datos SQLite."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

# Ruta por defecto: <raíz del proyecto>/data/crypto.db
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "crypto.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS market_snapshots (
    coin_id                     TEXT    NOT NULL,
    symbol                      TEXT    NOT NULL,
    name                        TEXT    NOT NULL,
    current_price               REAL    NOT NULL,
    market_cap                  REAL,
    market_cap_rank             INTEGER,
    total_volume                REAL,
    high_24h                    REAL,
    low_24h                     REAL,
    price_change_percentage_24h REAL,
    last_updated                TEXT    NOT NULL,
    extracted_at                TEXT    NOT NULL,
    PRIMARY KEY (coin_id, last_updated)
);
"""

TABLE_COLUMNS = [
    "coin_id",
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
    "extracted_at",
]

INSERT_SQL = f"""
INSERT OR IGNORE INTO market_snapshots ({", ".join(TABLE_COLUMNS)})
VALUES ({", ".join("?" for _ in TABLE_COLUMNS)});
"""


def _to_rows(df: pd.DataFrame) -> list[tuple]:
    """Convierte el DataFrame en tuplas de tipos que SQLite entiende."""
    out = df.rename(columns={"id": "coin_id"})[TABLE_COLUMNS].copy()

    # Las fechas se guardan como texto ISO 8601 (formato estándar y ordenable).
    for col in ("last_updated", "extracted_at"):
        out[col] = out[col].map(lambda ts: ts.isoformat())

    # Pasar a tipos nativos de Python y cambiar NaN/NA por None (NULL en SQL).
    out = out.astype(object).where(out.notna(), None)
    return [
        tuple(v.item() if hasattr(v, "item") else v for v in row)
        for row in out.itertuples(index=False, name=None)
    ]


def load_snapshots(df: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Inserta las filas en la base de datos y devuelve cuántas eran nuevas."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _to_rows(df)

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:  # abre una transacción: commit si todo va bien, rollback si falla
            conn.execute(CREATE_TABLE_SQL)
            before = conn.total_changes
            conn.executemany(INSERT_SQL, rows)
            return conn.total_changes - before
