"""Etapa 3 - Load: guarda los datos limpios en una base de datos SQLite."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd


def default_data_dir() -> Path:
    """Carpeta de datos por defecto.

    - Desde el código fuente (existe pyproject.toml): <raíz del proyecto>/data
    - Instalado con pip: ~/.crypto-anomalies (la carpeta del paquete no es para datos)
    """
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "pyproject.toml").exists():
        return repo_root / "data"
    return Path.home() / ".crypto-anomalies"


# Ruta por defecto de la base de datos; se puede cambiar con CRYPTO_PIPELINE_DB.
DEFAULT_DB_PATH = Path(os.environ.get("CRYPTO_PIPELINE_DB", default_data_dir() / "crypto.db"))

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

    return _native_rows(out)


def _native_rows(df: pd.DataFrame) -> list[tuple]:
    """Pasa a tipos nativos de Python y cambia NaN/NA por None (NULL en SQL)."""
    df = df.astype(object).where(df.notna(), None)
    return [
        tuple(v.item() if hasattr(v, "item") else v for v in row)
        for row in df.itertuples(index=False, name=None)
    ]


def load_snapshots(df: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Inserta las filas en la base de datos y devuelve cuántas eran nuevas."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _to_rows(df)

    # `closing` cierra la conexión; `conn` abre una transacción (commit si todo va bien,
    # rollback si falla).
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(CREATE_TABLE_SQL)
        before = conn.total_changes
        conn.executemany(INSERT_SQL, rows)
        return conn.total_changes - before


# --- Histórico diario (para el modelo de IA) ---------------------------------

CREATE_HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS price_history (
    coin_id       TEXT NOT NULL,
    date          TEXT NOT NULL,
    price         REAL NOT NULL,
    market_cap    REAL,
    total_volume  REAL,
    PRIMARY KEY (coin_id, date)
);
"""

# "Upsert": inserta la fila o, si ya existe ese día, actualiza sus valores.
UPSERT_HISTORY_SQL = """
INSERT INTO price_history (coin_id, date, price, market_cap, total_volume)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT (coin_id, date) DO UPDATE SET
    price        = excluded.price,
    market_cap   = excluded.market_cap,
    total_volume = excluded.total_volume;
"""


def load_price_history(df: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Guarda el histórico diario y devuelve cuántas filas se insertaron o actualizaron."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    out = df[["coin_id", "date", "price", "market_cap", "total_volume"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    rows = _native_rows(out)

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(CREATE_HISTORY_SQL)
        before = conn.total_changes
        conn.executemany(UPSERT_HISTORY_SQL, rows)
        return conn.total_changes - before


def read_price_history(coin_id: str | None = None, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Lee el histórico de la base de datos (de una moneda o de todas)."""
    query = "SELECT * FROM price_history"
    params: tuple = ()
    if coin_id is not None:
        query += " WHERE coin_id = ?"
        params = (coin_id,)
    query += " ORDER BY coin_id, date"

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(CREATE_HISTORY_SQL)  # si la tabla aún no existe, devuelve 0 filas
        df = pd.read_sql_query(query, conn, params=params)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


# --- Catálogo de monedas (nombre y símbolo para mostrar) ---------------------

CREATE_COINS_SQL = """
CREATE TABLE IF NOT EXISTS coins (
    coin_id  TEXT PRIMARY KEY,
    symbol   TEXT NOT NULL,
    name     TEXT NOT NULL
);
"""

UPSERT_COINS_SQL = """
INSERT INTO coins (coin_id, symbol, name) VALUES (?, ?, ?)
ON CONFLICT (coin_id) DO UPDATE SET symbol = excluded.symbol, name = excluded.name;
"""


def load_coins(df: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Guarda (o actualiza) el nombre y el símbolo de cada moneda.

    Acepta la salida de `transform_markets` (columna `id`) o una columna `coin_id`.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.rename(columns={"id": "coin_id"})[["coin_id", "symbol", "name"]]
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(CREATE_COINS_SQL)
        conn.executemany(UPSERT_COINS_SQL, _native_rows(out))


def read_coins(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Devuelve el catálogo de monedas guardadas (coin_id, symbol, name)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(CREATE_COINS_SQL)
        return pd.read_sql_query("SELECT * FROM coins ORDER BY coin_id", conn)


def stored_coin_ids(db_path: Path = DEFAULT_DB_PATH) -> list[str]:
    """Monedas que ya tienen histórico en la base de datos."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(CREATE_HISTORY_SQL)
        rows = conn.execute("SELECT DISTINCT coin_id FROM price_history ORDER BY coin_id")
        return [r[0] for r in rows]
