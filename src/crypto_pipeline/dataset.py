"""Dataset público: el histórico diario del top 10 guardado como CSV en GitHub.

Una tarea programada de GitHub Actions ejecuta cada día:

    python -m crypto_pipeline.dataset update --data-dir <carpeta>

que (1) carga el CSV en una base de datos SQLite, (2) descarga de CoinGecko los datos nuevos
y (3) vuelve a escribir el CSV. El CSV se guarda en la rama `data` del repositorio (no en
`main`, para no mezclar commits automáticos con los tuyos) y el dashboard lo lee desde
DEFAULT_DATASET_URL: así no tiene que llamar a la API cada vez que alguien lo abre.
"""

import argparse
import logging
import sqlite3
import sys
import urllib.error
from contextlib import closing
from pathlib import Path

import pandas as pd

from crypto_pipeline.anomaly import DEFAULT_COINS, update_history
from crypto_pipeline.load import (
    DEFAULT_DB_PATH,
    load_coins,
    load_price_history,
    read_coins,
    read_price_history,
)

logger = logging.getLogger(__name__)

DEFAULT_DATASET_DIR = DEFAULT_DB_PATH.parent
# Rama `data` del repositorio, servida como archivos "raw" por GitHub.
DEFAULT_DATASET_URL = "https://raw.githubusercontent.com/RodQM/crypto-currencies-pipeline/data"
HISTORY_FILE = "history.csv"
COINS_FILE = "coins.csv"

HISTORY_COLUMNS = ["coin_id", "date", "price", "market_cap", "total_volume"]


def export_dataset(
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_DATASET_DIR,
    coins: list[str] = DEFAULT_COINS,
) -> int:
    """Escribe el histórico y el catálogo de `coins` en CSV. Devuelve las filas exportadas.

    Las filas se ordenan por moneda y fecha para que el diff diario de Git sea pequeño.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    history = read_price_history(db_path=db_path)
    history = history[history["coin_id"].isin(coins)].sort_values(["coin_id", "date"])
    history = history.assign(date=history["date"].dt.strftime("%Y-%m-%d"))
    history[HISTORY_COLUMNS].to_csv(out_dir / HISTORY_FILE, index=False)

    catalog = read_coins(db_path)
    catalog[catalog["coin_id"].isin(coins)].to_csv(out_dir / COINS_FILE, index=False)
    return len(history)


def _read_csv(source: Path | str, name: str) -> pd.DataFrame | None:
    """Lee `name` de una carpeta local o de una URL base. None si no existe o no hay conexión."""
    if isinstance(source, str) and source.startswith(("http://", "https://")):
        try:
            return pd.read_csv(f"{source.rstrip('/')}/{name}")
        except (urllib.error.URLError, OSError) as exc:
            logger.warning("No se pudo leer %s/%s: %s", source, name, exc)
            return None
    path = Path(source) / name
    return pd.read_csv(path) if path.exists() else None


def import_dataset(
    db_path: Path = DEFAULT_DB_PATH, source: Path | str = DEFAULT_DATASET_DIR
) -> int:
    """Carga los CSV (carpeta local o URL) en la base de datos con un upsert.

    Devuelve las filas leídas: 0 si no hay CSV o no se pudo descargar.
    """
    history = _read_csv(source, HISTORY_FILE)
    if history is None:
        return 0
    history["date"] = pd.to_datetime(history["date"], utc=True)
    load_price_history(history, db_path)

    catalog = _read_csv(source, COINS_FILE)
    if catalog is not None:
        load_coins(catalog, db_path)
    return len(history)


def latest_date(db_path: Path = DEFAULT_DB_PATH) -> str | None:
    """Fecha más reciente guardada (YYYY-MM-DD), o None si no hay datos."""
    with closing(sqlite3.connect(db_path)) as conn:
        try:
            return conn.execute("SELECT MAX(date) FROM price_history").fetchone()[0]
        except sqlite3.OperationalError:  # la tabla aún no existe
            return None


def update_dataset(
    db_path: Path = DEFAULT_DB_PATH,
    data_dir: Path = DEFAULT_DATASET_DIR,
    coins: list[str] = DEFAULT_COINS,
    pause: float = 3,
) -> list[str]:
    """CSV -> SQLite -> descarga de CoinGecko -> CSV. Devuelve las monedas que fallaron."""
    imported = import_dataset(db_path, data_dir)
    logger.info("Leídas %d filas del dataset existente.", imported)

    failed = update_history(coins, db_path=db_path, pause=pause)

    exported = export_dataset(db_path, data_dir, coins)
    logger.info("Dataset escrito: %d filas, datos hasta %s.", exported, latest_date(db_path))
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mantiene el dataset público en CSV.")
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("update", help="Descarga los datos nuevos y reescribe el CSV.")
    update.add_argument("--data-dir", type=Path, default=DEFAULT_DATASET_DIR)
    update.add_argument(
        "--db", type=Path, default=None, help="SQLite de trabajo (por defecto, junto al CSV)."
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    db_path = args.db or args.data_dir / "crypto.db"
    failed = update_dataset(db_path, args.data_dir)

    if failed:
        # Formato que GitHub Actions muestra como aviso en el resumen de la ejecución.
        print(f"::warning::No se pudieron actualizar: {', '.join(failed)}")
    # Solo es un error si no se actualizó ninguna moneda: lo demás se guarda igualmente.
    return 1 if len(failed) == len(DEFAULT_COINS) else 0


if __name__ == "__main__":
    sys.exit(main())
