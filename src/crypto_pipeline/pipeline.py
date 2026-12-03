"""Pipeline ETL completo: Extract -> Transform -> Load."""

import logging
from pathlib import Path

from crypto_pipeline.extract import fetch_markets
from crypto_pipeline.load import DEFAULT_DB_PATH, load_snapshots
from crypto_pipeline.transform import transform_markets

logger = logging.getLogger(__name__)


def run_pipeline(per_page: int = 100, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Ejecuta el pipeline de principio a fin y devuelve las filas nuevas guardadas."""
    logger.info("Extrayendo %d monedas de CoinGecko...", per_page)
    raw = fetch_markets(per_page=per_page)

    logger.info("Transformando %d registros...", len(raw))
    df = transform_markets(raw)

    logger.info("Guardando en %s...", db_path)
    inserted = load_snapshots(df, db_path)

    logger.info("Listo: %d filas nuevas, %d ya existían.", inserted, len(df) - inserted)
    return inserted


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    run_pipeline()
