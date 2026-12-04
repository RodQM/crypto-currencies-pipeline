"""Etapa 5 - IA: detección de anomalías en el mercado con Isolation Forest."""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crypto_pipeline.extract import fetch_market_chart
from crypto_pipeline.load import DEFAULT_DB_PATH, load_price_history, read_price_history
from crypto_pipeline.transform import transform_market_chart

logger = logging.getLogger(__name__)

DEFAULT_COINS = ["bitcoin", "ethereum", "solana", "ripple", "binancecoin"]

FEATURES = ["return_1d", "volatility_7d", "volume_ratio_30d", "price_vs_ma_30d"]


def build_features(history: pd.DataFrame) -> pd.DataFrame:
    """Calcula las variables (features) que el modelo usará para detectar anomalías.

    Recibe el histórico de UNA moneda, ordenado por fecha.
    """
    df = history.sort_values("date").copy()

    # Rentabilidad diaria logarítmica: cuánto subió o bajó el precio respecto a ayer.
    df["return_1d"] = np.log(df["price"]).diff()

    # Volatilidad: cuánto "se mueve" el precio en la última semana.
    df["volatility_7d"] = df["return_1d"].rolling(7).std()

    # Volumen de hoy frente a su media de 30 días (0 = normal, >0 = más de lo habitual).
    df["volume_ratio_30d"] = np.log(df["total_volume"] / df["total_volume"].rolling(30).mean())

    # Distancia del precio a su media móvil de 30 días (en %).
    df["price_vs_ma_30d"] = df["price"] / df["price"].rolling(30).mean() - 1

    # Los primeros días no tienen suficiente historia para las medias móviles.
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def detect_anomalies(
    features: pd.DataFrame, contamination: float = 0.03, random_state: int = 42
) -> pd.DataFrame:
    """Entrena un Isolation Forest y marca los días anómalos.

    contamination: proporción de días que esperamos que sean anómalos (3% ≈ 11 días al año).
    """
    model = make_pipeline(
        StandardScaler(),
        IsolationForest(contamination=contamination, random_state=random_state),
    )
    X = features[FEATURES]
    model.fit(X)

    result = features.copy()
    # score_samples: cuanto MÁS BAJO, más anómalo. Lo invertimos para que sea intuitivo.
    result["anomaly_score"] = -model.score_samples(X)
    result["is_anomaly"] = model.predict(X) == -1
    return result


def update_history(coins: list[str] = DEFAULT_COINS, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Descarga el histórico de cada moneda y lo guarda en la base de datos."""
    for i, coin_id in enumerate(coins):
        if i > 0:
            time.sleep(3)  # respetar el límite de peticiones de la API gratuita
        logger.info("Descargando histórico de %s...", coin_id)
        df = transform_market_chart(fetch_market_chart(coin_id), coin_id)
        changed = load_price_history(df, db_path)
        logger.info("  %d días guardados/actualizados", changed)


def analyze(coins: list[str] = DEFAULT_COINS, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Ejecuta el modelo para cada moneda y devuelve todos los resultados juntos."""
    results = []
    for coin_id in coins:
        history = read_price_history(coin_id, db_path)
        if history.empty:
            logger.warning("No hay histórico para %s, se omite.", coin_id)
            continue
        results.append(detect_anomalies(build_features(history)))
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    update_history()
    results = analyze()

    anomalies = results[results["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    print(f"\n{len(anomalies)} días anómalos detectados de {len(results)} analizados.\n")
    print("Top 10 más anómalos:")
    cols = ["coin_id", "date", "price", "return_1d", "volume_ratio_30d", "anomaly_score"]
    top = anomalies[cols].head(10).copy()
    top["date"] = top["date"].dt.strftime("%Y-%m-%d")
    top["return_1d"] = (np.exp(top["return_1d"]) - 1).map("{:+.1%}".format)
    top["volume_ratio_30d"] = np.exp(top["volume_ratio_30d"]).map("x{:.1f}".format)
    print(top.to_string(index=False))
