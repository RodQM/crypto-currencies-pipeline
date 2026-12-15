"""Etapa 5 - IA: detección de anomalías en el mercado con Isolation Forest."""

import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from crypto_pipeline.extract import fetch_market_chart, fetch_markets
from crypto_pipeline.load import (
    DEFAULT_DB_PATH,
    load_coins,
    load_price_history,
    read_price_history,
)
from crypto_pipeline.transform import transform_market_chart

logger = logging.getLogger(__name__)

# Top 10 por capitalización de mercado (CoinGecko, diciembre de 2026), sin stablecoins ni
# activos anclados a ~1 USD (Tether, USDC, Figure Heloc): su precio casi no se mueve, así que
# el modelo no aprendería nada útil de ellos. Se usan los ids de CoinGecko.
DEFAULT_COINS = [
    "bitcoin",
    "ethereum",
    "binancecoin",
    "ripple",
    "solana",
    "tron",
    "hyperliquid",
    "zcash",
    "leo-token",
    "dogecoin",
]

FEATURES = ["return_1d", "volatility_7d", "volume_ratio_30d", "price_vs_ma_30d"]

# Días mínimos (ya con features) para entrenar un modelo con sentido.
MIN_DAYS = 30

RESULT_COLUMNS = [
    "coin_id",
    "date",
    "price",
    "market_cap",
    "total_volume",
    *FEATURES,
    "anomaly_score",
    "is_anomaly",
    "coins_anomalous",
    "market_event",
]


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
    # Un volumen 0 (o negativo) no tiene logaritmo: se deja como NaN y ese día se descarta.
    volume_ratio = df["total_volume"] / df["total_volume"].rolling(30).mean()
    df["volume_ratio_30d"] = np.log(volume_ratio.where(volume_ratio > 0))

    # Distancia del precio a su media móvil de 30 días (en %).
    df["price_vs_ma_30d"] = df["price"] / df["price"].rolling(30).mean() - 1

    # Red de seguridad: cualquier infinito (p. ej. un precio 0) se trata como dato faltante.
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)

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


def update_history(
    coins: list[str] = DEFAULT_COINS, db_path: Path = DEFAULT_DB_PATH, pause: float = 3
) -> list[str]:
    """Descarga el histórico de cada moneda y lo guarda en la base de datos.

    Primero guarda el nombre y el símbolo de las monedas (y descarta los ids que no existen).
    Si una moneda falla (p. ej. límite de peticiones), se registra y se sigue con las demás.
    Devuelve la lista de monedas que fallaron.
    """
    failed = []
    try:
        markets = fetch_markets(ids=list(coins))
        if markets:
            catalog = pd.DataFrame(markets)[["id", "symbol", "name"]]
            load_coins(catalog.assign(symbol=catalog["symbol"].str.upper()), db_path)
        found = {m["id"] for m in markets}
        for coin_id in coins:
            if coin_id not in found:
                logger.error("La moneda '%s' no existe en CoinGecko, se omite.", coin_id)
                failed.append(coin_id)
        coins = [c for c in coins if c in found]
    except requests.RequestException as exc:
        # Sin catálogo seguimos igual: el dashboard mostrará el id en lugar del nombre.
        logger.warning("No se pudo obtener el catálogo de monedas: %s", exc)

    for coin_id in coins:
        time.sleep(pause)  # respetar el límite de peticiones de la API gratuita
        logger.info("Descargando histórico de %s...", coin_id)
        try:
            df = transform_market_chart(fetch_market_chart(coin_id), coin_id)
        except (requests.RequestException, ValueError) as exc:
            logger.error("  No se pudo descargar %s: %s", coin_id, exc)
            failed.append(coin_id)
            continue
        changed = load_price_history(df, db_path)
        logger.info("  %d días guardados/actualizados", changed)
    return failed


def analyze(
    coins: list[str] = DEFAULT_COINS,
    db_path: Path = DEFAULT_DB_PATH,
    contamination: float = 0.03,
) -> pd.DataFrame:
    """Ejecuta el modelo para cada moneda y devuelve todos los resultados juntos.

    Añade `coins_anomalous`: cuántas monedas fueron anómalas ese mismo día.
    Si llega al umbral de `market_event_threshold`, el día se marca como evento de todo el
    mercado (`market_event`). Si no hay datos, devuelve un DataFrame vacío.
    """
    results = []
    for coin_id in coins:
        history = read_price_history(coin_id, db_path)
        features = build_features(history)
        if len(features) < MIN_DAYS:
            logger.warning(
                "Histórico insuficiente para %s (%d días), se omite.", coin_id, len(features)
            )
            continue
        results.append(detect_anomalies(features, contamination=contamination))

    if not results:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    min_coins = market_event_threshold(len(results))
    return add_market_events(pd.concat(results, ignore_index=True), min_coins=min_coins)


def market_event_threshold(n_coins: int) -> int:
    """Cuántas monedas anómalas el mismo día hacen falta para hablar de evento de mercado.

    Un 25% de las monedas analizadas, y como mínimo 2. Con 5 monedas basta con 2;
    con 10 hacen falta 3. Si no, con muchas monedas habría coincidencias por puro azar.
    """
    return max(2, math.ceil(n_coins / 4))


def add_market_events(results: pd.DataFrame, min_coins: int = 2) -> pd.DataFrame:
    """Cuenta cuántas monedas fueron anómalas cada día y marca los eventos de mercado."""
    out = results.copy()
    out["coins_anomalous"] = out.groupby("date")["is_anomaly"].transform("sum").astype(int)
    out["market_event"] = out["is_anomaly"] & (out["coins_anomalous"] >= min_coins)
    return out


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    failed = update_history()
    if failed:
        print(f"\nAviso: no se pudieron descargar {', '.join(failed)} (se usan datos guardados).")
    results = analyze()
    if results.empty:
        raise SystemExit("No hay datos para analizar.")

    anomalies = results[results["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    print(f"\n{len(anomalies)} días anómalos detectados de {len(results)} analizados.\n")
    print("Top 10 más anómalos:")
    cols = ["coin_id", "date", "price", "return_1d", "volume_ratio_30d", "anomaly_score"]
    top = anomalies[cols].head(10).copy()
    top["date"] = top["date"].dt.strftime("%Y-%m-%d")
    top["return_1d"] = (np.exp(top["return_1d"]) - 1).map("{:+.1%}".format)
    top["volume_ratio_30d"] = np.exp(top["volume_ratio_30d"]).map("x{:.1f}".format)
    print(top.to_string(index=False))

    threshold = market_event_threshold(results["coin_id"].nunique())
    events = results[results["market_event"]].groupby("date")["coin_id"].apply(", ".join)
    print(f"\n{events.size} días con evento de mercado ({threshold}+ monedas anómalas a la vez):")
    for date, coins in events.items():
        print(f"  {date:%Y-%m-%d}: {coins}")
