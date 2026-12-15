"""Etapa 6 - Dashboard: precios del mercado cripto y anomalías detectadas por el modelo.

Ejecutar con cualquiera de estas opciones:
    crypto-anomalies dashboard        (comando instalado con el paquete)
    streamlit run app.py              (desde el código fuente; app.py llama a main())
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from crypto_pipeline.anomaly import (
    DEFAULT_COINS,
    analyze,
    market_event_threshold,
    update_history,
)
from crypto_pipeline.dataset import DEFAULT_DATASET_URL, import_dataset
from crypto_pipeline.extract import API_KEY_ENV, search_coins
from crypto_pipeline.load import DEFAULT_DB_PATH, read_coins, stored_coin_ids

DOWNLOAD_PAUSE_SECONDS = 3
NAMES: dict[str, str] = {}  # se rellena en main() con coin_names()


def db_path() -> Path:
    """Base de datos (se lee en cada ejecución para poder cambiarla con CRYPTO_PIPELINE_DB)."""
    return Path(os.environ.get("CRYPTO_PIPELINE_DB", DEFAULT_DB_PATH))


def dataset_source() -> str:
    """Dataset diario del top 10: la rama `data` del repositorio (URL) o una carpeta local."""
    return os.environ.get("CRYPTO_PIPELINE_DATASET", DEFAULT_DATASET_URL)


# Paleta: una sola serie (azul) + color de estado "crítico" para las anomalías.
PRICE_COLOR = "#257de0"
ANOMALY_COLOR = "#dc3c3d"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
TEXT_SECONDARY = "#666666"
# Escala secuencial (un solo tono, de claro a oscuro) para la puntuación de anomalía.
SCORE_SCALE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def load_api_key_from_secrets() -> None:
    """En Streamlit Cloud la API key se guarda en "Secrets"; la pasamos a la variable de
    entorno que lee extract.py. Si no hay archivo de secrets, se sigue sin key."""
    try:
        if API_KEY_ENV in st.secrets:
            os.environ.setdefault(API_KEY_ENV, st.secrets[API_KEY_ENV])
    except Exception:  # sin archivo secrets.toml, st.secrets lanza una excepción
        pass


# --- Datos ---------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_results(
    coins: tuple[str, ...], contamination: float, db_path: Path, data_version: int
) -> pd.DataFrame:
    """Ejecuta el modelo (en caché: solo se recalcula si cambian las monedas, el parámetro
    o los datos; `data_version` solo sirve para renovar la caché cada hora)."""
    results = analyze(list(coins), db_path=db_path, contamination=contamination)
    if results.empty:
        return results
    # Pasamos las features a unidades fáciles de leer.
    results["return_pct"] = np.exp(results["return_1d"]) - 1
    results["volume_x"] = np.exp(results["volume_ratio_30d"])
    return results


@st.cache_resource(show_spinner="Loading the daily dataset...")
def seed_from_dataset(db_path: Path, source: str, hour: int) -> int:
    """Carga el dataset diario en la base de datos.

    En caché por hora: se descarga como mucho una vez por hora, la vea quien la vea.
    """
    return import_dataset(db_path, source)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_search(query: str) -> list[dict]:
    """Búsqueda en CoinGecko (en caché 1 hora para no gastar peticiones de la API)."""
    return search_coins(query)


# Nombres del top 10 para mostrarlos antes de la primera descarga (luego vienen de la BD).
FALLBACK_NAMES = {
    "bitcoin": "Bitcoin",
    "ethereum": "Ethereum",
    "binancecoin": "BNB",
    "ripple": "XRP",
    "solana": "Solana",
    "tron": "TRON",
    "hyperliquid": "Hyperliquid",
    "zcash": "Zcash",
    "leo-token": "LEO Token",
    "dogecoin": "Dogecoin",
}


def coin_names() -> dict[str, str]:
    """Nombre legible de cada moneda, p. ej. {'ripple': 'XRP'}."""
    catalog = read_coins(db_path())
    return FALLBACK_NAMES | dict(zip(catalog["coin_id"], catalog["name"], strict=True))


def label(coin_id: str) -> str:
    return NAMES.get(coin_id, coin_id)


def download(coins: list[str]) -> list[str]:
    """Descarga el histórico de las monedas y vacía la caché del modelo."""
    estimate = DOWNLOAD_PAUSE_SECONDS * len(coins)
    with st.spinner(f"Downloading one year of daily data from CoinGecko (≈{estimate} s)..."):
        failed = update_history(coins, db_path=db_path(), pause=DOWNLOAD_PAUSE_SECONDS)
    load_results.clear()
    if failed:
        st.session_state["flash"] = (
            f"Could not download: {', '.join(failed)}. "
            "The free API may be rate-limited: try again in a minute."
        )
    return failed


def add_coin(coin_id: str) -> None:
    """Callback del botón "Add": descarga la moneda y la añade a la selección."""
    if not download([coin_id]) and coin_id not in st.session_state["coins"]:
        st.session_state["coins"] = [*st.session_state["coins"], coin_id]


def reset_coins() -> None:
    """Callback del botón "Reset": vuelve a la lista por defecto."""
    st.session_state["coins"] = list(DEFAULT_COINS)


def fmt_price(price: float) -> str:
    """$62,778.22 para precios grandes; $0.04578 para monedas de céntimos."""
    return f"${price:,.2f}" if price >= 1 else f"${price:.4g}"


# --- Gráficas ------------------------------------------------------------------


def style_axes(fig: go.Figure) -> go.Figure:
    """Estilo común: fondo blanco, rejilla fina y discreta, sin ruido."""
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": "#191919"},
        margin={"l": 70, "r": 20, "t": 40, "b": 40},
        hoverlabel={"bgcolor": "white", "font_size": 13},
    )
    axis = {
        "gridcolor": GRID_COLOR,
        "linecolor": AXIS_COLOR,
        "tickfont": {"color": TEXT_SECONDARY},
        "zeroline": False,
        "automargin": True,
    }
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def price_chart(coin: pd.DataFrame, n_coins: int) -> go.Figure:
    """Precio diario con los días anómalos marcados encima."""
    hover_data = np.column_stack(
        [coin["return_pct"], coin["volume_x"], coin["anomaly_score"], coin["coins_anomalous"]]
    )
    # Formato según el tamaño del precio: 62,778.22 o 0.04578.
    price_format = ",.2f" if coin["price"].max() >= 1 else ".4~g"
    hover = (
        "<b>%{x|%d %b %Y}</b><br>"
        f"Price: $%{{y:{price_format}}}<br>"
        "Daily return: %{customdata[0]:+.1%}<br>"
        "Volume vs 30-day avg: ×%{customdata[1]:.1f}<br>"
        "Anomaly score: %{customdata[2]:.3f}"
    )
    anomalies = coin["is_anomaly"].to_numpy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=coin["date"],
            y=coin["price"],
            mode="lines",
            name="Price (USD)",
            line={"color": PRICE_COLOR, "width": 2},
            customdata=hover_data,
            hovertemplate=hover + "<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=coin.loc[anomalies, "date"],
            y=coin.loc[anomalies, "price"],
            mode="markers",
            name="⚠ Anomalous day",
            marker={
                "color": ANOMALY_COLOR,
                "size": 10,
                "line": {"color": "white", "width": 2},  # anillo para separarlo de la línea
            },
            customdata=hover_data[anomalies],
            hovertemplate=hover
            + f"<br><b>⚠ Anomalous</b> · %{{customdata[3]}} of {n_coins} coins that day"
            + "<extra></extra>",
        )
    )
    fig.update_layout(
        height=420,
        hovermode="closest",
        legend={"orientation": "h", "y": 1.08, "x": 0},
        yaxis={"tickprefix": "$", "tickformat": ",.4~s" if coin["price"].max() >= 1000 else ".4~g"},
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor=AXIS_COLOR)
    return style_axes(fig)


def score_heatmap(results: pd.DataFrame, order: list[str]) -> go.Figure:
    """Puntuación de anomalía por moneda y día: las bandas verticales son eventos de mercado."""
    pivot = results.pivot_table(index="coin_id", columns="date", values="anomaly_score")
    pivot = pivot.reindex([c for c in order if c in pivot.index][::-1])  # la primera, arriba
    pivot.index = [label(c) for c in pivot.index]

    fig = go.Figure(
        go.Heatmap(
            z=pivot.to_numpy(),
            x=pivot.columns,
            y=pivot.index,
            colorscale=[[i / (len(SCORE_SCALE) - 1), c] for i, c in enumerate(SCORE_SCALE)],
            colorbar={"title": {"text": "Score", "side": "right"}, "thickness": 12},
            xgap=0,
            ygap=2,
            hovertemplate="<b>%{y}</b> · %{x|%d %b %Y}<br>Anomaly score: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(height=80 + 32 * len(pivot))
    fig = style_axes(fig)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


# --- Página --------------------------------------------------------------------


def main() -> None:
    """Dibuja la página. Streamlit la vuelve a ejecutar entera en cada interacción."""

    st.set_page_config(page_title="Crypto Market Anomalies", page_icon="📈", layout="wide")
    load_api_key_from_secrets()

    global NAMES
    db = db_path()

    st.title("Crypto Market Anomalies")
    st.caption(
        "Daily prices from CoinGecko. An Isolation Forest model (scikit-learn) flags days whose "
        "price move, volatility and trading volume look unusual for each coin."
    )

    hour = int(time.time() // 3600)
    seed_from_dataset(db, dataset_source(), hour)

    NAMES = coin_names()
    st.session_state.setdefault("coins", list(DEFAULT_COINS))

    with st.sidebar:
        st.header("Settings")
        known = list(
            dict.fromkeys([*DEFAULT_COINS, *stored_coin_ids(db), *st.session_state["coins"]])
        )
        selected = st.multiselect(
            "Coins to analyze",
            known,
            format_func=label,
            key="coins",
            help="By default, the top 10 coins by market cap (without stablecoins).",
        )
        st.button("Reset to top 10", on_click=reset_coins, width="stretch")

        with st.expander("➕ Add any coin"):
            query = st.text_input("Search by name or symbol", placeholder="e.g. cardano, PEPE")
            if query.strip():
                try:
                    matches = cached_search(query.strip())
                except requests.RequestException:
                    matches = []
                    st.error("CoinGecko search is not available right now. Try again later.")
                if matches:
                    choice = st.selectbox(
                        "Results",
                        matches,
                        format_func=lambda m: (
                            f"{m['name']} ({m['symbol']})"
                            + (f" · #{m['market_cap_rank']}" if m["market_cap_rank"] else "")
                        ),
                    )
                    st.button(
                        "Add and download",
                        on_click=add_coin,
                        args=(choice["id"],),
                        type="primary",
                        width="stretch",
                    )
                elif query.strip():
                    st.caption("No coins found.")

        contamination = st.slider(
            "Expected share of anomalous days",
            min_value=0.01,
            max_value=0.10,
            value=0.03,
            step=0.01,
            format="%.2f",
            help="The model's `contamination` parameter: 0.03 flags about 3% of days (≈11 a year).",
        )
        st.button(
            "🔄 Refresh data from CoinGecko",
            on_click=download,
            args=(selected,),
            width="stretch",
            disabled=not selected,
        )
        st.caption(
            "The top 10 data is updated automatically every day. "
            "[Source code on GitHub](https://github.com/RodQM/crypto-currencies-pipeline)"
        )

    if msg := st.session_state.pop("flash", None):
        st.warning(msg)

    if not selected:
        st.info("Select at least one coin in the sidebar.")
        st.stop()

    stored = set(stored_coin_ids(db))
    missing = [c for c in selected if c not in stored]
    if missing:
        st.info(f"No data yet for: {', '.join(label(c) for c in missing)}.")
        st.button(
            f"Download data for {len(missing)} coin{'s' if len(missing) > 1 else ''}",
            on_click=download,
            args=(missing,),
            type="primary",
        )

    results = load_results(tuple(selected), contamination, db, hour)
    if results.empty:
        st.stop()

    analyzed = [c for c in selected if c in set(results["coin_id"])]
    results["coin_name"] = results["coin_id"].map(label)
    n_coins = len(analyzed)
    threshold = market_event_threshold(n_coins)

    if st.session_state.get("coin") not in analyzed:
        st.session_state.pop("coin", None)  # la moneda inspeccionada ya no está seleccionada

    with st.sidebar:
        # Se dibuja en la barra lateral, pero necesita saber qué monedas tienen resultados.
        coin_id = st.selectbox("Coin to inspect", analyzed, format_func=label, key="coin")

    coin = results[results["coin_id"] == coin_id].sort_values("date")
    if coin.empty:
        st.stop()
    last = coin.iloc[-1]
    market_event_days = results.loc[results["market_event"], "date"].nunique()

    # Indicadores principales
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last price", fmt_price(last["price"]), f"{last['return_pct']:+.1%} last day")
    c2.metric("Days analyzed", f"{len(coin)}")
    c3.metric("Anomalous days", f"{int(coin['is_anomaly'].sum())}")
    c4.metric(
        "Market-wide events",
        f"{market_event_days}",
        help=f"Days when {threshold} or more of the {n_coins} coins were anomalous at once.",
    )

    st.subheader(f"{label(coin_id)} price and anomalous days")
    st.plotly_chart(price_chart(coin, n_coins), width="stretch")

    st.subheader("Anomaly score by coin")
    st.caption(
        "Darker means more unusual. Vertical bands across several coins are market-wide events, "
        "not problems of a single coin."
    )
    st.plotly_chart(score_heatmap(results, analyzed), width="stretch")

    st.subheader("Anomalous days")
    only_coin = st.toggle(f"Only {label(coin_id)}", value=False)
    table = results[results["is_anomaly"]]
    if only_coin:
        table = table[table["coin_id"] == coin_id]
    table = table.sort_values("anomaly_score", ascending=False)[
        [
            "date",
            "coin_name",
            "price",
            "return_pct",
            "volume_x",
            "anomaly_score",
            "coins_anomalous",
        ]
    ]
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            "coin_name": "Coin",
            "price": st.column_config.NumberColumn("Price (USD)", format="$%.6g"),
            "return_pct": st.column_config.NumberColumn("Daily return", format="percent"),
            "volume_x": st.column_config.NumberColumn("Volume vs 30-day avg", format="×%.1f"),
            "anomaly_score": st.column_config.NumberColumn("Score", format="%.3f"),
            "coins_anomalous": st.column_config.NumberColumn("Coins anomalous that day"),
        },
    )

    st.caption(f"Data up to {results['date'].max():%d %b %Y} (UTC).")


if __name__ == "__main__":
    main()
