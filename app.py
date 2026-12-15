"""Etapa 6 - Dashboard: precios del mercado cripto y anomalías detectadas por el modelo.

Ejecutar con:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from crypto_pipeline.anomaly import DEFAULT_COINS, analyze, update_history

COIN_NAMES = {
    "bitcoin": "Bitcoin",
    "ethereum": "Ethereum",
    "solana": "Solana",
    "ripple": "XRP",
    "binancecoin": "BNB",
}

# Paleta: una sola serie (azul) + color de estado "crítico" para las anomalías.
PRICE_COLOR = "#257de0"
ANOMALY_COLOR = "#dc3c3d"
GRID_COLOR = "#e7e7e7"
AXIS_COLOR = "#c2c2c2"
TEXT_SECONDARY = "#666666"
# Escala secuencial (un solo tono, de claro a oscuro) para la puntuación de anomalía.
SCORE_SCALE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

st.set_page_config(page_title="Crypto Market Anomalies", page_icon="📈", layout="wide")


# --- Datos ---------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_results(contamination: float) -> pd.DataFrame:
    """Ejecuta el modelo (se guarda en caché: solo se recalcula si cambia el parámetro)."""
    results = analyze(contamination=contamination)
    if results.empty:
        return results
    # Pasamos las features a unidades fáciles de leer.
    results["return_pct"] = np.exp(results["return_1d"]) - 1
    results["volume_x"] = np.exp(results["volume_ratio_30d"])
    results["coin_name"] = results["coin_id"].map(COIN_NAMES).fillna(results["coin_id"])
    return results


def refresh_data() -> None:
    """Descarga el histórico de CoinGecko y vacía la caché para recalcular el modelo."""
    with st.spinner("Downloading one year of daily data from CoinGecko (≈15 s)..."):
        failed = update_history(DEFAULT_COINS)
    load_results.clear()
    if failed:
        st.warning(f"Could not download: {', '.join(failed)}. Try again in a minute.")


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


def price_chart(coin: pd.DataFrame) -> go.Figure:
    """Precio diario con los días anómalos marcados encima."""
    hover_data = np.column_stack(
        [coin["return_pct"], coin["volume_x"], coin["anomaly_score"], coin["coins_anomalous"]]
    )
    hover = (
        "<b>%{x|%d %b %Y}</b><br>"
        "Price: $%{y:,.2f}<br>"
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
            + "<br><b>⚠ Anomalous</b> · %{customdata[3]} of 5 coins that day<extra></extra>",
        )
    )
    fig.update_layout(
        height=420,
        hovermode="closest",
        legend={"orientation": "h", "y": 1.08, "x": 0},
        yaxis={"tickprefix": "$", "tickformat": ",.4~s"},
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikethickness=1, spikecolor=AXIS_COLOR)
    return style_axes(fig)


def score_heatmap(results: pd.DataFrame) -> go.Figure:
    """Puntuación de anomalía por moneda y día: las bandas verticales son eventos de mercado."""
    pivot = results.pivot_table(index="coin_name", columns="date", values="anomaly_score")
    order = [COIN_NAMES[c] for c in DEFAULT_COINS if COIN_NAMES[c] in pivot.index]
    pivot = pivot.reindex(order[::-1])  # Bitcoin arriba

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
    fig.update_layout(height=260)
    fig = style_axes(fig)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


# --- Página --------------------------------------------------------------------

st.title("Crypto Market Anomalies")
st.caption(
    "Daily prices from CoinGecko. An Isolation Forest model (scikit-learn) flags days whose "
    "price move, volatility and trading volume look unusual for each coin."
)

with st.sidebar:
    st.header("Settings")
    coin_id = st.selectbox(
        "Coin", DEFAULT_COINS, format_func=lambda c: COIN_NAMES.get(c, c), key="coin"
    )
    contamination = st.slider(
        "Expected share of anomalous days",
        min_value=0.01,
        max_value=0.10,
        value=0.03,
        step=0.01,
        format="%.2f",
        help="The model's `contamination` parameter: 0.03 flags about 3% of days (≈11 a year).",
    )
    if st.button("🔄 Refresh data from CoinGecko", width="stretch"):
        refresh_data()
    st.caption("[Source code on GitHub](https://github.com/RodQM/Crypto_currencys_AI)")

results = load_results(contamination)

if results.empty:
    st.info("There is no data yet. Download one year of daily history to run the model.")
    if st.button("Download data", type="primary"):
        refresh_data()
        st.rerun()
    st.stop()

coin = results[results["coin_id"] == coin_id].sort_values("date")
if coin.empty:
    st.warning(f"No data for {COIN_NAMES.get(coin_id, coin_id)}. Try refreshing the data.")
    st.stop()

last = coin.iloc[-1]
market_event_days = results.loc[results["market_event"], "date"].nunique()

# Indicadores principales
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last price", f"${last['price']:,.2f}", f"{last['return_pct']:+.1%} last day")
c2.metric("Days analyzed", f"{len(coin)}")
c3.metric("Anomalous days", f"{int(coin['is_anomaly'].sum())}")
c4.metric(
    "Market-wide events",
    f"{market_event_days}",
    help="Days when 2 or more coins were anomalous at the same time.",
)

st.subheader(f"{COIN_NAMES.get(coin_id, coin_id)} price and anomalous days")
st.plotly_chart(price_chart(coin), width="stretch")

st.subheader("Anomaly score by coin")
st.caption(
    "Darker means more unusual. Vertical bands across several coins are market-wide events, "
    "not problems of a single coin."
)
st.plotly_chart(score_heatmap(results), width="stretch")

st.subheader("Anomalous days")
only_coin = st.toggle(f"Only {COIN_NAMES.get(coin_id, coin_id)}", value=False)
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
        "price": st.column_config.NumberColumn("Price (USD)", format="dollar"),
        "return_pct": st.column_config.NumberColumn("Daily return", format="percent"),
        "volume_x": st.column_config.NumberColumn("Volume vs 30-day avg", format="×%.1f"),
        "anomaly_score": st.column_config.NumberColumn("Score", format="%.3f"),
        "coins_anomalous": st.column_config.NumberColumn("Coins anomalous that day"),
    },
)

st.caption(f"Data up to {results['date'].max():%d %b %Y} (UTC).")
