"""Etapa 7 - Comando de terminal `crypto-anomalies`.

Ejemplos:
    crypto-anomalies analyze                         # top 10, con el dataset diario público
    crypto-anomalies analyze --coins cardano,monero --update
    crypto-anomalies analyze --output anomalies.csv  # todos los resultados en un archivo
    crypto-anomalies events                          # días con eventos de todo el mercado
    crypto-anomalies update --coins dogecoin         # descarga datos de CoinGecko
    crypto-anomalies dashboard                       # abre el dashboard en el navegador

Los mensajes que ve el usuario están en inglés porque el comando es público.
"""

import argparse
import logging
import subprocess
import sys
import time
import urllib.request
import webbrowser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_pipeline.anomaly import DEFAULT_COINS, analyze, market_event_threshold, update_history
from crypto_pipeline.dataset import DEFAULT_DATASET_URL, import_dataset
from crypto_pipeline.load import DEFAULT_DB_PATH

PACKAGE_NAME = "crypto-anomaly-detector"  # nombre en PyPI (pip install ...)


def package_version() -> str:
    try:
        return version(PACKAGE_NAME)
    except PackageNotFoundError:  # ejecutando sin instalar el paquete
        return "unknown"


def parse_coins(values: list[str] | None) -> list[str]:
    """Acepta `--coins a b`, `--coins a,b` o una mezcla. Sin valor: el top 10."""
    if not values:
        return list(DEFAULT_COINS)
    coins = [c.strip().lower() for v in values for c in v.split(",") if c.strip()]
    return list(dict.fromkeys(coins))  # sin duplicados, en el mismo orden


def contamination_type(text: str) -> float:
    """Valida --contamination: un número entre 0 y 0.5 (límite de scikit-learn)."""
    value = float(text)
    if not 0 < value <= 0.5:
        raise argparse.ArgumentTypeError("must be between 0 and 0.5, e.g. 0.03")
    return value


# --- Datos -----------------------------------------------------------------------


def download(coins: list[str], db: Path) -> list[str]:
    """Descarga de CoinGecko avisando antes, porque tarda (~3 s por moneda o más)."""
    print(
        f"Downloading {len(coins)} coin(s) from CoinGecko (about {3 * len(coins)} s, "
        "longer if the API asks to slow down)...",
        file=sys.stderr,
    )
    return update_history(coins, db_path=db)


def prepare_data(args: argparse.Namespace, coins: list[str]) -> None:
    """Deja los datos listos según las opciones: API (--update), dataset público u offline."""
    if args.update:
        failed = download(coins, args.db)
        if failed:
            print(f"Warning: could not download {', '.join(failed)}.", file=sys.stderr)
    elif not args.offline:
        rows = import_dataset(args.db, args.dataset)
        if rows == 0:
            print(
                "Warning: the daily dataset is not available; using the data already saved.",
                file=sys.stderr,
            )


def readable(results: pd.DataFrame) -> pd.DataFrame:
    """Resultados con unidades fáciles de leer (para la terminal y los archivos)."""
    out = results.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["daily_return"] = np.exp(out["return_1d"]) - 1
    out["volume_vs_30d_avg"] = np.exp(out["volume_ratio_30d"])
    return out


def run_analysis(args: argparse.Namespace) -> pd.DataFrame | None:
    coins = parse_coins(args.coins)
    prepare_data(args, coins)
    results = analyze(coins, db_path=args.db, contamination=args.contamination)
    if results.empty:
        print(
            "No data to analyze. Run again with --update to download it from CoinGecko.",
            file=sys.stderr,
        )
        return None
    missing = sorted(set(coins) - set(results["coin_id"]))
    if missing:
        print(
            f"Note: no data for {', '.join(missing)} (try --update).",
            file=sys.stderr,
        )
    return readable(results)


# --- Subcomandos ------------------------------------------------------------------


def cmd_analyze(args: argparse.Namespace) -> int:
    results = run_analysis(args)
    if results is None:
        return 1

    anomalies = results[results["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    n_coins = results["coin_id"].nunique()
    print(
        f"{len(anomalies)} anomalous days out of {len(results)} analyzed "
        f"({n_coins} coin{'s' if n_coins != 1 else ''}, data up to {results['date'].max()}).\n"
    )
    print(f"Top {min(args.top, len(anomalies))} most anomalous days:")
    top = anomalies.head(args.top)
    table = pd.DataFrame(
        {
            "coin": top["coin_id"],
            "date": top["date"],
            "price_usd": top["price"].map(lambda p: f"{p:,.2f}" if p >= 1 else f"{p:.4g}"),
            "daily_return": top["daily_return"].map("{:+.1%}".format),
            "volume_vs_avg": top["volume_vs_30d_avg"].map("x{:.1f}".format),
            "score": top["anomaly_score"].map("{:.3f}".format),
            "coins_that_day": top["coins_anomalous"],
        }
    )
    print(table.to_string(index=False))

    if args.output:
        save(results, args.output)
    return 0


def cmd_events(args: argparse.Namespace) -> int:
    results = run_analysis(args)
    if results is None:
        return 1

    n_coins = results["coin_id"].nunique()
    threshold = market_event_threshold(n_coins)
    events = (
        results[results["market_event"]]
        .groupby("date")["coin_id"]
        .agg(lambda c: ", ".join(sorted(c)))
        .sort_index(ascending=False)
    )
    print(
        f"{len(events)} market-wide events: days when {threshold} or more "
        f"of the {n_coins} coins were anomalous at once.\n"
    )
    for date, coins in events.items():
        print(f"  {date}  ({coins.count(',') + 1}) {coins}")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    coins = parse_coins(args.coins)
    failed = download(coins, args.db)
    ok = len(coins) - len(failed)
    print(f"Updated {ok} of {len(coins)} coins in {args.db}.")
    if failed:
        print(f"Could not download: {', '.join(failed)}.", file=sys.stderr)
    return 1 if ok == 0 else 0


def wait_until_ready(url: str, timeout: float = 60) -> bool:
    """Espera a que el servidor de Streamlit responda en /_stcore/health."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as response:
                if response.status == 200:
                    return True
        except OSError:
            time.sleep(0.5)
    return False


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Lanza `streamlit run` sobre el dashboard del paquete y abre el navegador.

    Se usa el modo headless para que Streamlit no pregunte por un email la primera vez;
    a cambio, el navegador lo abrimos nosotros cuando el servidor ya responde.
    """
    app = Path(__file__).with_name("dashboard.py")
    url = f"http://localhost:{args.port}"
    command = [
        sys.executable, "-m", "streamlit", "run", str(app),
        "--server.port", str(args.port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        "--theme.base", "light",
        "--theme.primaryColor", "#257de0",
    ]  # fmt: skip
    print(f"Starting the dashboard at {url} (press Ctrl+C to stop)...", file=sys.stderr)
    server = subprocess.Popen(command)
    try:
        if not args.no_browser and wait_until_ready(url):
            webbrowser.open(url)
        return server.wait()
    except KeyboardInterrupt:
        server.terminate()
        return 0


def save(results: pd.DataFrame, path: Path) -> None:
    """Guarda todos los resultados en CSV o JSON según la extensión."""
    columns = [
        "coin_id", "date", "price", "market_cap", "total_volume", "daily_return",
        "volume_vs_30d_avg", "anomaly_score", "is_anomaly", "coins_anomalous", "market_event",
    ]  # fmt: skip
    data = results[columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        data.to_json(path, orient="records", indent=2)
    else:
        data.to_csv(path, index=False)
    print(f"\nSaved {len(data)} rows to {path}.")


# --- Argumentos -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crypto-anomalies",
        description="Find unusual days in the crypto market with an Isolation Forest model.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_version()}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress messages")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    # Opciones compartidas
    db = argparse.ArgumentParser(add_help=False)
    db.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"SQLite database (default: {DEFAULT_DB_PATH})",
    )
    coins = argparse.ArgumentParser(add_help=False)
    coins.add_argument(
        "--coins",
        nargs="+",
        metavar="ID",
        help="CoinGecko coin ids, e.g. bitcoin,dogecoin (default: top 10)",
    )
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument(
        "--contamination",
        type=contamination_type,
        default=0.03,
        help="expected share of anomalous days (default: 0.03, about 11 a year)",
    )
    source = model.add_mutually_exclusive_group()
    source.add_argument(
        "--update", action="store_true", help="download fresh data from CoinGecko first"
    )
    source.add_argument(
        "--offline", action="store_true", help="only use the data already saved locally"
    )
    model.add_argument("--dataset", default=DEFAULT_DATASET_URL, help=argparse.SUPPRESS)

    p = sub.add_parser("analyze", parents=[coins, model, db], help="list the most anomalous days")
    p.add_argument("--top", type=int, default=10, help="how many days to show (default: 10)")
    p.add_argument("-o", "--output", type=Path, help="save all results to a .csv or .json file")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("events", parents=[coins, model, db], help="list market-wide events")
    p.set_defaults(func=cmd_events)

    p = sub.add_parser("update", parents=[coins, db], help="download data from CoinGecko")
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("dashboard", help="open the interactive dashboard in your browser")
    p.add_argument("--port", type=int, default=8501, help="local port (default: 8501)")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    p.set_defaults(func=cmd_dashboard)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
