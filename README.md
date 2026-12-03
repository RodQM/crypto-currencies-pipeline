# Crypto Market Pipeline

Pipeline ETL que extrae precios de criptomonedas de la API pública de [CoinGecko](https://www.coingecko.com/en/api), los limpia con **pandas**, los guarda en **SQLite** y los muestra en un dashboard de **Streamlit**.

> 🚧 Proyecto en construcción.

## Estructura

```
├── src/crypto_pipeline/   # Código del pipeline
├── tests/                 # Tests con pytest
├── data/                  # Base de datos local (no se sube a Git)
└── pyproject.toml         # Dependencias y configuración
```

## Instalación

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```
