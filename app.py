"""Punto de entrada para `streamlit run app.py` y Streamlit Community Cloud.

El dashboard vive dentro del paquete (crypto_pipeline/dashboard.py) para que también
funcione al instalarlo con pip, con el comando `crypto-anomalies dashboard`.
"""

import sys
from pathlib import Path

# Usar siempre el código de src/ de este repositorio. Streamlit Cloud instala el paquete
# una sola vez (y solo lo reinstala si cambia requirements.txt): sin esto, tras un push
# seguiría usando la copia antigua del paquete y no vería los módulos nuevos.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from crypto_pipeline.dashboard import main  # noqa: E402 - después de ajustar sys.path

main()
