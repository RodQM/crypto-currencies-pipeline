"""Punto de entrada para `streamlit run app.py` y Streamlit Community Cloud.

El dashboard vive dentro del paquete (crypto_pipeline/dashboard.py) para que también
funcione al instalarlo con pip, con el comando `crypto-anomalies dashboard`.
"""

from crypto_pipeline.dashboard import main

main()
