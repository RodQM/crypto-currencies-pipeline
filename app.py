"""Punto de entrada para `streamlit run app.py` y Streamlit Community Cloud.

El dashboard vive dentro del paquete (crypto_pipeline/dashboard.py) para que también
funcione al instalarlo con pip, con el comando `crypto-anomalies dashboard`.
"""

import sys
from pathlib import Path

# Usar siempre el código de src/ de este repositorio. Streamlit Cloud instala el paquete
# una sola vez (y solo lo reinstala si cambia requirements.txt): sin esto, tras un push
# seguiría usando la copia antigua del paquete y no vería los módulos nuevos.
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Además, tras un push Streamlit Cloud no reinicia Python: vuelve a ejecutar este archivo en
# el mismo proceso, que puede tener en memoria (sys.modules) la copia antigua del paquete.
# Si es así, la olvidamos para que se importe la de src/. Si ya es la de src/, no se toca
# (así se conserva la caché del dashboard entre interacciones).
for name in [m for m in sys.modules if m.split(".")[0] == "crypto_pipeline"]:
    module_file = getattr(sys.modules[name], "__file__", None) or ""
    if not Path(module_file).resolve().is_relative_to(SRC):
        del sys.modules[name]

from crypto_pipeline.dashboard import main  # noqa: E402 - después de ajustar sys.path

main()
