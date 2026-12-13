"""Punto de entrada del contenedor ``fastapi``.

La API vive en el paquete del TP (``src/burnout/api.py``), que docker-compose monta en
``/app/src``: así la prueban los tests y la usa el contenedor sin duplicar código.
"""

import logging

# Sin esto, uvicorn solo muestra sus propios logs y las líneas de cada predicción
# (logger "burnout.api") no aparecen en `docker logs fastapi`.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from burnout.api import app  # noqa: E402, F401
