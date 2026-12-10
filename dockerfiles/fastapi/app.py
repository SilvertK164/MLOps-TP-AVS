"""Punto de entrada del contenedor ``fastapi``.

La API vive en el paquete del TP (``src/burnout/api.py``), que docker-compose monta en
``/app/src``: así la prueban los tests y la usa el contenedor sin duplicar código.
"""

from burnout.api import app  # noqa: F401
