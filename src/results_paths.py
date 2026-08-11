"""
Rutas de salida unificadas para evitar que se acumulen demasiados archivos.

Por defecto, todos los resultados se guardan en:
    Entradas/validaciones/YYYY-MM-DD/

Dentro de esa carpeta se usan nombres estables para que los archivos
se actualicen en lugar de multiplicarse en cada corrida.
"""

import os
from datetime import date, datetime

from ems_core import ROOT_DIR

RESULTS_DIR_ENV = "EMS_RESULTS_DIR"


def today_stamp():
    return date.today().isoformat()


def timestamp_stamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def create_run_results_dir(prefix: str = "evidencia"):
    base_dir = os.path.join(ROOT_DIR, "Entradas", "validaciones", today_stamp())
    os.makedirs(base_dir, exist_ok=True)

    candidate = os.path.join(base_dir, f"{prefix}_{timestamp_stamp()}")
    if not os.path.exists(candidate):
        os.makedirs(candidate, exist_ok=True)
        return candidate

    suffix = 1
    while True:
        fallback = f"{candidate}_{suffix:02d}"
        if not os.path.exists(fallback):
            os.makedirs(fallback, exist_ok=True)
            return fallback
        suffix += 1


def active_results_dir():
    forced_dir = os.environ.get(RESULTS_DIR_ENV)
    if forced_dir:
        os.makedirs(forced_dir, exist_ok=True)
        return os.path.abspath(forced_dir)
    return daily_results_dir()


def daily_results_dir(day: str = None):
    stamp = day or today_stamp()
    results_dir = os.path.join(ROOT_DIR, "Entradas", "validaciones", stamp)
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def stable_file_path(stem: str, extension: str, day: str = None):
    ext = extension if extension.startswith(".") else f".{extension}"
    base_dir = daily_results_dir(day=day) if day is not None else active_results_dir()
    return os.path.join(base_dir, f"{stem}{ext}")


def sanitize_fragment(value: str):
    return str(value).replace("\\", "_").replace("/", "_").replace(" ", "_")
