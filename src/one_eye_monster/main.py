"""Punto de entrada y composición de dependencias de O.N.E. E.Y.E. M.O.N.S.T.E.R."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from one_eye_monster.data.open_meteo import HttpGetFn, OpenMeteoClient
from one_eye_monster.data.sensor_catalog import MadridSensorCatalogLoader
from one_eye_monster.data.weather_cache import FileWeatherCache
from one_eye_monster.models.artifact import ModelArtifact
from one_eye_monster.models.errors import ModelUnavailableError
from one_eye_monster.models.inference import TrafficPredictor
from one_eye_monster.models.request_validation import Clock
from one_eye_monster.models.service import TrafficPredictionService
from one_eye_monster.tui.app import OneEyeMonsterApp
from one_eye_monster.tui.mocks import MockPredictionService

DEFAULT_MODELS_DIR: Path = Path("models")
DEFAULT_SENSOR_CATALOG_PATH: Path = Path("data") / "raw" / "pmed_ubicacion.csv"
DEFAULT_WEATHER_CACHE_DIR: Path = Path("data") / "cache" / "open_meteo"


def _project_root() -> Path:
    """Resuelve la raíz del proyecto de forma relativa al paquete instalado."""
    return Path(__file__).resolve().parents[2]


def _resolve_relative_path(raw_path: Path | str, base_dir: Path) -> Path:
    """Resuelve una ruta relativa respecto a ``base_dir`` conservando rutas explícitas."""
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (base_dir / candidate)


def _discover_latest_model_dir(models_root: Path) -> Path:
    """Localiza un directorio de artefacto válido dentro de ``models/``."""
    if not models_root.is_dir():
        raise ModelUnavailableError(f"No existe el directorio de modelos: {models_root}")

    if (models_root / "metadata.json").is_file():
        return models_root

    candidates = sorted(
        p for p in models_root.iterdir() if p.is_dir() and (p / "metadata.json").is_file()
    )
    if not candidates:
        raise ModelUnavailableError(
            f"No se encontró ningún artefacto de modelo versionado en {models_root}. "
            "Ejecute con --demo para abrir el modo de demostración."
        )
    return candidates[-1]


def create_app(
    *,
    demo: bool = False,
    model_dir: Path | None = None,
    sensor_catalog_path: Path | None = None,
    weather_cache_dir: Path | None = None,
    base_dir: Path | None = None,
    http_get: HttpGetFn | None = None,
    clock: Clock | None = None,
) -> OneEyeMonsterApp:
    """Compone las dependencias de la aplicación una sola vez y devuelve ``OneEyeMonsterApp``.

    Nunca realiza un *fallback* silencioso a ``MockPredictionService`` si falla la
    carga del artefacto real o del catálogo de sensores.

    Args:
        demo: Si es ``True``, entrega ``MockPredictionService`` en memoria.
        model_dir: Ruta al directorio del artefacto versionado (o variable ``OEM_MODEL_DIR``).
        sensor_catalog_path: Ruta al CSV del catálogo M30 (o ``OEM_SENSOR_CATALOG_PATH``).
        weather_cache_dir: Ruta de la caché de Open-Meteo (o ``OEM_WEATHER_CACHE_DIR``).
        base_dir: Directorio base para rutas relativas (por defecto raíz del proyecto).
        http_get: Función HTTP GET inyectable (para pruebas offline).
        clock: Reloj UTC inyectable.

    Returns:
        Instancia configurada de ``OneEyeMonsterApp``.

    Raises:
        ModelUnavailableError: Si el artefacto real no existe o no supera la validación.
    """
    if demo:
        mock_service = MockPredictionService(clock=clock)
        return OneEyeMonsterApp(
            service=mock_service,
            supported_sensors=mock_service.supported_sensors,
        )

    root = _project_root() if base_dir is None else Path(base_dir)

    raw_model = model_dir or os.environ.get("OEM_MODEL_DIR") or DEFAULT_MODELS_DIR
    raw_catalog = (
        sensor_catalog_path
        or os.environ.get("OEM_SENSOR_CATALOG_PATH")
        or DEFAULT_SENSOR_CATALOG_PATH
    )
    raw_cache = (
        weather_cache_dir
        or os.environ.get("OEM_WEATHER_CACHE_DIR")
        or DEFAULT_WEATHER_CACHE_DIR
    )

    resolved_model_dir = _discover_latest_model_dir(_resolve_relative_path(raw_model, root))
    resolved_catalog = _resolve_relative_path(raw_catalog, root)
    resolved_cache = _resolve_relative_path(raw_cache, root)

    # Carga única del artefacto y del catálogo de sensores al arrancar.
    artifact = ModelArtifact.load(resolved_model_dir)
    if not resolved_catalog.is_file():
        raise ModelUnavailableError(
            f"No se encontró el catálogo de sensores M30 en {resolved_catalog}."
        )
    sensor_catalog_df = MadridSensorCatalogLoader().load_file(resolved_catalog)

    weather_cache = FileWeatherCache(resolved_cache)
    weather_client = OpenMeteoClient(
        cache=weather_cache,
        http_get=http_get,
        clock=clock,
    )
    predictor = TrafficPredictor(artifact)
    service = TrafficPredictionService(
        artifact=artifact,
        sensor_catalog_df=sensor_catalog_df,
        weather_client=weather_client,
        predictor=predictor,
        clock=clock,
    )

    return OneEyeMonsterApp(
        service=service,
        supported_sensors=service.supported_sensors,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos CLI para arrancar la TUI."""
    parser = argparse.ArgumentParser(
        prog="one-eye-monster",
        description="Predicción horaria de tráfico y demoras en la M-30 de Madrid (TUI).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Inicia la TUI con MockPredictionService en memoria (sin modelo ni red).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Ruta al directorio del artefacto de modelo versionado.",
    )
    parser.add_argument(
        "--sensor-catalog",
        type=Path,
        default=None,
        help="Ruta al CSV del catálogo de puntos de medida M30.",
    )
    parser.add_argument(
        "--weather-cache-dir",
        type=Path,
        default=None,
        help="Directorio de caché local para Open-Meteo.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Inicia la aplicación interactiva de consola."""
    args = _build_arg_parser().parse_args(argv)
    app = create_app(
        demo=bool(args.demo),
        model_dir=args.model_dir,
        sensor_catalog_path=args.sensor_catalog,
        weather_cache_dir=args.weather_cache_dir,
    )
    app.run()


if __name__ == "__main__":
    main()
