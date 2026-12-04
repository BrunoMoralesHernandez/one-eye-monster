"""Orquestación del servicio real de predicción horaria (Spec 001 y Spec 005)."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import numpy as np
import pandas as pd

from one_eye_monster.data.weather_cache import WeatherDataError
from one_eye_monster.features.temporal import CalendarOutOfRangeError
from one_eye_monster.models.artifact import ModelArtifact
from one_eye_monster.models.contracts import (
    ForecastPoint,
    ForecastRequest,
    ForecastResult,
    WeatherSummary,
)
from one_eye_monster.models.errors import (
    InvalidForecastRequestError,
    ModelUnavailableError,
    UnknownSensorError,
    WeatherUnavailableError,
)
from one_eye_monster.models.inference import TrafficPredictor
from one_eye_monster.models.request_validation import Clock, validate_forecast_request

WEATHER_MISSING_WARNING_CODES: dict[str, str] = {
    "temperature_c": "weather_temperature_missing",
    "precipitation_mm": "weather_precipitation_missing",
    "rain_mm": "weather_rain_missing",
    "visibility_m": "weather_visibility_missing",
    "wind_speed_kmh": "weather_wind_speed_missing",
    "weather_code": "weather_code_missing",
}

_WEATHER_COLUMNS_ORDER: tuple[str, ...] = (
    "temperature_c",
    "precipitation_mm",
    "rain_mm",
    "visibility_m",
    "wind_speed_kmh",
    "weather_code",
)


class ForecastWeatherClient(Protocol):
    """Protocolo mínimo de cliente meteorológico consumido por ``TrafficPredictionService``."""

    def fetch_forecast(
        self,
        *,
        latitude: float,
        longitude: float,
        hours_utc: Collection[datetime],
        source_location_id: str | None = None,
    ) -> pd.DataFrame:
        """Devuelve la previsión meteorológica horaria para ``hours_utc``."""
        ...


@dataclass(frozen=True)
class _SensorInfo:
    """Metadatos mínimos de un sensor M30 soportado en memoria."""

    sensor_id: int
    sensor_name: str
    latitude: float
    longitude: float
    utm_x: float
    utm_y: float


def _index_supported_sensors(
    sensor_catalog_df: pd.DataFrame,
    supported_sensor_ids: Collection[int],
) -> dict[int, _SensorInfo]:
    """Construye el índice de sensores presentes en el catálogo con coordenadas y en el modelo."""
    supported_set = {int(s) for s in supported_sensor_ids}
    indexed: dict[int, _SensorInfo] = {}
    if sensor_catalog_df.empty:
        return indexed

    for row in sensor_catalog_df.itertuples(index=False):
        sid = int(row.sensor_id)
        if sid not in supported_set:
            continue
        lat = float(getattr(row, "latitude", np.nan))
        lon = float(getattr(row, "longitude", np.nan))
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        utm_x = float(getattr(row, "utm_x", np.nan))
        utm_y = float(getattr(row, "utm_y", np.nan))
        name = str(getattr(row, "sensor_name", f"Sensor M30 {sid}")).strip() or f"Sensor M30 {sid}"
        indexed[sid] = _SensorInfo(
            sensor_id=sid,
            sensor_name=name,
            latitude=lat,
            longitude=lon,
            utm_x=utm_x,
            utm_y=utm_y,
        )
    return indexed


def _to_optional_float(value: object) -> float | None:
    """Convierte un valor tabular a ``float`` o ``None`` si es nulo/no finito."""
    if value is None or pd.isna(value):
        return None
    f_val = float(value)
    return f_val if np.isfinite(f_val) else None


def _to_optional_int(value: object) -> int | None:
    """Convierte un valor tabular a ``int`` o ``None`` si es nulo/no finito."""
    if value is None or pd.isna(value):
        return None
    f_val = float(value)
    return round(f_val) if np.isfinite(f_val) else None


class TrafficPredictionService:
    """Implementación real de ``PredictionService`` que orquesta clima, features e inferencia.

    Flujo por consulta (Spec 005 §4.1):
    1. Valida ``ForecastRequest`` (sin efectos laterales si falla).
    2. Valida que ``sensor_id`` está soportado y dispone de coordenadas válidas.
    3. Solicita el pronóstico meteorológico en lote a través de caché local.
    4. Construye la tabla de entrada y aplica ``feature_pipeline.transform`` (nunca ``fit``).
    5. Ejecuta ``TrafficPredictor.predict_batch``.
    6. Empaqueta ``ForecastResult`` con ``WeatherSummary`` y códigos de ``warnings``.
    """

    def __init__(
        self,
        *,
        artifact: ModelArtifact,
        sensor_catalog_df: pd.DataFrame,
        weather_client: ForecastWeatherClient,
        feature_pipeline: Any | None = None,
        predictor: TrafficPredictor | None = None,
        clock: Clock | None = None,
    ) -> None:
        """Inicializa el servicio real con sus dependencias ya cargadas una sola vez.

        Args:
            artifact: Artefacto de modelo validado.
            sensor_catalog_df: Catálogo normalizado de sensores M30.
            weather_client: Cliente de previsión meteorológica (con caché local).
            feature_pipeline: Pipeline de features ajustado; si es ``None`` usa
                ``artifact.feature_pipeline``.
            predictor: Predictor puro; si es ``None`` construye ``TrafficPredictor(artifact)``.
            clock: Reloj UTC inyectable para validación temporal y ``generated_at``.

        Raises:
            ModelUnavailableError: Si el artefacto no aporta ``feature_pipeline``.
        """
        resolved_pipeline = (
            artifact.feature_pipeline if feature_pipeline is None else feature_pipeline
        )
        if resolved_pipeline is None:
            raise ModelUnavailableError(
                "El artefacto cargado no contiene un TrafficFeaturePipeline ajustado."
            )

        self._artifact: ModelArtifact = artifact
        self._feature_pipeline: Any = resolved_pipeline
        self._weather_client: ForecastWeatherClient = weather_client
        self._predictor: TrafficPredictor = (
            TrafficPredictor(artifact) if predictor is None else predictor
        )
        self._clock: Clock | None = clock
        self._sensors_by_id: dict[int, _SensorInfo] = _index_supported_sensors(
            sensor_catalog_df,
            artifact.metadata.supported_sensor_ids,
        )

    @property
    def supported_sensors(self) -> tuple[tuple[int, str], ...]:
        """Tupla inmutable ``(sensor_id, sensor_name)`` soportada simultáneamente por modelo y catálogo."""
        return tuple(
            (sid, info.sensor_name)
            for sid, info in sorted(self._sensors_by_id.items(), key=lambda item: item[0])
        )

    def predict(self, request: ForecastRequest) -> ForecastResult:
        """Ejecuta una consulta horaria completa para ``[start_at, end_at)``.

        Args:
            request: Petición con ``sensor_id`` y rango futuro ``[start_at, end_at)``.

        Returns:
            ``ForecastResult`` ordenado por hora UTC sin huecos.

        Raises:
            InvalidForecastRequestError: Si el intervalo horario o el año de calendario no es válido.
            UnknownSensorError: Si ``sensor_id`` no está soportado o carece de coordenadas.
            WeatherUnavailableError: Si falta el pronóstico para alguna hora del rango o
                todas las variables meteorológicas de una hora están ausentes.
            PredictionError: Si falla la inferencia del modelo.
        """
        # 1. Validar petición temporal (0 llamadas a clima o predictor si falla).
        validated = validate_forecast_request(request, clock=self._clock)

        # 2. Validar sensor soportado y con coordenadas (0 llamadas a clima o predictor si falla).
        sensor_info = self._sensors_by_id.get(validated.sensor_id)
        if sensor_info is None:
            raise UnknownSensorError(
                f"El sensor_id={validated.sensor_id} no está soportado por el modelo cargado "
                "o carece de coordenadas válidas en el catálogo."
            )

        # 3. Obtener previsión meteorológica en lote para toda la rejilla UTC.
        try:
            weather_df = self._weather_client.fetch_forecast(
                latitude=sensor_info.latitude,
                longitude=sensor_info.longitude,
                hours_utc=validated.hours_utc,
                source_location_id=f"sensor:{sensor_info.sensor_id}",
            )
        except WeatherUnavailableError:
            raise
        except WeatherDataError as exc:
            raise WeatherUnavailableError(
                f"No hay previsión meteorológica vigente disponible: {exc}"
            ) from exc

        if weather_df.empty or "observed_at_utc" not in weather_df.columns:
            raise WeatherUnavailableError(
                "El cliente meteorológico no devolvió datos para el rango solicitado."
            )

        weather_indexed = weather_df.copy()
        weather_indexed["observed_at_utc"] = pd.to_datetime(
            weather_indexed["observed_at_utc"], utc=True
        ).astype("datetime64[ns, UTC]")
        weather_by_hour: dict[datetime, dict[str, object]] = {
            ts.to_pydatetime(): row
            for ts, row in zip(
                weather_indexed["observed_at_utc"],
                weather_indexed.to_dict(orient="records"),
                strict=True,
            )
        }

        # Verificar cobertura completa de TODAS las horas del rango (sin resultados parciales).
        aligned_rows: list[dict[str, object]] = []
        summaries: list[WeatherSummary] = []
        warnings_per_hour: list[tuple[str, ...]] = []

        for hour_utc in validated.hours_utc:
            w_row = weather_by_hour.get(hour_utc)
            if w_row is None:
                raise WeatherUnavailableError(
                    f"Falta previsión meteorológica para la hora {hour_utc.isoformat()}."
                )

            temp_c = _to_optional_float(w_row.get("temperature_c"))
            precip_mm = _to_optional_float(w_row.get("precipitation_mm"))
            rain_mm = _to_optional_float(w_row.get("rain_mm"))
            vis_m = _to_optional_float(w_row.get("visibility_m"))
            wind_kmh = _to_optional_float(w_row.get("wind_speed_kmh"))
            w_code = _to_optional_int(w_row.get("weather_code"))

            field_values: dict[str, float | int | None] = {
                "temperature_c": temp_c,
                "precipitation_mm": precip_mm,
                "rain_mm": rain_mm,
                "visibility_m": vis_m,
                "wind_speed_kmh": wind_kmh,
                "weather_code": w_code,
            }

            if all(val is None for val in field_values.values()):
                raise WeatherUnavailableError(
                    f"Ausencia total de variables meteorológicas para {hour_utc.isoformat()}."
                )

            hour_warnings = tuple(
                WEATHER_MISSING_WARNING_CODES[col]
                for col in _WEATHER_COLUMNS_ORDER
                if field_values[col] is None
            )
            warnings_per_hour.append(hour_warnings)

            summaries.append(
                WeatherSummary(
                    temperature_c=temp_c,
                    precipitation_mm=precip_mm,
                    rain_mm=rain_mm,
                    visibility_m=vis_m,
                    wind_speed_kmh=wind_kmh,
                    weather_code=w_code,
                    source="open_meteo",
                )
            )

            aligned_rows.append(
                {
                    "sensor_id": sensor_info.sensor_id,
                    "hour_utc": hour_utc,
                    "temperature_c": np.nan if temp_c is None else temp_c,
                    "precipitation_mm": np.nan if precip_mm is None else precip_mm,
                    "rain_mm": np.nan if rain_mm is None else rain_mm,
                    "visibility_m": np.nan if vis_m is None else vis_m,
                    "wind_speed_kmh": np.nan if wind_kmh is None else wind_kmh,
                    "weather_code": pd.NA if w_code is None else w_code,
                    "latitude": sensor_info.latitude,
                    "longitude": sensor_info.longitude,
                    "utm_x": sensor_info.utm_x,
                    "utm_y": sensor_info.utm_y,
                }
            )

        input_df = pd.DataFrame(aligned_rows)
        input_df["hour_utc"] = pd.to_datetime(input_df["hour_utc"], utc=True).astype(
            "datetime64[ns, UTC]"
        )

        # 4. Transformar features (nunca fit).
        try:
            features_df = self._feature_pipeline.transform(input_df)
        except CalendarOutOfRangeError as exc:
            raise InvalidForecastRequestError(str(exc)) from exc

        # 5. Ejecutar inferencia pura.
        raw_predictions = self._predictor.predict_batch(
            features_df,
            sensor_ids=[sensor_info.sensor_id] * len(validated.hours_utc),
        )

        # 6. Empaquetar ForecastResult.
        points = tuple(
            ForecastPoint(
                timestamp=hour_utc,
                traffic_state=raw_pred.traffic_state,
                state_probabilities=raw_pred.state_probabilities,
                delay_minutes_per_km=raw_pred.delay_minutes_per_km,
                weather_summary=weather_summary,
                warnings=hour_warnings,
            )
            for hour_utc, raw_pred, weather_summary, hour_warnings in zip(
                validated.hours_utc,
                raw_predictions,
                summaries,
                warnings_per_hour,
                strict=True,
            )
        )

        return ForecastResult(
            sensor_id=sensor_info.sensor_id,
            sensor_name=sensor_info.sensor_name,
            points=points,
            generated_at=validated.validated_at_utc,
            model_version=self._artifact.metadata.model_version,
        )
