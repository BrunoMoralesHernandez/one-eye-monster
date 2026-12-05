"""Servicio mock determinista en memoria para desarrollo y pruebas de la TUI."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime, timezone

from one_eye_monster.models.contracts import (
    ForecastPoint,
    ForecastRequest,
    ForecastResult,
    TrafficState,
    WeatherSummary,
)
from one_eye_monster.models.errors import (
    ModelUnavailableError,
    UnknownSensorError,
    WeatherUnavailableError,
)
from one_eye_monster.models.request_validation import (
    MADRID_TZ,
    Clock,
    validate_forecast_request,
)

MOCK_MODEL_VERSION: str = "mock-v1"

DEFAULT_MOCK_SENSORS: dict[int, str] = {
    1001: "M-30 KM 12.4 (North)",
    1002: "M-30 KM 18.2 (South)",
    1003: "M-30 KM 5.7 (West)",
}

_MISSING_FIELD_TO_WARNING: dict[str, str] = {
    "temperature_c": "weather_temperature_missing",
    "precipitation_mm": "weather_precipitation_missing",
    "rain_mm": "weather_rain_missing",
    "visibility_m": "weather_visibility_missing",
    "wind_speed_kmh": "weather_wind_speed_missing",
    "weather_code": "weather_code_missing",
}


def _normalize_utc_instant(dt: datetime, param_name: str) -> datetime:
    """Convierte un instante con zona horaria a UTC.

    Args:
        dt: Fecha-hora con zona horaria.
        param_name: Nombre del parámetro para mensajes de error.

    Returns:
        Instante normalizado a ``timezone.utc``.

    Raises:
        ValueError: Si ``dt`` no contiene información de zona horaria.
    """
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{param_name} debe contener únicamente datetimes con zona horaria.")
    return dt.astimezone(timezone.utc)


def _select_traffic_state(probabilities: Mapping[TrafficState, float]) -> TrafficState:
    """Devuelve el estado con mayor probabilidad (desempate por menor código numérico)."""
    max_prob = max(probabilities.values())
    return min(state for state, prob in probabilities.items() if prob == max_prob)


def _deterministic_profile(
    sensor_id: int,
    hour_utc: datetime,
) -> tuple[dict[TrafficState, float], float, WeatherSummary]:
    """Calcula probabilidades, demora y resumen meteorológico deterministas para una hora.

    Args:
        sensor_id: Identificador del sensor M30.
        hour_utc: Instante horario en UTC.

    Returns:
        Tupla ``(state_probabilities, delay_minutes_per_km, weather_summary)``.
    """
    local_dt = hour_utc.astimezone(MADRID_TZ)
    hour = local_dt.hour
    is_weekday = local_dt.weekday() < 5
    sensor_shift = (sensor_id % 3) * 150  # Desplazamiento determinista en puntos básicos.

    if is_weekday and hour in (8, 9, 18, 19):
        # Hora punta laborable: predomina Denso o Retención.
        bp_fluido = 600
        bp_moderado = 1900
        bp_denso = 4300 - sensor_shift
        bp_retencion = 10000 - (bp_fluido + bp_moderado + bp_denso)
        delay = round(2.8 + (sensor_id % 3) * 0.65, 2)
    elif is_weekday and 7 <= hour <= 20:
        # Franja diurna laborable: predomina Moderado.
        bp_fluido = 2400 - sensor_shift
        bp_moderado = 5100 + sensor_shift
        bp_denso = 1900
        bp_retencion = 10000 - (bp_fluido + bp_moderado + bp_denso)
        delay = round(1.15 + (sensor_id % 3) * 0.25, 2)
    elif 10 <= hour <= 21:
        # Fin de semana diurno: Fluido / Moderado.
        bp_fluido = 5800 - sensor_shift
        bp_moderado = 3000 + sensor_shift
        bp_denso = 900
        bp_retencion = 10000 - (bp_fluido + bp_moderado + bp_denso)
        delay = round(0.45 + (sensor_id % 3) * 0.15, 2)
    else:
        # Madrugada / noche: tráfico Fluido.
        bp_fluido = 8500 - sensor_shift
        bp_moderado = 1100 + sensor_shift
        bp_denso = 300
        bp_retencion = 10000 - (bp_fluido + bp_moderado + bp_denso)
        delay = round(0.1 + (sensor_id % 3) * 0.05, 2)

    probabilities: dict[TrafficState, float] = {
        TrafficState.FLUIDO: bp_fluido / 10000.0,
        TrafficState.MODERADO: bp_moderado / 10000.0,
        TrafficState.DENSO: bp_denso / 10000.0,
        TrafficState.RETENCION: bp_retencion / 10000.0,
    }

    temperature_c = round(10.0 + ((hour - 4) % 24) * 0.45 + (sensor_id % 3) * 0.2, 1)
    precipitation_mm = 0.0 if (hour + sensor_id) % 6 != 0 else 0.4
    rain_mm = precipitation_mm
    visibility_m = 10000.0 if precipitation_mm == 0.0 else 6500.0
    wind_speed_kmh = round(8.0 + (hour % 5) * 1.5, 1)
    weather_code = 1 if precipitation_mm == 0.0 else 61

    weather = WeatherSummary(
        temperature_c=temperature_c,
        precipitation_mm=precipitation_mm,
        rain_mm=rain_mm,
        visibility_m=visibility_m,
        wind_speed_kmh=wind_speed_kmh,
        weather_code=weather_code,
        source="mock",
    )

    return probabilities, delay, weather


class MockPredictionService:
    """Implementación determinista en memoria del protocolo ``PredictionService``.

    Aplica el mismo validador de ``ForecastRequest`` que el servicio real y permite
    simular bajo demanda ``UnknownSensorError``, ``WeatherUnavailableError``,
    ``ModelUnavailableError`` y avisos no bloqueantes por campos meteorológicos ausentes.
    """

    def __init__(
        self,
        *,
        sensors: Mapping[int, str] | None = None,
        clock: Clock | None = None,
        model_version: str = MOCK_MODEL_VERSION,
        simulate_model_unavailable: bool = False,
        simulate_weather_unavailable: bool = False,
        unavailable_weather_hours: Collection[datetime] = (),
        missing_weather_fields: Mapping[datetime, Collection[str]] | None = None,
    ) -> None:
        """Inicializa el servicio mock con datos y fallos simulados opcionales.

        Args:
            sensors: Catálogo en memoria ``{sensor_id: sensor_name}``. Si es ``None``,
                usa ``DEFAULT_MOCK_SENSORS``.
            clock: Reloj inyectable con zona horaria para validación y ``generated_at``.
            model_version: Versión de modelo reportada en ``ForecastResult``.
            simulate_model_unavailable: Si es ``True``, lanza ``ModelUnavailableError``
                tras validar la petición y el sensor.
            simulate_weather_unavailable: Si es ``True``, lanza ``WeatherUnavailableError``
                tras validar la petición y el sensor.
            unavailable_weather_hours: Horas específicas (con zona horaria) sin cobertura
                meteorológica simulada; si alguna cae en ``[start_at, end_at)``, lanza
                ``WeatherUnavailableError``.
            missing_weather_fields: Mapa opcional ``{instante_aware: campos_ausentes}``
                para simular variables imputadas (``None`` en ``WeatherSummary`` + aviso).

        Raises:
            ValueError: Si alguna fecha configurada es *naive* o si se especifica un
                campo meteorológico desconocido en ``missing_weather_fields``.
        """
        self._sensors: dict[int, str] = (
            dict(DEFAULT_MOCK_SENSORS) if sensors is None else dict(sensors)
        )
        self._clock: Clock | None = clock
        self._model_version: str = model_version
        self._simulate_model_unavailable: bool = simulate_model_unavailable
        self._simulate_weather_unavailable: bool = simulate_weather_unavailable
        self._unavailable_weather_hours: frozenset[datetime] = frozenset(
            _normalize_utc_instant(dt, "unavailable_weather_hours")
            for dt in unavailable_weather_hours
        )

        normalized_missing: dict[datetime, tuple[str, ...]] = {}
        if missing_weather_fields is not None:
            for dt, fields in missing_weather_fields.items():
                utc_dt = _normalize_utc_instant(dt, "missing_weather_fields")
                valid_fields: list[str] = []
                for field_name in fields:
                    if field_name not in _MISSING_FIELD_TO_WARNING:
                        raise ValueError(
                            f"Campo meteorológico no soportado en missing_weather_fields: "
                            f"{field_name!r}."
                        )
                    if field_name not in valid_fields:
                        valid_fields.append(field_name)
                normalized_missing[utc_dt] = tuple(valid_fields)
        self._missing_weather_fields: dict[datetime, tuple[str, ...]] = normalized_missing

    @property
    def supported_sensors(self) -> tuple[tuple[int, str], ...]:
        """Devuelve la tupla ordenada ``(sensor_id, sensor_name)`` soportada por el mock."""
        return tuple(sorted(self._sensors.items(), key=lambda item: item[0]))

    def predict(self, request: ForecastRequest) -> ForecastResult:
        """Devuelve una predicción horaria determinista para ``[start_at, end_at)``.

        Args:
            request: Petición con el sensor y rango horario futuro.

        Returns:
            Resultado horario completo cumpliendo los invariantes del Spec 001.

        Raises:
            InvalidForecastRequestError: Si la petición incumple la validación temporal.
            UnknownSensorError: Si ``sensor_id`` no existe en el catálogo del mock.
            ModelUnavailableError: Si se configuró indisponibilidad simulada de modelo.
            WeatherUnavailableError: Si se configuró indisponibilidad meteorológica para
                la consulta o alguna de las horas del rango solicitado.
        """
        validated = validate_forecast_request(request, clock=self._clock)

        if validated.sensor_id not in self._sensors:
            raise UnknownSensorError(
                f"El sensor_id={validated.sensor_id} no está soportado por el servicio mock."
            )

        if self._simulate_model_unavailable:
            raise ModelUnavailableError(
                "Artefacto de modelo no disponible (error simulado por MockPredictionService)."
            )

        if self._simulate_weather_unavailable or any(
            hour_utc in self._unavailable_weather_hours for hour_utc in validated.hours_utc
        ):
            raise WeatherUnavailableError(
                "Previsión meteorológica no disponible para alguna de las horas solicitadas."
            )

        points: list[ForecastPoint] = []
        for hour_utc in validated.hours_utc:
            probabilities, delay, weather = _deterministic_profile(validated.sensor_id, hour_utc)
            missing_fields = self._missing_weather_fields.get(hour_utc, ())
            if missing_fields:
                weather = WeatherSummary(
                    temperature_c=(
                        None if "temperature_c" in missing_fields else weather.temperature_c
                    ),
                    precipitation_mm=(
                        None if "precipitation_mm" in missing_fields else weather.precipitation_mm
                    ),
                    rain_mm=None if "rain_mm" in missing_fields else weather.rain_mm,
                    visibility_m=None if "visibility_m" in missing_fields else weather.visibility_m,
                    wind_speed_kmh=(
                        None if "wind_speed_kmh" in missing_fields else weather.wind_speed_kmh
                    ),
                    weather_code=None if "weather_code" in missing_fields else weather.weather_code,
                    source=weather.source,
                )
                warnings = tuple(_MISSING_FIELD_TO_WARNING[field] for field in missing_fields)
            else:
                warnings = ()

            points.append(
                ForecastPoint(
                    timestamp=hour_utc,
                    traffic_state=_select_traffic_state(probabilities),
                    state_probabilities=probabilities,
                    delay_minutes_per_km=delay,
                    weather_summary=weather,
                    warnings=warnings,
                )
            )

        return ForecastResult(
            sensor_id=validated.sensor_id,
            sensor_name=self._sensors[validated.sensor_id],
            points=tuple(points),
            generated_at=validated.validated_at_utc,
            model_version=self._model_version,
        )
