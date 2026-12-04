"""Contratos públicos, DTOs inmutables y protocolo del servicio de predicción."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from typing import Protocol

_PROBABILITY_SUM_TOLERANCE: float = 1e-6
_WARNING_CODE_PATTERN: re.Pattern[str] = re.compile(r"^[a-z][a-z0-9_]*$")
_ONE_HOUR: timedelta = timedelta(hours=1)


class TrafficState(IntEnum):
    """Estados discretos de congestión derivados de la variable `carga`."""

    FLUIDO = 0
    MODERADO = 1
    DENSO = 2
    RETENCION = 3


@dataclass(frozen=True)
class WeatherSummary:
    """Resumen de condiciones meteorológicas horarias asociadas a una predicción.

    Attributes:
        temperature_c: Temperatura horaria en grados Celsius, o ``None`` si falta.
        precipitation_mm: Precipitación horaria en mm, o ``None`` si falta.
        rain_mm: Lluvia horaria en mm (semántica Open-Meteo), o ``None`` si falta.
        visibility_m: Visibilidad horaria en metros, o ``None`` si falta.
        wind_speed_kmh: Velocidad del viento en km/h, o ``None`` si falta.
        weather_code: Código meteorológico WMO, o ``None`` si falta.
        source: Identificador de la fuente meteorológica (p. ej. ``open_meteo`` o ``mock``).
    """

    temperature_c: float | None
    precipitation_mm: float | None
    rain_mm: float | None
    visibility_m: float | None
    wind_speed_kmh: float | None
    weather_code: int | None
    source: str


@dataclass(frozen=True)
class ForecastRequest:
    """Petición de predicción horaria para un sensor M30 en ``[start_at, end_at)``.

    Attributes:
        sensor_id: Identificador entero del punto de medida M30.
        start_at: Inicio del intervalo (incluido), con zona horaria explícita.
        end_at: Fin del intervalo (excluido), con zona horaria explícita.
    """

    sensor_id: int
    start_at: datetime
    end_at: datetime


@dataclass(frozen=True)
class ForecastPoint:
    """Predicción horaria de estado de tráfico, demora y meteorología.

    Attributes:
        timestamp: Instante horario de la predicción (con zona horaria).
        traffic_state: Estado previsto con mayor probabilidad (desempate por menor código).
        state_probabilities: Probabilidades para los 4 estados de ``TrafficState``.
        delay_minutes_per_km: Demora adicional estimada en minutos por kilómetro (>= 0).
        weather_summary: Condiciones meteorológicas empleadas para esta hora.
        warnings: Tupla de códigos de aviso no bloqueantes en ``snake_case`` sin duplicados.
    """

    timestamp: datetime
    traffic_state: TrafficState
    state_probabilities: dict[TrafficState, float]
    delay_minutes_per_km: float
    weather_summary: WeatherSummary
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        """Valida los invariantes estructurales del punto de predicción."""
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("ForecastPoint.timestamp debe incluir zona horaria.")

        if not isinstance(self.traffic_state, TrafficState):
            raise ValueError("ForecastPoint.traffic_state debe ser una instancia de TrafficState.")

        expected_states = set(TrafficState)
        if set(self.state_probabilities.keys()) != expected_states:
            raise ValueError(
                "ForecastPoint.state_probabilities debe contener exactamente "
                "las 4 clases de TrafficState."
            )

        copied_probabilities: dict[TrafficState, float] = {}
        for state in TrafficState:
            raw_prob = self.state_probabilities[state]
            if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
                raise ValueError(f"Probabilidad inválida para {state.name}: {raw_prob!r}.")
            prob = float(raw_prob)
            if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
                raise ValueError(
                    f"La probabilidad de {state.name} debe ser finita y estar en [0.0, 1.0]."
                )
            copied_probabilities[state] = prob

        total_probability = sum(copied_probabilities.values())
        if abs(total_probability - 1.0) > _PROBABILITY_SUM_TOLERANCE:
            raise ValueError(
                f"Las probabilidades deben sumar 1.0 (±{_PROBABILITY_SUM_TOLERANCE}); "
                f"suma actual: {total_probability}."
            )

        max_prob = max(copied_probabilities.values())
        expected_state = min(
            state for state, prob in copied_probabilities.items() if prob == max_prob
        )
        if self.traffic_state != expected_state:
            raise ValueError(
                f"traffic_state={self.traffic_state.name} no coincide con la clase "
                f"de mayor probabilidad ({expected_state.name})."
            )

        if isinstance(self.delay_minutes_per_km, bool) or not isinstance(
            self.delay_minutes_per_km, (int, float)
        ):
            raise ValueError("delay_minutes_per_km debe ser un número finito >= 0.0.")
        delay = float(self.delay_minutes_per_km)
        if not math.isfinite(delay) or delay < 0.0:
            raise ValueError("delay_minutes_per_km debe ser un float finito >= 0.0.")

        if not isinstance(self.warnings, tuple):
            raise ValueError("warnings debe ser una tupla de códigos en snake_case.")
        seen_warnings: set[str] = set()
        for code in self.warnings:
            if not isinstance(code, str) or not _WARNING_CODE_PATTERN.match(code):
                raise ValueError(f"Código de aviso inválido (se espera snake_case): {code!r}.")
            if code in seen_warnings:
                raise ValueError(f"Código de aviso duplicado en warnings: {code!r}.")
            seen_warnings.add(code)

        # Copia defensiva para evitar compartir el mismo diccionario entre distintos puntos.
        object.__setattr__(self, "state_probabilities", copied_probabilities)
        object.__setattr__(self, "delay_minutes_per_km", delay)


@dataclass(frozen=True)
class ForecastResult:
    """Resultado completo de una consulta de predicción horaria.

    Attributes:
        sensor_id: Identificador entero del sensor consultado.
        sensor_name: Nombre legible del punto de medida.
        points: Tupla ordenada de puntos horarios contiguos en UTC sin huecos.
        generated_at: Instante de generación del resultado (con zona horaria).
        model_version: Versión del artefacto de modelo o del servicio mock.
    """

    sensor_id: int
    sensor_name: str
    points: tuple[ForecastPoint, ...]
    generated_at: datetime
    model_version: str

    def __post_init__(self) -> None:
        """Valida los invariantes temporales del resultado agregado."""
        if self.generated_at.tzinfo is None or self.generated_at.utcoffset() is None:
            raise ValueError("ForecastResult.generated_at debe incluir zona horaria.")

        if not isinstance(self.points, tuple):
            raise ValueError("ForecastResult.points debe ser una tupla de ForecastPoint.")

        previous_utc: datetime | None = None
        for point in self.points:
            current_utc = point.timestamp.astimezone(timezone.utc)
            if previous_utc is not None and (current_utc - previous_utc) != _ONE_HOUR:
                raise ValueError(
                    "ForecastResult.points debe contener horas UTC estrictamente "
                    "crecientes y contiguas (paso de 1 hora sin huecos)."
                )
            previous_utc = current_utc


class PredictionService(Protocol):
    """Contrato común para el servicio real de predicción y su doble de pruebas."""

    def predict(self, request: ForecastRequest) -> ForecastResult:
        """Devuelve la predicción horaria para ``[start_at, end_at)`` o lanza ``PredictionError``.

        Args:
            request: Petición con el sensor y el intervalo horario futuro solicitado.

        Returns:
            Resultado horario completo con estado, probabilidades, demora y clima.

        Raises:
            PredictionError: Si la petición es inválida, el sensor es desconocido,
                falta previsión meteorológica o el modelo no está disponible.
        """
        ...
