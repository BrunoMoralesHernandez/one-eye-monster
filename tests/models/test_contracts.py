"""Tests unitarios para DTOs, invariantes y jerarquía de errores del Spec 001."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone

import pytest

from one_eye_monster.models.contracts import (
    ForecastPoint,
    ForecastRequest,
    ForecastResult,
    TrafficState,
    WeatherSummary,
)
from one_eye_monster.models.errors import (
    InvalidForecastRequestError,
    ModelUnavailableError,
    PredictionError,
    UnknownSensorError,
    WeatherUnavailableError,
)


def _sample_weather() -> WeatherSummary:
    """Construye un WeatherSummary válido de ejemplo."""
    return WeatherSummary(
        temperature_c=22.5,
        precipitation_mm=0.0,
        rain_mm=0.0,
        visibility_m=10000.0,
        wind_speed_kmh=12.0,
        weather_code=1,
        source="mock",
    )


def _sample_probabilities() -> dict[TrafficState, float]:
    """Construye un diccionario válido de probabilidades que suma 1.0."""
    return {
        TrafficState.FLUIDO: 0.10,
        TrafficState.MODERADO: 0.60,
        TrafficState.DENSO: 0.20,
        TrafficState.RETENCION: 0.10,
    }


def test_traffic_state_codes() -> None:
    """Comprueba los códigos numéricos fijos de TrafficState."""
    assert TrafficState.FLUIDO == 0
    assert TrafficState.MODERADO == 1
    assert TrafficState.DENSO == 2
    assert TrafficState.RETENCION == 3
    assert len(TrafficState) == 4


def test_error_hierarchy() -> None:
    """Todas las excepciones de dominio heredan de PredictionError."""
    for exc_cls in (
        InvalidForecastRequestError,
        UnknownSensorError,
        WeatherUnavailableError,
        ModelUnavailableError,
    ):
        assert issubclass(exc_cls, PredictionError)
        assert issubclass(exc_cls, Exception)


def test_dtos_are_frozen() -> None:
    """Comprueba que todos los DTOs son inmutables (frozen=True)."""
    now_utc = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    weather = _sample_weather()
    request = ForecastRequest(
        sensor_id=1001,
        start_at=now_utc,
        end_at=now_utc + timedelta(hours=1),
    )
    point = ForecastPoint(
        timestamp=now_utc,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=_sample_probabilities(),
        delay_minutes_per_km=1.2,
        weather_summary=weather,
        warnings=(),
    )
    result = ForecastResult(
        sensor_id=1001,
        sensor_name="M-30 PK 12.4",
        points=(point,),
        generated_at=now_utc,
        model_version="mock-v1",
    )

    with pytest.raises(FrozenInstanceError):
        weather.temperature_c = 15.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        request.sensor_id = 2002  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        point.delay_minutes_per_km = 5.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.model_version = "other"  # type: ignore[misc]


def test_forecast_point_probabilities_are_not_shared_by_reference() -> None:
    """Dos puntos no deben compartir el mismo diccionario state_probabilities."""
    shared = _sample_probabilities()
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=1)

    p0 = ForecastPoint(
        timestamp=t0,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=shared,
        delay_minutes_per_km=0.5,
        weather_summary=_sample_weather(),
        warnings=(),
    )
    p1 = ForecastPoint(
        timestamp=t1,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=shared,
        delay_minutes_per_km=0.5,
        weather_summary=_sample_weather(),
        warnings=(),
    )

    assert p0.state_probabilities is not shared
    assert p1.state_probabilities is not shared
    assert p0.state_probabilities is not p1.state_probabilities

    shared[TrafficState.FLUIDO] = 0.99
    assert p0.state_probabilities[TrafficState.FLUIDO] == 0.10


def test_forecast_point_tie_breaker_prefers_lowest_numeric_code() -> None:
    """En empate exacto de probabilidades gana el código numérico menor."""
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    tied = {
        TrafficState.FLUIDO: 0.0,
        TrafficState.MODERADO: 0.5,
        TrafficState.DENSO: 0.5,
        TrafficState.RETENCION: 0.0,
    }

    valid = ForecastPoint(
        timestamp=t0,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=tied,
        delay_minutes_per_km=1.0,
        weather_summary=_sample_weather(),
        warnings=(),
    )
    assert valid.traffic_state == TrafficState.MODERADO

    with pytest.raises(ValueError, match="no coincide"):
        ForecastPoint(
            timestamp=t0,
            traffic_state=TrafficState.DENSO,
            state_probabilities=tied,
            delay_minutes_per_km=1.0,
            weather_summary=_sample_weather(),
            warnings=(),
        )


@pytest.mark.parametrize(
    "bad_probs",
    [
        {TrafficState.FLUIDO: 0.5, TrafficState.MODERADO: 0.5},  # Faltan clases
        {
            TrafficState.FLUIDO: 0.3,
            TrafficState.MODERADO: 0.3,
            TrafficState.DENSO: 0.3,
            TrafficState.RETENCION: 0.3,
        },  # Suma != 1
        {
            TrafficState.FLUIDO: -0.1,
            TrafficState.MODERADO: 0.5,
            TrafficState.DENSO: 0.3,
            TrafficState.RETENCION: 0.3,
        },  # Negativa
        {
            TrafficState.FLUIDO: math.nan,
            TrafficState.MODERADO: 0.5,
            TrafficState.DENSO: 0.25,
            TrafficState.RETENCION: 0.25,
        },  # NaN
        {
            TrafficState.FLUIDO: math.inf,
            TrafficState.MODERADO: 0.0,
            TrafficState.DENSO: 0.0,
            TrafficState.RETENCION: 0.0,
        },  # Inf
    ],
)
def test_forecast_point_rejects_invalid_probabilities(
    bad_probs: dict[TrafficState, float],
) -> None:
    """Rechaza probabilidades incompletas, fuera de rango, no finitas o cuya suma != 1."""
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        ForecastPoint(
            timestamp=t0,
            traffic_state=TrafficState.MODERADO,
            state_probabilities=bad_probs,
            delay_minutes_per_km=0.5,
            weather_summary=_sample_weather(),
            warnings=(),
        )


@pytest.mark.parametrize("bad_delay", [-0.01, -5.0, math.nan, math.inf, -math.inf, True])
def test_forecast_point_rejects_invalid_delay(bad_delay: float) -> None:
    """Rechaza delay_minutes_per_km negativo, no finito o booleano."""
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    with pytest.raises((ValueError, TypeError)):
        ForecastPoint(
            timestamp=t0,
            traffic_state=TrafficState.MODERADO,
            state_probabilities=_sample_probabilities(),
            delay_minutes_per_km=bad_delay,
            weather_summary=_sample_weather(),
            warnings=(),
        )


def test_forecast_point_accepts_zero_delay_and_valid_warnings() -> None:
    """Acepta demora 0.0 y avisos válidos en snake_case sin duplicados."""
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    point = ForecastPoint(
        timestamp=t0,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=_sample_probabilities(),
        delay_minutes_per_km=0.0,
        weather_summary=_sample_weather(),
        warnings=("weather_visibility_missing", "weather_code_missing"),
    )
    assert point.delay_minutes_per_km == 0.0
    assert point.warnings == ("weather_visibility_missing", "weather_code_missing")


@pytest.mark.parametrize(
    "bad_warnings",
    [
        ("weather_visibility_missing", "weather_visibility_missing"),  # Duplicado
        ("WeatherMissing",),  # No snake_case
        ("weather-missing",),  # Guion medio
        ("",),  # Vacío
    ],
)
def test_forecast_point_rejects_invalid_warnings(bad_warnings: tuple[str, ...]) -> None:
    """Rechaza avisos duplicados o fuera de formato snake_case."""
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    with pytest.raises(ValueError):
        ForecastPoint(
            timestamp=t0,
            traffic_state=TrafficState.MODERADO,
            state_probabilities=_sample_probabilities(),
            delay_minutes_per_km=0.5,
            weather_summary=_sample_weather(),
            warnings=bad_warnings,
        )


def test_forecast_result_rejects_gaps_or_unsorted_points() -> None:
    """ForecastResult exige puntos contiguos ordenados de hora en hora en UTC."""
    t0 = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 7, 15, 9, 0, tzinfo=timezone.utc)
    p0 = ForecastPoint(
        timestamp=t0,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=_sample_probabilities(),
        delay_minutes_per_km=0.5,
        weather_summary=_sample_weather(),
        warnings=(),
    )
    p2 = ForecastPoint(
        timestamp=t2,
        traffic_state=TrafficState.MODERADO,
        state_probabilities=_sample_probabilities(),
        delay_minutes_per_km=0.5,
        weather_summary=_sample_weather(),
        warnings=(),
    )

    with pytest.raises(ValueError, match="contiguas"):
        ForecastResult(
            sensor_id=1001,
            sensor_name="M-30 PK 12.4",
            points=(p0, p2),
            generated_at=t0,
            model_version="mock-v1",
        )
