"""Tests de contrato y comportamiento determinista para MockPredictionService."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from one_eye_monster.models.contracts import (
    ForecastRequest,
    ForecastResult,
    PredictionService,
    TrafficState,
)
from one_eye_monster.models.errors import (
    InvalidForecastRequestError,
    ModelUnavailableError,
    UnknownSensorError,
    WeatherUnavailableError,
)
from one_eye_monster.models.request_validation import MADRID_TZ, Clock
from one_eye_monster.tui.mocks import MOCK_MODEL_VERSION, MockPredictionService


def _fixed_clock(instant: datetime) -> Clock:
    """Crea un reloj fijo determinista."""
    return lambda: instant


def _assert_contract_invariants(
    result: ForecastResult,
    request: ForecastRequest,
) -> None:
    """Verifica los invariantes del contrato PredictionService sobre cualquier resultado."""
    start_utc = request.start_at.astimezone(timezone.utc)
    end_utc = request.end_at.astimezone(timezone.utc)
    expected_hours = int((end_utc - start_utc) // timedelta(hours=1))

    assert result.sensor_id == request.sensor_id
    assert len(result.points) == expected_hours
    assert result.generated_at.tzinfo is not None

    seen_prob_dict_ids: set[int] = set()
    for idx, point in enumerate(result.points):
        expected_ts = start_utc + timedelta(hours=idx)
        assert point.timestamp.astimezone(timezone.utc) == expected_ts
        assert set(point.state_probabilities.keys()) == set(TrafficState)
        assert abs(sum(point.state_probabilities.values()) - 1.0) <= 1e-6
        assert all(
            math.isfinite(p) and 0.0 <= p <= 1.0 for p in point.state_probabilities.values()
        )
        dict_id = id(point.state_probabilities)
        assert dict_id not in seen_prob_dict_ids
        seen_prob_dict_ids.add(dict_id)

        max_prob = max(point.state_probabilities.values())
        expected_state = min(
            state for state, prob in point.state_probabilities.items() if prob == max_prob
        )
        assert point.traffic_state == expected_state
        assert math.isfinite(point.delay_minutes_per_km)
        assert point.delay_minutes_per_km >= 0.0
        assert len(set(point.warnings)) == len(point.warnings)


def test_mock_satisfies_prediction_service_contract_and_is_deterministic() -> None:
    """MockPredictionService cumple el protocolo y produce salidas idénticas ante igual entrada."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    service: PredictionService = MockPredictionService(clock=_fixed_clock(fixed_now))
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 15, 13, 0, tzinfo=MADRID_TZ),
    )

    first = service.predict(request)
    second = service.predict(request)

    _assert_contract_invariants(first, request)
    assert first == second
    assert first.model_version == MOCK_MODEL_VERSION == "mock-v1"
    assert first.generated_at == fixed_now


def test_mock_supported_sensors_returns_sorted_tuple() -> None:
    """supported_sensors expone pares (sensor_id, sensor_name) ordenados por ID."""
    service = MockPredictionService(
        sensors={2002: "M-30 Sur", 1001: "M-30 Norte"},
        clock=_fixed_clock(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)),
    )
    assert service.supported_sensors == ((1001, "M-30 Norte"), (2002, "M-30 Sur"))


def test_mock_validates_request_before_sensor_and_other_errors() -> None:
    """Un ForecastRequest inválido siempre falla con InvalidForecastRequestError primero."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    service = MockPredictionService(
        sensors={1001: "M-30 Norte"},
        clock=_fixed_clock(fixed_now),
        simulate_model_unavailable=True,
        simulate_weather_unavailable=True,
    )

    invalid_request = ForecastRequest(
        sensor_id=9999,  # También desconocido
        start_at=datetime(2026, 7, 15, 9, 0),  # Naive -> inválido
        end_at=datetime(2026, 7, 15, 11, 0),
    )

    with pytest.raises(InvalidForecastRequestError):
        service.predict(invalid_request)


def test_mock_raises_unknown_sensor_error() -> None:
    """Lanza UnknownSensorError si el sensor_id no está en el catálogo del mock."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    service = MockPredictionService(clock=_fixed_clock(fixed_now))
    request = ForecastRequest(
        sensor_id=9999,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
    )

    with pytest.raises(UnknownSensorError):
        service.predict(request)


def test_mock_simulates_model_unavailable_error() -> None:
    """Permite simular ModelUnavailableError bajo demanda."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    service = MockPredictionService(
        clock=_fixed_clock(fixed_now),
        simulate_model_unavailable=True,
    )
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
    )

    with pytest.raises(ModelUnavailableError):
        service.predict(request)


def test_mock_simulates_weather_unavailable_globally_and_per_hour() -> None:
    """Lanza WeatherUnavailableError globalmente o si falta una hora concreta del rango."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),  # 07:00Z
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),  # 09:00Z (puntos 07:00Z y 08:00Z)
    )

    global_fail = MockPredictionService(
        clock=_fixed_clock(fixed_now),
        simulate_weather_unavailable=True,
    )
    with pytest.raises(WeatherUnavailableError):
        global_fail.predict(request)

    missing_second_hour = MockPredictionService(
        clock=_fixed_clock(fixed_now),
        unavailable_weather_hours=[datetime(2026, 7, 15, 10, 0, tzinfo=MADRID_TZ)],  # 08:00Z
    )
    with pytest.raises(WeatherUnavailableError):
        missing_second_hour.predict(request)

    # Si la hora ausente coincide con end_at (excluido), la petición sigue siendo válida.
    excluded_end_missing = MockPredictionService(
        clock=_fixed_clock(fixed_now),
        unavailable_weather_hours=[datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ)],  # 09:00Z
    )
    result = excluded_end_missing.predict(request)
    assert len(result.points) == 2


def test_mock_simulates_missing_weather_field_with_warning() -> None:
    """Un campo meteorológico puntual ausente se devuelve como None con su aviso estable."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    target_hour = datetime(2026, 7, 15, 10, 0, tzinfo=MADRID_TZ)  # 08:00Z
    service = MockPredictionService(
        clock=_fixed_clock(fixed_now),
        missing_weather_fields={target_hour: ("visibility_m", "weather_code")},
    )
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
    )

    result = service.predict(request)
    _assert_contract_invariants(result, request)

    assert result.points[0].warnings == ()
    assert result.points[0].weather_summary.visibility_m is not None

    assert result.points[1].weather_summary.visibility_m is None
    assert result.points[1].weather_summary.weather_code is None
    assert result.points[1].warnings == ("weather_visibility_missing", "weather_code_missing")


def test_mock_handles_dst_spring_rejection_and_autumn_folds() -> None:
    """MockPredictionService delega DST en el validador común."""
    spring_service = MockPredictionService(
        clock=_fixed_clock(datetime(2026, 3, 28, 22, 0, tzinfo=timezone.utc))
    )
    with pytest.raises(InvalidForecastRequestError):
        spring_service.predict(
            ForecastRequest(
                sensor_id=1001,
                start_at=datetime(2026, 3, 29, 2, 0, tzinfo=MADRID_TZ),
                end_at=datetime(2026, 3, 29, 4, 0, tzinfo=MADRID_TZ),
            )
        )

    autumn_service = MockPredictionService(
        clock=_fixed_clock(datetime(2026, 10, 24, 22, 0, tzinfo=timezone.utc))
    )
    req_fold0 = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 10, 25, 2, 0, tzinfo=MADRID_TZ, fold=0),
        end_at=datetime(2026, 10, 25, 3, 0, tzinfo=MADRID_TZ),
    )
    req_fold1 = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 10, 25, 2, 0, tzinfo=MADRID_TZ, fold=1),
        end_at=datetime(2026, 10, 25, 3, 0, tzinfo=MADRID_TZ),
    )

    res0 = autumn_service.predict(req_fold0)
    res1 = autumn_service.predict(req_fold1)

    _assert_contract_invariants(res0, req_fold0)
    _assert_contract_invariants(res1, req_fold1)
    assert len(res0.points) == 2
    assert len(res1.points) == 1
    assert res0.points[0].timestamp == datetime(2026, 10, 25, 0, 0, tzinfo=timezone.utc)
    assert res1.points[0].timestamp == datetime(2026, 10, 25, 1, 0, tzinfo=timezone.utc)
