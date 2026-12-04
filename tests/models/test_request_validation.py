"""Tests unitarios de validación temporal, zonas horarias y DST (Spec 001)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from one_eye_monster.models.contracts import ForecastRequest
from one_eye_monster.models.errors import InvalidForecastRequestError
from one_eye_monster.models.request_validation import (
    MADRID_TZ,
    Clock,
    ForecastRequestValidator,
    validate_forecast_request,
)


def _fixed_clock(instant: datetime) -> Clock:
    """Devuelve un reloj fijo que retorna siempre el instante dado."""
    return lambda: instant


def test_valid_semi_open_interval_in_madrid_summer() -> None:
    """Consulta [09:00, 11:00) en verano de Madrid produce [07:00Z, 08:00Z]."""
    clock = _fixed_clock(datetime(2026, 7, 15, 6, 30, tzinfo=timezone.utc))
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
    )

    validated = validate_forecast_request(request, clock=clock)

    assert validated.sensor_id == 1001
    assert validated.start_utc == datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)
    assert validated.end_utc == datetime(2026, 7, 15, 9, 0, tzinfo=timezone.utc)
    assert validated.hours_utc == (
        datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc),
        datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc),
    )
    assert validated.validated_at_utc == datetime(2026, 7, 15, 6, 30, tzinfo=timezone.utc)


def test_rejects_naive_datetimes() -> None:
    """Rechaza start_at o end_at sin zona horaria (naive)."""
    clock = _fixed_clock(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc))
    aware_end = datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ)
    aware_start = datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ)

    with pytest.raises(InvalidForecastRequestError, match="zona horaria"):
        validate_forecast_request(
            ForecastRequest(1001, datetime(2026, 7, 15, 9, 0), aware_end),
            clock=clock,
        )

    with pytest.raises(InvalidForecastRequestError, match="zona horaria"):
        validate_forecast_request(
            ForecastRequest(1001, aware_start, datetime(2026, 7, 15, 11, 0)),
            clock=clock,
        )


@pytest.mark.parametrize(
    ("start_at", "end_at"),
    [
        (
            datetime(2026, 7, 15, 9, 15, tzinfo=MADRID_TZ),
            datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
        ),
        (
            datetime(2026, 7, 15, 9, 0, 1, tzinfo=MADRID_TZ),
            datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
        ),
        (
            datetime(2026, 7, 15, 9, 0, 0, 500, tzinfo=MADRID_TZ),
            datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
        ),
        (
            datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
            datetime(2026, 7, 15, 11, 30, tzinfo=MADRID_TZ),
        ),
        (
            # Zona con offset de media hora: en UTC acaba en :30.
            datetime(2026, 7, 15, 14, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
            datetime(2026, 7, 15, 16, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        ),
    ],
)
def test_rejects_non_exact_utc_hours(start_at: datetime, end_at: datetime) -> None:
    """Rechaza fechas que en UTC tienen minutos, segundos o microsegundos distintos de cero."""
    clock = _fixed_clock(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc))
    with pytest.raises(InvalidForecastRequestError, match="hora en punto"):
        validate_forecast_request(ForecastRequest(1001, start_at, end_at), clock=clock)


def test_rejects_equal_or_inverted_range() -> None:
    """Rechaza start_at == end_at y start_at > end_at."""
    clock = _fixed_clock(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc))
    t1 = datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ)
    t2 = datetime(2026, 7, 15, 10, 0, tzinfo=MADRID_TZ)

    with pytest.raises(InvalidForecastRequestError, match="estrictamente anterior"):
        validate_forecast_request(ForecastRequest(1001, t1, t1), clock=clock)

    with pytest.raises(InvalidForecastRequestError, match="estrictamente anterior"):
        validate_forecast_request(ForecastRequest(1001, t2, t1), clock=clock)


@pytest.mark.parametrize(
    "now_utc",
    [
        datetime(2026, 7, 15, 7, 0, 0, tzinfo=timezone.utc),  # Exactamente igual a start_at
        datetime(2026, 7, 15, 7, 0, 1, tzinfo=timezone.utc),  # Pasado por 1 segundo
        datetime(2026, 7, 16, 0, 0, 0, tzinfo=timezone.utc),  # Muy en el pasado
    ],
)
def test_rejects_past_or_current_start_at(now_utc: datetime) -> None:
    """Rechaza peticiones donde start_at <= instante actual del reloj inyectado."""
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),  # 07:00Z
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
    )
    with pytest.raises(InvalidForecastRequestError, match="posterior"):
        validate_forecast_request(request, clock=_fixed_clock(now_utc))


@pytest.mark.parametrize("fold", [0, 1])
def test_rejects_nonexistent_spring_dst_hour(fold: int) -> None:
    """Rechaza la hora local inexistente del salto de primavera en Europe/Madrid."""
    clock = _fixed_clock(datetime(2026, 3, 28, 22, 0, tzinfo=timezone.utc))
    nonexistent = datetime(2026, 3, 29, 2, 0, tzinfo=MADRID_TZ, fold=fold)
    valid_after = datetime(2026, 3, 29, 4, 0, tzinfo=MADRID_TZ)
    valid_before = datetime(2026, 3, 29, 1, 0, tzinfo=MADRID_TZ)

    with pytest.raises(InvalidForecastRequestError, match="inexistente"):
        validate_forecast_request(
            ForecastRequest(1001, nonexistent, valid_after),
            clock=clock,
        )

    with pytest.raises(InvalidForecastRequestError, match="inexistente"):
        validate_forecast_request(
            ForecastRequest(1001, valid_before, nonexistent),
            clock=clock,
        )


def test_spring_dst_crossing_produces_exact_utc_hours() -> None:
    """Cruzar el salto de primavera [01:00+01:00, 04:00+02:00) tiene exactamente 2 horas UTC."""
    clock = _fixed_clock(datetime(2026, 3, 28, 23, 0, tzinfo=timezone.utc))
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 3, 29, 1, 0, tzinfo=MADRID_TZ),  # 00:00Z
        end_at=datetime(2026, 3, 29, 4, 0, tzinfo=MADRID_TZ),  # 02:00Z
    )

    validated = validate_forecast_request(request, clock=clock)

    assert validated.hours_utc == (
        datetime(2026, 3, 29, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 3, 29, 1, 0, tzinfo=timezone.utc),
    )


def test_autumn_dst_ambiguous_hour_distinguishes_fold_0_and_fold_1() -> None:
    """La hora ambigua de otoño con fold=0 y fold=1 produce instantes UTC distintos (+1h)."""
    clock = _fixed_clock(datetime(2026, 10, 24, 22, 0, tzinfo=timezone.utc))
    end_at = datetime(2026, 10, 25, 4, 0, tzinfo=MADRID_TZ)  # 03:00Z

    ambiguous_first = datetime(2026, 10, 25, 2, 0, tzinfo=MADRID_TZ, fold=0)  # 00:00Z
    ambiguous_second = datetime(2026, 10, 25, 2, 0, tzinfo=MADRID_TZ, fold=1)  # 01:00Z

    val_fold0 = validate_forecast_request(
        ForecastRequest(1001, ambiguous_first, end_at),
        clock=clock,
    )
    val_fold1 = validate_forecast_request(
        ForecastRequest(1001, ambiguous_second, end_at),
        clock=clock,
    )

    assert val_fold0.start_utc == datetime(2026, 10, 25, 0, 0, tzinfo=timezone.utc)
    assert val_fold1.start_utc == datetime(2026, 10, 25, 1, 0, tzinfo=timezone.utc)
    assert (val_fold1.start_utc - val_fold0.start_utc) == timedelta(hours=1)
    assert len(val_fold0.hours_utc) == 3
    assert len(val_fold1.hours_utc) == 2

    # Intervalo [02:00 fold=0, 02:00 fold=1) dura exactamente 1 hora UTC.
    val_between_folds = validate_forecast_request(
        ForecastRequest(1001, ambiguous_first, ambiguous_second),
        clock=clock,
    )
    assert val_between_folds.hours_utc == (datetime(2026, 10, 25, 0, 0, tzinfo=timezone.utc),)


def test_autumn_dst_crossing_produces_three_utc_hours() -> None:
    """Cruzar el cambio de otoño [01:00+02:00, 03:00+01:00) tiene exactamente 3 horas UTC."""
    clock = _fixed_clock(datetime(2026, 10, 24, 22, 0, tzinfo=timezone.utc))
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 10, 25, 1, 0, tzinfo=MADRID_TZ),  # 23:00Z (24 oct)
        end_at=datetime(2026, 10, 25, 3, 0, tzinfo=MADRID_TZ),  # 02:00Z (25 oct)
    )

    validated = validate_forecast_request(request, clock=clock)

    assert validated.hours_utc == (
        datetime(2026, 10, 24, 23, 0, tzinfo=timezone.utc),
        datetime(2026, 10, 25, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 10, 25, 1, 0, tzinfo=timezone.utc),
    )


def test_validator_class_and_invalid_inputs() -> None:
    """Comprueba ForecastRequestValidator, sensor_id booleano y reloj naive."""
    clock = _fixed_clock(datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc))
    validator = ForecastRequestValidator(clock=clock)
    req = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc),
        end_at=datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc),
    )

    assert validator.validate(req).hours_utc == (datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc),)

    with pytest.raises(InvalidForecastRequestError, match="entero"):
        validator.validate(
            ForecastRequest(
                sensor_id=True,  # type: ignore[arg-type]
                start_at=req.start_at,
                end_at=req.end_at,
            )
        )

    naive_clock_validator = ForecastRequestValidator(clock=lambda: datetime(2026, 7, 15, 6, 0))
    with pytest.raises(ValueError, match="reloj"):
        naive_clock_validator.validate(req)
