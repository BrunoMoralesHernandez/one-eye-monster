"""Tests de variables cíclicas y calendario local de Madrid con DST (Spec 003 §7.6)."""

from __future__ import annotations

import pandas as pd
import pytest

from one_eye_monster.features.temporal import (
    CalendarOutOfRangeError,
    CyclicalFeatures,
    MadridCalendarFeatures,
)


def test_cyclical_features_cardinal_hours_and_dst_madrid() -> None:
    """Test 6 (parte 1): seno/coseno en horas locales 0, 6, 12, 18 y cambio DST en Madrid."""
    # 2024-01-15 es lunes en invierno (+01:00):
    # 23:00Z (14 ene) -> 00:00+01:00 (lunes, h=0)
    # 05:00Z -> 06:00+01:00 (lunes, h=6)
    # 11:00Z -> 12:00+01:00 (lunes, h=12)
    # 17:00Z -> 18:00+01:00 (lunes, h=18)
    # Cambio de otoño 2024-10-27: 00:00Z = 02:00+02:00 y 01:00Z = 02:00+01:00 (ambas h=2, dom=6).
    df = pd.DataFrame(
        {
            "hour_utc": pd.to_datetime(
                [
                    "2024-01-14 23:00:00Z",
                    "2024-01-15 05:00:00Z",
                    "2024-01-15 11:00:00Z",
                    "2024-01-15 17:00:00Z",
                    "2024-10-27 00:00:00Z",
                    "2024-10-27 01:00:00Z",
                ],
                utc=True,
            )
        }
    )

    cyc = CyclicalFeatures().fit_transform(df)
    assert list(cyc.columns) == ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]

    # h = 0 -> (sin=0, cos=1), lunes (w=0) -> (sin=0, cos=1)
    assert cyc.loc[0, "hour_sin"] == pytest.approx(0.0, abs=1e-6)
    assert cyc.loc[0, "hour_cos"] == pytest.approx(1.0, abs=1e-6)
    assert cyc.loc[0, "weekday_sin"] == pytest.approx(0.0, abs=1e-6)
    assert cyc.loc[0, "weekday_cos"] == pytest.approx(1.0, abs=1e-6)

    # h = 6 -> (sin=1, cos=0)
    assert cyc.loc[1, "hour_sin"] == pytest.approx(1.0, abs=1e-6)
    assert cyc.loc[1, "hour_cos"] == pytest.approx(0.0, abs=1e-6)

    # h = 12 -> (sin=0, cos=-1)
    assert cyc.loc[2, "hour_sin"] == pytest.approx(0.0, abs=1e-6)
    assert cyc.loc[2, "hour_cos"] == pytest.approx(-1.0, abs=1e-6)

    # h = 18 -> (sin=-1, cos=0)
    assert cyc.loc[3, "hour_sin"] == pytest.approx(-1.0, abs=1e-6)
    assert cyc.loc[3, "hour_cos"] == pytest.approx(0.0, abs=1e-6)

    # Ambas ocurrencias de las 02:00 en cambio DST de otoño tienen la misma hora local (2).
    assert cyc.loc[4, "hour_sin"] == pytest.approx(cyc.loc[5, "hour_sin"], abs=1e-6)
    assert cyc.loc[4, "hour_cos"] == pytest.approx(cyc.loc[5, "hour_cos"], abs=1e-6)


def test_madrid_calendar_movable_local_holidays_and_out_of_range_error() -> None:
    """Test 6 (parte 2): festivos móviles/locales de Madrid y fallo explícito fuera de rango."""
    df = pd.DataFrame(
        {
            "hour_utc": pd.to_datetime(
                [
                    "2024-03-28 10:00:00Z",  # Jueves Santo 2024 (móvil, Comunidad de Madrid)
                    "2024-03-29 10:00:00Z",  # Viernes Santo 2024 (móvil, nacional)
                    "2024-05-02 10:00:00Z",  # Fiesta Comunidad de Madrid
                    "2024-05-14 23:00:00Z",  # 2024-05-15 01:00+02:00 -> San Isidro (local Madrid)
                    "2024-11-09 10:00:00Z",  # La Almudena (sábado + local Madrid)
                    "2024-07-17 10:00:00Z",  # Miércoles laborable normal
                    "2026-04-03 10:00:00Z",  # Viernes Santo 2026 (móvil en fecha distinta)
                ],
                utc=True,
            )
        }
    )

    cal = MadridCalendarFeatures(min_year=2019, max_year=2028)
    out = cal.fit_transform(df)

    assert list(out["is_holiday"]) == [1, 1, 1, 1, 1, 0, 1]
    assert list(out["is_weekend"]) == [0, 0, 0, 0, 1, 0, 0]

    # Año fuera del rango configurado -> debe lanzar CalendarOutOfRangeError, nunca asumir False.
    out_of_range_df = pd.DataFrame(
        {"hour_utc": pd.to_datetime(["2035-05-15 10:00:00Z"], utc=True)}
    )
    with pytest.raises(CalendarOutOfRangeError, match="2035"):
        cal.transform(out_of_range_df)
