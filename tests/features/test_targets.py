"""Tests de división cronológica, TrafficStateLabeler y DelayLabeler (Spec 003 §7)."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from one_eye_monster.features.targets import (
    ChronologicalSplitConfig,
    DelayLabeler,
    TrafficStateLabeler,
    split_chronologically,
)


def test_traffic_state_labeler_exact_boundaries_and_out_of_domain() -> None:
    """Test 1 (Spec 003 §7): fronteras exactas de road_load y exclusión de fuera de rango/NaN."""
    df = pd.DataFrame(
        {
            "road_load": [
                0.0,
                24.999,
                25.0,
                49.999,
                50.0,
                74.999,
                75.0,
                100.0,
                -0.001,
                -5.0,
                100.001,
                102.0,
                np.nan,
                math.inf,
            ]
        }
    )

    labels = TrafficStateLabeler().transform(df)
    assert str(labels.dtype) == "Int8"
    assert labels.name == "traffic_state"

    expected_valid = [0, 0, 1, 1, 2, 2, 3, 3]
    assert list(labels.iloc[:8]) == expected_valid
    assert labels.iloc[8:].isna().all()


def test_delay_labeler_worked_example_and_per_sensor_isolation() -> None:
    """Test 2 (Spec 003 §7): reproduce ejemplo §6, vmed <= 0 -> NaN y P90 independiente por sensor."""
    # Sensor 1001 tiene P90 exacto = 60.0 km/h (todas sus muestras válidas en train = 60.0).
    # Sensor 1002 tiene P90 exacto = 90.0 km/h (no se mezcla con 1001).
    # Sensor 1003 solo tiene 1 muestra válida (< min_train_speed_samples=2) -> excluido sin fallback.
    train_df = pd.DataFrame(
        {
            "sensor_id": [1001, 1001, 1001, 1002, 1002, 1003],
            "avg_speed_kmh": [60.0, 60.0, 60.0, 90.0, 90.0, 75.0],
        }
    )

    labeler = DelayLabeler(min_train_speed_samples=2, reference_length_km=1.0)
    with pytest.raises(NotFittedError):
        labeler.transform(train_df)

    labeler.fit(train_df)
    assert labeler.free_flow_speeds[1001] == pytest.approx(60.0)
    assert labeler.free_flow_speeds[1002] == pytest.approx(90.0)
    assert 1003 not in labeler.free_flow_speeds
    assert labeler.excluded_sensor_ids == (1003,)

    eval_df = pd.DataFrame(
        {
            "sensor_id": [1001, 1001, 1001, 1001, 1001, 1001, 1002, 1003],
            "avg_speed_kmh": [30.0, 60.0, 80.0, 0.0, -10.0, np.nan, 45.0, 30.0],
        }
    )
    delays = labeler.transform(eval_df)
    assert delays.name == "delay_minutes_per_km"
    assert str(delays.dtype) == "float32"

    # Sensor 1001 (v_ff=60 -> T_ff=1.0 min/km):
    # 30 km/h -> 2.0 - 1.0 = 1.0; 60 km/h -> 0.0; 80 km/h -> max(0, 0.75-1.0) = 0.0
    assert delays.iloc[0] == pytest.approx(1.0)
    assert delays.iloc[1] == pytest.approx(0.0)
    assert delays.iloc[2] == pytest.approx(0.0)
    assert np.isnan(delays.iloc[3])  # vmed == 0 -> NA (sin división por cero)
    assert np.isnan(delays.iloc[4])  # vmed < 0 -> NA
    assert np.isnan(delays.iloc[5])  # vmed NaN -> NA

    # Sensor 1002 (v_ff=90 -> T_ff=60/90=0.6667): 45 km/h -> 60/45 - 60/90 = 0.6667 min/km
    assert delays.iloc[6] == pytest.approx((60.0 / 45.0) - (60.0 / 90.0), rel=1e-5)

    # Sensor 1003 sin P90 en train -> NA (sin fallback global).
    assert np.isnan(delays.iloc[7])


def test_global_chronological_split_and_validation_errors() -> None:
    """Test 4 (Spec 003 §7): corte cronológico global sin barajar; rechaza naive y duplicados."""
    config = ChronologicalSplitConfig(
        t0=datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc),
        t1=datetime(2024, 1, 1, 2, 0, tzinfo=timezone.utc),
        t2=datetime(2024, 1, 1, 4, 0, tzinfo=timezone.utc),
        t3=datetime(2024, 1, 1, 6, 0, tzinfo=timezone.utc),
    )

    # Filas desordenadas intencionadamente con dos sensores compartiendo cada hour_utc.
    df = pd.DataFrame(
        {
            "sensor_id": [1002, 1001, 1002, 1001, 1001, 1002, 1001],
            "hour_utc": pd.to_datetime(
                [
                    "2024-01-01 04:00:00Z",  # test
                    "2024-01-01 00:00:00Z",  # train
                    "2024-01-01 00:00:00Z",  # train
                    "2024-01-01 02:00:00Z",  # validation
                    "2024-01-01 04:00:00Z",  # test
                    "2024-01-01 02:00:00Z",  # validation
                    "2024-01-01 06:00:00Z",  # fuera (>= T3)
                ],
                utc=True,
            ),
        }
    )

    splits = split_chronologically(df, config)
    assert len(splits.train) == 2
    assert len(splits.validation) == 2
    assert len(splits.test) == 2
    assert splits.excluded_out_of_range_rows == 1

    # Orden estricto por (hour_utc, sensor_id) y cero solapamiento temporal entre splits.
    assert list(splits.train["sensor_id"]) == [1001, 1002]
    assert splits.train["hour_utc"].max() < splits.validation["hour_utc"].min()
    assert splits.validation["hour_utc"].max() < splits.test["hour_utc"].min()

    # Todas las filas de una misma hour_utc caen en el mismo split.
    train_hours = set(splits.train["hour_utc"])
    val_hours = set(splits.validation["hour_utc"])
    test_hours = set(splits.test["hour_utc"])
    assert train_hours.isdisjoint(val_hours)
    assert val_hours.isdisjoint(test_hours)
    assert train_hours.isdisjoint(test_hours)

    # Rechaza hour_utc naive.
    naive_df = df.copy()
    naive_df["hour_utc"] = naive_df["hour_utc"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="naive"):
        split_chronologically(naive_df, config)

    # Rechaza duplicados (sensor_id, hour_utc).
    dup_df = pd.concat([df.iloc[[0]], df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicadas"):
        split_chronologically(dup_df, config)
