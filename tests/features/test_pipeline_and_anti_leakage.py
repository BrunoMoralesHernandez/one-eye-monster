"""Tests de TrafficFeaturePipeline, bloqueo de prohibidas y antifuga estricta (Spec 003 §7)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from one_eye_monster.features.pipeline import (
    FORBIDDEN_FEATURE_COLUMNS,
    TrafficFeaturePipeline,
)
from one_eye_monster.features.targets import (
    ChronologicalSplitConfig,
    DelayLabeler,
    split_chronologically,
)


def _build_synthetic_integrated_dataset() -> pd.DataFrame:
    """Construye un dataset horario sintético con columnas de tráfico + clima + lags."""
    base_hour = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    for hour_idx in range(18):
        h = base_hour + timedelta(hours=hour_idx)
        for sensor_id in (1001, 1002):
            rows.append(
                {
                    "sensor_id": sensor_id,
                    "hour_utc": h,
                    "intensity_vph": 500.0 + hour_idx * 10.0,
                    "occupancy_pct": 15.0 + hour_idx,
                    "road_load": 30.0 + hour_idx,
                    "avg_speed_kmh": 70.0 - (sensor_id - 1001) * 5.0,
                    "road_load_lag_1h": 28.0,
                    "temperature_c": 20.0 + (hour_idx % 5),
                    "precipitation_mm": 0.0 if hour_idx % 3 != 0 else 0.5,
                    "rain_mm": 0.0 if hour_idx % 3 != 0 else 0.5,
                    "visibility_m": 10000.0 if hour_idx % 4 != 0 else np.nan,
                    "wind_speed_kmh": 10.0 + (hour_idx % 4),
                    "weather_code": 1 if hour_idx % 3 != 0 else 61,
                    "latitude": 40.42,
                    "longitude": -3.70,
                }
            )
    df = pd.DataFrame(rows)
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True)
    return df


def test_anti_leakage_outliers_in_val_and_test_do_not_change_train_fits() -> None:
    """Test 3 (Spec 003 §7): extremos en validation/test no alteran P90, medianas ni escalas."""
    config = ChronologicalSplitConfig(
        t0=datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc),
        t1=datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc),
        t2=datetime(2024, 6, 1, 14, 0, tzinfo=timezone.utc),
        t3=datetime(2024, 6, 1, 18, 0, tzinfo=timezone.utc),
    )

    clean_df = _build_synthetic_integrated_dataset()
    perturbed_df = clean_df.copy()

    # Inyectar valores extremos y un weather_code inédito SOLO en validation y test (>= T1).
    val_test_mask = perturbed_df["hour_utc"] >= pd.Timestamp(config.t1)
    perturbed_df.loc[val_test_mask, "avg_speed_kmh"] = 9999.0
    perturbed_df.loc[val_test_mask, "temperature_c"] = 9999.0
    perturbed_df.loc[val_test_mask, "visibility_m"] = 999999.0
    perturbed_df.loc[val_test_mask, "weather_code"] = 99

    splits_clean = split_chronologically(clean_df, config)
    splits_perturbed = split_chronologically(perturbed_df, config)

    delay_clean = DelayLabeler().fit(splits_clean.train)
    delay_perturbed = DelayLabeler().fit(splits_perturbed.train)
    assert delay_clean.free_flow_speeds == delay_perturbed.free_flow_speeds

    pipe_clean = TrafficFeaturePipeline().fit(splits_clean.train)
    pipe_perturbed = TrafficFeaturePipeline().fit(splits_perturbed.train)

    assert pipe_clean.numeric_medians_ == pipe_perturbed.numeric_medians_
    assert pipe_clean.weather_code_categories_ == pipe_perturbed.weather_code_categories_
    assert pipe_clean.feature_names_ == pipe_perturbed.feature_names_
    assert pipe_clean._numeric_scaler_ is not None and pipe_perturbed._numeric_scaler_ is not None
    np.testing.assert_array_equal(
        pipe_clean._numeric_scaler_.mean_, pipe_perturbed._numeric_scaler_.mean_
    )
    np.testing.assert_array_equal(
        pipe_clean._numeric_scaler_.scale_, pipe_perturbed._numeric_scaler_.scale_
    )

    # Transformar el validation perturbado debe mapear weather_code=99 a la categoría 'unknown'.
    val_transformed = pipe_perturbed.transform(splits_perturbed.validation)
    assert (val_transformed["weather_code_unknown"] == 1.0).all()


def test_forbidden_columns_excluded_and_future_inference_matches_schema() -> None:
    """Test 5 (Spec 003 §7): bloquea columnas prohibidas/lags y funciona en inferencia futura."""
    train_df = _build_synthetic_integrated_dataset()
    pipeline = TrafficFeaturePipeline()

    with pytest.raises(NotFittedError):
        pipeline.transform(train_df)

    x_train = pipeline.fit_transform(train_df)

    # Ninguna columna prohibida ni lag ni coordenada (desactivada por defecto) aparece en salida.
    for feature_name in pipeline.feature_names_:
        assert feature_name not in FORBIDDEN_FEATURE_COLUMNS
        assert "lag" not in feature_name
        assert "intensity_vph" not in feature_name
        assert "occupancy_pct" not in feature_name
        assert "road_load" not in feature_name
        assert "avg_speed_kmh" not in feature_name
        assert feature_name not in ("latitude", "longitude", "utm_x", "utm_y")

    # Inferencia futura SIN columnas contemporáneas de tráfico (ni lags).
    future_df = pd.DataFrame(
        {
            "sensor_id": [1001, 1002],
            "hour_utc": pd.to_datetime(
                ["2026-07-15 07:00:00Z", "2026-07-15 08:00:00Z"], utc=True
            ),
            "temperature_c": [25.0, np.nan],  # Nulo puntual -> imputado con mediana de train
            "precipitation_mm": [0.0, 0.0],
            "rain_mm": [0.0, 0.0],
            "visibility_m": [np.nan, 10000.0],
            "wind_speed_kmh": [12.0, 14.0],
            "weather_code": [np.nan, 95],  # NaN -> missing; 95 (no visto) -> unknown
        }
    )

    x_future = pipeline.transform(future_df)
    assert list(x_future.columns) == list(x_train.columns)
    assert not x_future.isna().any().any()
    assert x_future.loc[0, "weather_code_missing"] == pytest.approx(1.0)
    assert x_future.loc[1, "weather_code_unknown"] == pytest.approx(1.0)

    # Sensor desconocido en inferencia -> error explícito.
    unknown_sensor_df = future_df.copy()
    unknown_sensor_df["sensor_id"] = [9999, 1001]
    with pytest.raises(ValueError, match="sensor_id desconocido"):
        pipeline.transform(unknown_sensor_df)
