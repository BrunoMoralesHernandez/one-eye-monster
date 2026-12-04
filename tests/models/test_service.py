"""Tests de orquestación, errores y paridad real vs mock de TrafficPredictionService (Spec 005)."""

from __future__ import annotations

from collections.abc import Collection
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from one_eye_monster.data.open_meteo import OpenMeteoClient
from one_eye_monster.data.weather_cache import FileWeatherCache
from one_eye_monster.features.pipeline import TrafficFeaturePipeline
from one_eye_monster.models.artifact import EvaluationReport, ModelArtifact, ModelMetadata
from one_eye_monster.models.contracts import ForecastRequest, PredictionService, TrafficState
from one_eye_monster.models.errors import (
    InvalidForecastRequestError,
    UnknownSensorError,
    WeatherUnavailableError,
)
from one_eye_monster.models.request_validation import MADRID_TZ
from one_eye_monster.models.service import TrafficPredictionService
from one_eye_monster.tui.mocks import MockPredictionService


def _build_test_artifact_and_catalog() -> tuple[ModelArtifact, pd.DataFrame]:
    """Construye un artefacto real ligero y catálogo M30 en memoria para tests."""
    base_hour = datetime(2024, 6, 1, 0, 0, tzinfo=timezone.utc)
    train_rows = []
    for i in range(8):
        for sid in (1001, 1002):
            train_rows.append(
                {
                    "sensor_id": sid,
                    "hour_utc": base_hour + timedelta(hours=i),
                    "temperature_c": 20.0 + i,
                    "precipitation_mm": 0.0,
                    "rain_mm": 0.0,
                    "visibility_m": 10000.0,
                    "wind_speed_kmh": 10.0,
                    "weather_code": 1 if i % 2 == 0 else 61,
                }
            )
    train_df = pd.DataFrame(train_rows)
    train_df["hour_utc"] = pd.to_datetime(train_df["hour_utc"], utc=True)

    pipeline = TrafficFeaturePipeline().fit(train_df)
    x_train = pipeline.transform(train_df)
    y_cls = np.array([i % 4 for i in range(len(train_df))], dtype=np.int64)
    y_reg = np.array([0.5 * (i % 4) for i in range(len(train_df))], dtype=np.float32)

    clf = DummyClassifier(strategy="prior").fit(x_train, y_cls)
    reg = DummyRegressor(strategy="median").fit(x_train, y_reg)

    metadata = ModelMetadata(
        model_version="m30-test-v1",
        supported_sensor_ids=[1001, 1002],
        training_time_range=("2024-06-01T00:00:00+00:00", "2024-06-02T00:00:00+00:00"),
        validation_time_range=("2024-06-02T00:00:00+00:00", "2024-06-03T00:00:00+00:00"),
        test_time_range=("2024-06-03T00:00:00+00:00", "2024-06-04T00:00:00+00:00"),
        feature_names=list(pipeline.feature_names_),
        dataset_fingerprint="test-fp-005",
        classification_metrics={"macro_f1": 0.8},
        regression_metrics={"mae_min_per_km": 1.0},
        free_flow_speeds_kmh={1001: 80.0, 1002: 75.0},
    )
    evaluation = EvaluationReport(
        classification_baseline_validation={"macro_f1": 0.25},
        classification_candidates_validation={"dummy": {"macro_f1": 0.8}},
        selected_classifier_name="dummy",
        classification_test={"macro_f1": 0.8, "target_status": "cumple"},
        regression_baseline_validation={"mae_min_per_km": 2.0},
        regression_candidates_validation={"dummy": {"mae_min_per_km": 1.0}},
        selected_regressor_name="dummy",
        regression_test={"mae_min_per_km": 1.0, "target_status": "cumple"},
    )
    artifact = ModelArtifact(
        metadata=metadata,
        evaluation=evaluation,
        classifier=clf,
        regressor=reg,
        feature_pipeline=pipeline,
    )
    catalog = pd.DataFrame(
        {
            "sensor_id": pd.Series([1001, 1002], dtype="int32"),
            "central_code": pd.Series(["C1", "C2"], dtype="string"),
            "sensor_name": pd.Series(["M-30 PK 12.4 (Norte)", "M-30 PK 18.2 (Sur)"], dtype="string"),
            "utm_x": pd.Series([441000.0, 442000.0], dtype="float64"),
            "utm_y": pd.Series([4478000.0, 4475000.0], dtype="float64"),
            "latitude": pd.Series([40.42, 40.39], dtype="float64"),
            "longitude": pd.Series([-3.70, -3.69], dtype="float64"),
        }
    )
    return artifact, catalog


class _StubWeatherClient:
    """Stub offline de ForecastWeatherClient con contadores de llamadas y huecos configurables."""

    def __init__(
        self,
        *,
        drop_hours: Collection[datetime] = (),
        null_fields_by_hour: dict[datetime, set[str]] | None = None,
        all_null_hours: Collection[datetime] = (),
    ) -> None:
        self.calls: int = 0
        self._drop_hours = {h.astimezone(timezone.utc) for h in drop_hours}
        self._null_fields = {
            h.astimezone(timezone.utc): set(fields)
            for h, fields in (null_fields_by_hour or {}).items()
        }
        self._all_null_hours = {h.astimezone(timezone.utc) for h in all_null_hours}

    def fetch_forecast(
        self,
        *,
        latitude: float,
        longitude: float,
        hours_utc: Collection[datetime],
        source_location_id: str | None = None,
    ) -> pd.DataFrame:
        del latitude, longitude
        self.calls += 1
        rows = []
        for h in sorted(hours_utc):
            h_utc = h.astimezone(timezone.utc)
            if h_utc in self._drop_hours:
                continue
            if h_utc in self._all_null_hours:
                rows.append(
                    {
                        "source_location_id": source_location_id or "stub",
                        "observed_at_utc": h_utc,
                        "temperature_c": np.nan,
                        "precipitation_mm": np.nan,
                        "rain_mm": np.nan,
                        "visibility_m": np.nan,
                        "wind_speed_kmh": np.nan,
                        "weather_code": pd.NA,
                    }
                )
                continue
            nulls = self._null_fields.get(h_utc, set())
            rows.append(
                {
                    "source_location_id": source_location_id or "stub",
                    "observed_at_utc": h_utc,
                    "temperature_c": np.nan if "temperature_c" in nulls else 18.5,
                    "precipitation_mm": np.nan if "precipitation_mm" in nulls else 0.0,
                    "rain_mm": np.nan if "rain_mm" in nulls else 0.0,
                    "visibility_m": np.nan if "visibility_m" in nulls else 10000.0,
                    "wind_speed_kmh": np.nan if "wind_speed_kmh" in nulls else 11.0,
                    "weather_code": pd.NA if "weather_code" in nulls else 1,
                }
            )
        return pd.DataFrame(rows)


def test_real_service_orchestration_warnings_and_zero_side_effects_on_invalid() -> None:
    """Test 1 (Spec 005 §8): flujo completo con avisos por nulos y 0 llamadas ante error previo."""
    artifact, catalog = _build_test_artifact_and_catalog()
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    h08_utc = datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)

    weather_stub = _StubWeatherClient(
        null_fields_by_hour={h08_utc: {"visibility_m", "weather_code"}}
    )
    service = TrafficPredictionService(
        artifact=artifact,
        sensor_catalog_df=catalog,
        weather_client=weather_stub,
        clock=lambda: fixed_now,
    )

    # 1) Petición inválida -> 0 llamadas al cliente meteorológico.
    with pytest.raises(InvalidForecastRequestError):
        service.predict(
            ForecastRequest(
                sensor_id=1001,
                start_at=datetime(2026, 7, 15, 9, 0),  # Naive
                end_at=datetime(2026, 7, 15, 11, 0),
            )
        )
    assert weather_stub.calls == 0

    # 2) Sensor desconocido -> 0 llamadas al cliente meteorológico.
    with pytest.raises(UnknownSensorError):
        service.predict(
            ForecastRequest(
                sensor_id=9999,
                start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
                end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
            )
        )
    assert weather_stub.calls == 0

    # 3) Petición válida de 2 horas: 2ª hora sin visibilidad ni código -> None + warnings estables.
    result = service.predict(
        ForecastRequest(
            sensor_id=1001,
            start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
            end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
        )
    )
    assert weather_stub.calls == 1
    assert len(result.points) == 2
    assert result.model_version == "m30-test-v1"
    assert result.generated_at == fixed_now

    assert result.points[0].warnings == ()
    assert result.points[0].weather_summary.visibility_m == pytest.approx(10000.0)

    assert result.points[1].weather_summary.visibility_m is None
    assert result.points[1].weather_summary.weather_code is None
    assert result.points[1].warnings == ("weather_visibility_missing", "weather_code_missing")


def test_real_service_rejects_missing_hour_all_null_and_stale_cache_without_network(
    tmp_path: Path,
) -> None:
    """Test 2 (Spec 005 §8): falta una hora, clima totalmente nulo o caché stale sin red."""
    artifact, catalog = _build_test_artifact_and_catalog()
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),  # 07:00Z
        end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),  # 09:00Z (puntos 07:00Z, 08:00Z)
    )

    # 1) Falta la hora 08:00Z -> WeatherUnavailableError (nunca devuelve puntos parciales).
    missing_hour_service = TrafficPredictionService(
        artifact=artifact,
        sensor_catalog_df=catalog,
        weather_client=_StubWeatherClient(
            drop_hours=[datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)]
        ),
        clock=lambda: fixed_now,
    )
    with pytest.raises(WeatherUnavailableError):
        missing_hour_service.predict(request)

    # 2) Ausencia total de clima en una hora -> WeatherUnavailableError.
    all_null_service = TrafficPredictionService(
        artifact=artifact,
        sensor_catalog_df=catalog,
        weather_client=_StubWeatherClient(
            all_null_hours=[datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)]
        ),
        clock=lambda: fixed_now,
    )
    with pytest.raises(WeatherUnavailableError):
        all_null_service.predict(request)

    # 3) Caché caducada (TTL > 15 min) con red caída -> WeatherUnavailableError, nunca stale.
    current_time = [fixed_now]
    network_down = [False]

    def _http_stub(url: str) -> dict[str, Any]:
        del url
        if network_down[0]:
            raise ConnectionError("Red desconectada")
        return {
            "hourly": {
                "time": ["2026-07-15T07:00", "2026-07-15T08:00"],
                "temperature_2m": [20.0, 21.0],
                "precipitation": [0.0, 0.0],
                "rain": [0.0, 0.0],
                "visibility": [10000.0, 10000.0],
                "wind_speed_10m": [10.0, 10.0],
                "weather_code": [1, 1],
            }
        }

    om_client = OpenMeteoClient(
        cache=FileWeatherCache(tmp_path / "cache"),
        http_get=_http_stub,
        clock=lambda: current_time[0],
        forecast_ttl_minutes=15,
    )
    cached_service = TrafficPredictionService(
        artifact=artifact,
        sensor_catalog_df=catalog,
        weather_client=om_client,
        clock=lambda: current_time[0],
    )

    # Primera llamada llena caché correctamente.
    assert len(cached_service.predict(request).points) == 2

    # Tras 20 minutos (stale) y con red caída -> debe fallar con WeatherUnavailableError.
    current_time[0] = fixed_now + timedelta(minutes=20)
    network_down[0] = True
    with pytest.raises(WeatherUnavailableError):
        cached_service.predict(request)


@pytest.mark.parametrize("service_kind", ["mock", "real"])
def test_contract_parity_between_real_and_mock_services(service_kind: str) -> None:
    """Test 3 (Spec 005 §8 y Spec 001 §8.4): misma batería de contrato pasa en real y mock."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    service: PredictionService
    if service_kind == "mock":
        service = MockPredictionService(clock=lambda: fixed_now)
    else:
        artifact, catalog = _build_test_artifact_and_catalog()
        service = TrafficPredictionService(
            artifact=artifact,
            sensor_catalog_df=catalog,
            weather_client=_StubWeatherClient(),
            clock=lambda: fixed_now,
        )

    valid_req = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 15, 12, 0, tzinfo=MADRID_TZ),
    )
    res_a = service.predict(valid_req)
    res_b = service.predict(valid_req)

    assert res_a == res_b
    assert res_a.sensor_id == 1001
    assert len(res_a.points) == 3
    for idx, pt in enumerate(res_a.points):
        assert pt.timestamp == datetime(2026, 7, 15, 7 + idx, 0, tzinfo=timezone.utc)
        assert set(pt.state_probabilities.keys()) == set(TrafficState)
        assert sum(pt.state_probabilities.values()) == pytest.approx(1.0)
        assert pt.delay_minutes_per_km >= 0.0

    # Errores idénticos en ambos servicios sin adaptadores intermedios.
    with pytest.raises(InvalidForecastRequestError):
        service.predict(
            ForecastRequest(
                sensor_id=1001,
                start_at=datetime(2026, 7, 15, 9, 15, tzinfo=MADRID_TZ),
                end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
            )
        )

    with pytest.raises(UnknownSensorError):
        service.predict(
            ForecastRequest(
                sensor_id=9999,
                start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
                end_at=datetime(2026, 7, 15, 11, 0, tzinfo=MADRID_TZ),
            )
        )
