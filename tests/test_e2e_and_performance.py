"""Tests E2E offline (24 h desde main.py), auditoría H6 de rendimiento e higiene del repo."""

from __future__ import annotations

import asyncio
import re
import resource
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from textual.widgets import DataTable, Input

from one_eye_monster.data.aggregation import HourlyTrafficAggregator
from one_eye_monster.data.dataset_builder import MadridDatasetBuilder
from one_eye_monster.data.madrid_traffic import MadridTrafficLoader
from one_eye_monster.data.open_meteo import OpenMeteoClient
from one_eye_monster.data.sensor_catalog import MadridSensorCatalogLoader
from one_eye_monster.data.weather_cache import FileWeatherCache, WeatherCacheKey
from one_eye_monster.features.pipeline import TrafficFeaturePipeline
from one_eye_monster.features.targets import (
    ChronologicalSplitConfig,
    DelayLabeler,
    TrafficStateLabeler,
    split_chronologically,
)
from one_eye_monster.main import create_app
from one_eye_monster.models.artifact import EvaluationReport, ModelArtifact, ModelMetadata
from one_eye_monster.models.contracts import ForecastRequest
from one_eye_monster.models.request_validation import MADRID_TZ
from one_eye_monster.models.training import (
    CongestionTrainer,
    DelayTrainer,
    compute_supported_sensor_ids,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _build_offline_e2e_workspace(base_dir: Path) -> tuple[datetime, list[datetime]]:
    """Genera un workspace completo offline (tráfico -> dataset -> modelo -> caché 24 h)."""
    # 1) Catálogo M30 crudo en data/raw/pmed_ubicacion.csv
    raw_dir = base_dir / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    catalog_csv = raw_dir / "pmed_ubicacion.csv"
    catalog_csv.write_text(
        "tipo_elem;id;cod_cent;nombre;utm_x;utm_y;longitud;latitud\n"
        'M30;1001;C1;M-30 PK 12.4 (Norte);"441000,0";"4478000,0";"-3,70000";"40,42000"\n'
        'M30;1002;C2;M-30 PK 18.2 (Sur);"442000,0";"4475000,0";"-3,69000";"40,39000"\n',
        encoding="utf-8",
    )

    # 2) Histórico sintético de tráfico de 15 min (72 horas -> train 48h, val 12h, test 12h)
    traffic_lines = ["id;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error;periodo_integracion"]
    start_local = datetime(2024, 6, 1, 0, 15)
    for hour_idx in range(72):
        load_val = float((hour_idx * 17) % 100)
        speed_val = max(20.0, 90.0 - load_val * 0.65)
        intensity_val = 300.0 + load_val * 12.0
        for sid in (1001, 1002):
            for quarter in range(4):
                ts = start_local + timedelta(hours=hour_idx, minutes=15 * quarter)
                traffic_lines.append(
                    f"{sid};{ts.strftime('%Y-%m-%d %H:%M:%S')};M30;"
                    f"{intensity_val:.1f};{load_val * 0.4:.1f};{load_val:.1f};"
                    f"{speed_val:.1f};N;15"
                )
    traffic_csv = raw_dir / "trafico_2024_06.csv"
    traffic_csv.write_text("\n".join(traffic_lines), encoding="utf-8")

    # 3) Fase 2: ingesta, agregación y dataset horario integrado
    catalog_df = MadridSensorCatalogLoader().load_file(catalog_csv)
    traffic_15m = MadridTrafficLoader().load_file(traffic_csv, chunksize=50)
    hourly_traffic = HourlyTrafficAggregator(min_valid_15min_observations=2).aggregate(traffic_15m)

    om_rows = []
    for row in hourly_traffic.itertuples(index=False):
        h_utc = row.hour_utc.to_pydatetime()
        om_rows.append(
            {
                "sensor_id": int(row.sensor_id),
                "source_location_id": f"sensor:{int(row.sensor_id)}",
                "observed_at_utc": h_utc,
                "temperature_c": 18.0 + (h_utc.hour % 12) * 0.7,
                "precipitation_mm": 0.0,
                "rain_mm": 0.0,
                "visibility_m": 10000.0,
                "wind_speed_kmh": 10.0,
                "weather_code": 1,
            }
        )
    om_df = pd.DataFrame(om_rows)
    om_df["sensor_id"] = om_df["sensor_id"].astype("int32")
    om_df["observed_at_utc"] = pd.to_datetime(om_df["observed_at_utc"], utc=True)

    integrated_df, _ = MadridDatasetBuilder().build(
        hourly_traffic_df=hourly_traffic,
        sensor_catalog_df=catalog_df,
        open_meteo_df=om_df,
    )

    # 4) Fase 3: split cronológico, etiquetas y pipeline sin fuga
    t0 = datetime(2024, 5, 31, 22, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=48)
    t2 = t1 + timedelta(hours=12)
    t3 = t2 + timedelta(hours=12)
    splits = split_chronologically(
        integrated_df,
        ChronologicalSplitConfig(t0=t0, t1=t1, t2=t2, t3=t3),
    )

    state_labeler = TrafficStateLabeler()
    delay_labeler = DelayLabeler().fit(splits.train)

    y_cls_train = state_labeler.transform(splits.train)
    y_cls_val = state_labeler.transform(splits.validation)
    y_cls_test = state_labeler.transform(splits.test)

    y_del_train = delay_labeler.transform(splits.train)
    y_del_val = delay_labeler.transform(splits.validation)
    y_del_test = delay_labeler.transform(splits.test)

    feature_pipeline = TrafficFeaturePipeline().fit(splits.train)
    x_train = feature_pipeline.transform(splits.train)
    x_val = feature_pipeline.transform(splits.validation)
    x_test = feature_pipeline.transform(splits.test)

    # 5) Fase 4: entrenamiento y serialización de ModelArtifact
    cls_trainer = CongestionTrainer(random_state=42)
    cls_name, best_clf = cls_trainer.fit_and_select(x_train, y_cls_train, x_val, y_cls_val)
    cls_test = cls_trainer.evaluate_test(x_test, y_cls_test)

    reg_trainer = DelayTrainer(random_state=42)
    reg_name, best_reg = reg_trainer.fit_and_select(x_train, y_del_train, x_val, y_del_val)
    reg_test = reg_trainer.evaluate_test(x_test, y_del_test)

    supported_sensors = compute_supported_sensor_ids(splits.train, y_cls_train, y_del_train)
    metadata = ModelMetadata(
        model_version="m30-e2e-v1",
        supported_sensor_ids=supported_sensors,
        training_time_range=(t0.isoformat(), t1.isoformat()),
        validation_time_range=(t1.isoformat(), t2.isoformat()),
        test_time_range=(t2.isoformat(), t3.isoformat()),
        feature_names=list(feature_pipeline.feature_names_),
        dataset_fingerprint="e2e-synthetic-fp",
        classification_metrics={"macro_f1": cls_test["macro_f1"]},
        regression_metrics={"mae_min_per_km": reg_test["mae_min_per_km"]},
        free_flow_speeds_kmh=delay_labeler.free_flow_speeds,
    )
    evaluation = EvaluationReport(
        classification_baseline_validation=cls_trainer.baseline_validation_metrics_,
        classification_candidates_validation=cls_trainer.candidates_validation_metrics_,
        selected_classifier_name=cls_name,
        classification_test=cls_test,
        regression_baseline_validation=reg_trainer.baseline_validation_metrics_,
        regression_candidates_validation=reg_trainer.candidates_validation_metrics_,
        selected_regressor_name=reg_name,
        regression_test=reg_test,
    )
    artifact = ModelArtifact(
        metadata=metadata,
        evaluation=evaluation,
        classifier=best_clf,
        regressor=best_reg,
        feature_pipeline=feature_pipeline,
    )
    artifact.save(base_dir / "models")

    # 6) Pre-cargar caché de Open-Meteo Forecast para 24 horas futuras exactas (100 % offline)
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    start_utc = datetime(2026, 7, 15, 7, 0, tzinfo=timezone.utc)  # 09:00+02:00 en Madrid
    forecast_hours = [start_utc + timedelta(hours=i) for i in range(24)]

    cache = FileWeatherCache(base_dir / "data" / "cache" / "open_meteo")
    hours_by_day: dict[Any, dict[datetime, dict[str, float | int | None]]] = {}
    for h in forecast_hours:
        hours_by_day.setdefault(h.date(), {})[h] = {
            "temperature_2m": 22.0 + (h.hour % 8) * 0.5,
            "precipitation": 0.0,
            "rain": 0.0,
            "visibility": 10000.0,
            "wind_speed_10m": 11.0,
            "weather_code": 1,
        }
    for utc_day, day_payload in hours_by_day.items():
        key = WeatherCacheKey(
            request_type="forecast",
            latitude=40.42,
            longitude=-3.70,
            utc_day=utc_day,
        )
        cache.put_hours(key, day_payload, fetched_at_utc=fixed_now)

    return fixed_now, forecast_hours


def test_e2e_offline_24h_from_main_composition(tmp_path: Path) -> None:
    """Test 5 (Spec 005 §8.5): E2E offline 24 h arrancando desde main.create_app sin red."""
    fixed_now, _ = _build_offline_e2e_workspace(tmp_path)

    def _blocked_http(url: str) -> dict[str, Any]:
        raise AssertionError(f"Se intentó acceder a la red en modo offline: {url}")

    app = create_app(
        demo=False,
        base_dir=tmp_path,
        http_get=_blocked_http,
        clock=lambda: fixed_now,
    )

    async def _run_e2e() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            app.query_one("#start-input", Input).value = "2026-07-15 09:00"
            app.query_one("#end-input", Input).value = "2026-07-16 09:00"
            await pilot.click("#predict-button")
            await pilot.pause()

            assert app.last_error is None
            assert app.last_result is not None
            assert app.last_result.model_version == "m30-e2e-v1"
            assert len(app.last_result.points) == 24

            table = app.query_one("#forecast-table", DataTable)
            assert table.row_count == 24

    asyncio.run(_run_e2e())


def test_h6_performance_audit_30_repetitions_24h_cached(tmp_path: Path) -> None:
    """Protocolo de rendimiento Hito H6 (Spec 005 §7): p95 < 1.0 s y pico RSS < 4 GB."""
    fixed_now, _ = _build_offline_e2e_workspace(tmp_path)

    def _blocked_http(url: str) -> dict[str, Any]:
        raise AssertionError(f"Red bloqueada durante auditoría H6: {url}")

    app = create_app(
        demo=False,
        base_dir=tmp_path,
        http_get=_blocked_http,
        clock=lambda: fixed_now,
    )
    service = app._service

    request = ForecastRequest(
        sensor_id=1001,
        start_at=datetime(2026, 7, 15, 9, 0, tzinfo=MADRID_TZ),
        end_at=datetime(2026, 7, 16, 9, 0, tzinfo=MADRID_TZ),
    )

    latencies_s: list[float] = []
    for _ in range(30):
        t_start = time.perf_counter()
        result = service.predict(request)
        elapsed = time.perf_counter() - t_start
        assert len(result.points) == 24
        latencies_s.append(elapsed)

    p95_seconds = float(np.percentile(latencies_s, 95))
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    assert p95_seconds < 1.0, f"Latencia p95 excede 1.0 s: {p95_seconds:.4f} s"
    assert peak_rss_mb < 4000.0, f"Pico RSS excede 4000 MB: {peak_rss_mb:.1f} MB"


def test_repo_hygiene_no_hardcoded_absolute_paths_or_secrets() -> None:
    """Verifica ausencia de rutas absolutas locales o secretos hardcodeados en src/."""
    src_root = PROJECT_ROOT / "src" / "one_eye_monster"
    abs_path_pattern = re.compile(r"""(['"])(/home/|/Users/|[A-Za-z]:\\)""")
    secret_pattern = re.compile(
        r"""(?i)(api_key|secret_key|password|access_token)\s*=\s*['"][^'"]{8,}['"]"""
    )

    py_files = sorted(src_root.rglob("*.py"))
    assert py_files

    for py_file in py_files:
        content = py_file.read_text(encoding="utf-8")
        assert not abs_path_pattern.search(content), (
            f"Ruta absoluta local hardcodeada detectada en {py_file.name}"
        )
        assert not secret_pattern.search(content), (
            f"Posible secreto hardcodeado detectado en {py_file.name}"
        )


def test_open_meteo_client_exported_and_offline_safe(tmp_path: Path) -> None:
    """Confirma que OpenMeteoClient no toca la red cuando las 24 h están cacheadas."""
    fixed_now, forecast_hours = _build_offline_e2e_workspace(tmp_path)

    def _blocked_http(url: str) -> dict[str, Any]:
        raise AssertionError(f"Red bloqueada: {url}")

    client = OpenMeteoClient(
        cache=FileWeatherCache(tmp_path / "data" / "cache" / "open_meteo"),
        http_get=_blocked_http,
        clock=lambda: fixed_now,
    )
    df = client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=forecast_hours)
    assert len(df) == 24
