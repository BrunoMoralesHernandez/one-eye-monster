"""Tests de meteorología municipal, cruce híbrido, cobertura >= 95 % y Parquet (Spec 002)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from one_eye_monster.data.dataset_builder import (
    CoverageThresholdError,
    MadridDatasetBuilder,
    export_partitioned_parquet,
    load_partitioned_parquet,
)
from one_eye_monster.data.madrid_weather import (
    MadridWeatherLoader,
    MadridWeatherStationCatalog,
    NearestWeatherStationResolver,
)
from one_eye_monster.data.open_meteo import OpenMeteoClient
from one_eye_monster.data.weather_cache import FileWeatherCache


def _make_hourly_traffic(
    sensor_ids: list[int],
    hours_utc: list[datetime],
) -> pd.DataFrame:
    """Construye un DataFrame de tráfico horario elegible de prueba."""
    rows = []
    for sid in sensor_ids:
        for h in hours_utc:
            rows.append(
                {
                    "sensor_id": sid,
                    "hour_utc": h,
                    "local_datetime": h,
                    "intensity_vph": 850.0,
                    "occupancy_pct": 22.0,
                    "road_load": 45.0,
                    "avg_speed_kmh": 65.0,
                    "valid_15min_observations": 4,
                }
            )
    df = pd.DataFrame(rows)
    df["sensor_id"] = df["sensor_id"].astype("int32")
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True).astype("datetime64[ns, UTC]")
    df["local_datetime"] = df["hour_utc"].dt.tz_convert("Europe/Madrid").astype(
        "datetime64[ns, Europe/Madrid]"
    )
    for col in ("intensity_vph", "occupancy_pct", "road_load", "avg_speed_kmh"):
        df[col] = df[col].astype("float32")
    df["valid_15min_observations"] = df["valid_15min_observations"].astype("Int8")
    return df


def test_madrid_weather_wide_official_loader_and_unit_conversion(tmp_path: Path) -> None:
    """MadridWeatherLoader lee formato ancho oficial H01..H24/V01..V24 y convierte m/s -> km/h."""
    weather_csv = tmp_path / "meteo_2024.csv"
    lines = [
        "ESTACION;MAGNITUD;ANO;MES;DIA;H01;V01;H02;V02",
        "102;83;2024;01;15;10,5;V;11,0;N",
        "102;89;2024;01;15;1,2;V;0,0;V",
        "102;81;2024;01;15;5,0;V;2,0;V",
        # Año anterior a 2019 debe filtrarse según Spec 002 §2.
        "102;83;2018;12;31;4,0;V;4,5;V",
    ]
    weather_csv.write_text("\n".join(lines), encoding="utf-8")

    df = MadridWeatherLoader().load_file(weather_csv)
    assert len(df) == 2
    assert set(df.columns) == {
        "source_location_id",
        "observed_at_utc",
        "temperature_c",
        "precipitation_mm",
        "wind_speed_kmh",
    }

    # H01 del 2024-01-15 (00:00+01:00 = 2024-01-14 23:00Z): temp=10.5, precip=1.2, wind=5*3.6=18.0
    h01 = df.iloc[0]
    assert h01["observed_at_utc"] == pd.Timestamp("2024-01-14 23:00:00+00:00")
    assert h01["temperature_c"] == pytest.approx(10.5)
    assert h01["precipitation_mm"] == pytest.approx(1.2)
    assert h01["wind_speed_kmh"] == pytest.approx(18.0)

    # H02: temperatura tenía flag 'N' (no válida) -> NaN.
    h02 = df.iloc[1]
    assert np.isnan(h02["temperature_c"])
    assert h02["wind_speed_kmh"] == pytest.approx(7.2)


def test_hybrid_weather_merge_distance_limit_tolerance_and_variable_separation() -> None:
    """Test 6 (Spec 002 §7): estación cercana, límite 15 km, <= 30 min, separación de variables."""
    # Sensor 1001 cerca de estación ST1 (~0.5 km).
    # Sensor 1002 lejos (> 20 km de todas las estaciones) -> solo Open-Meteo.
    sensors_df = pd.DataFrame(
        {
            "sensor_id": pd.Series([1001, 1002], dtype="int32"),
            "central_code": pd.Series(["C1", "C2"], dtype="string"),
            "sensor_name": pd.Series(["M30 Norte", "M30 Lejos"], dtype="string"),
            "utm_x": pd.Series([np.nan, np.nan], dtype="float64"),
            "utm_y": pd.Series([np.nan, np.nan], dtype="float64"),
            "latitude": pd.Series([40.4200, 40.6500], dtype="float64"),
            "longitude": pd.Series([-3.7000, -3.7000], dtype="float64"),
        }
    )
    stations_df = MadridWeatherStationCatalog().normalize(
        pd.DataFrame(
            {
                "CODIGO_CORTO": ["ST1", "ST2"],
                "ESTACION": ["Retiro", "Barajas"],
                "LATITUD": [40.4240, 40.4700],
                "LONGITUD": [-3.7000, -3.5800],
            }
        )
    )

    resolved = NearestWeatherStationResolver(max_station_distance_km=15.0).resolve(
        sensors_df, stations_df
    )
    assert resolved.loc[resolved["sensor_id"] == 1001, "station_id"].iloc[0] == "ST1"
    assert bool(resolved.loc[resolved["sensor_id"] == 1001, "within_distance_limit"].iloc[0])
    assert pd.isna(resolved.loc[resolved["sensor_id"] == 1002, "station_id"].iloc[0])
    assert not bool(resolved.loc[resolved["sensor_id"] == 1002, "within_distance_limit"].iloc[0])

    # Tres horas objetivo:
    # - 07:00Z: empate municipal -20 min (06:40Z, temp=11.0) vs +20 min (07:20Z, temp=99.0)
    #           -> debe ganar el instante anterior (06:40Z, temp=11.0).
    # - 08:00Z: municipal a +31 min (08:31Z) -> fuera de tolerancia (> 30 min), cae a Open-Meteo.
    # - 09:00Z: municipal exacto sin viento (2 de 3 campos municipales); Open-Meteo sin visibility/code.
    t7 = datetime(2024, 1, 15, 7, 0, tzinfo=timezone.utc)
    t8 = datetime(2024, 1, 15, 8, 0, tzinfo=timezone.utc)
    t9 = datetime(2024, 1, 15, 9, 0, tzinfo=timezone.utc)

    traffic_df = _make_hourly_traffic([1001, 1002], [t7, t8, t9])

    municipal_df = pd.DataFrame(
        {
            "source_location_id": pd.Series(["ST1", "ST1", "ST1", "ST1"], dtype="string"),
            "observed_at_utc": pd.to_datetime(
                [
                    "2024-01-15 06:40:00Z",
                    "2024-01-15 07:20:00Z",
                    "2024-01-15 08:31:00Z",
                    "2024-01-15 09:00:00Z",
                ],
                utc=True,
            ),
            "temperature_c": pd.Series([11.0, 99.0, 12.0, 13.0], dtype="float32"),
            "precipitation_mm": pd.Series([2.5, 0.0, 0.0, 3.0], dtype="float32"),
            "wind_speed_kmh": pd.Series([14.0, 14.0, 10.0, np.nan], dtype="float32"),
        }
    )

    # Open-Meteo: aporta datos para 1001 (sin rain/visibility/code en t9) y completos para 1002.
    open_meteo_df = pd.DataFrame(
        {
            "sensor_id": pd.Series([1001, 1001, 1001, 1002, 1002, 1002], dtype="int32"),
            "source_location_id": pd.Series(
                ["sensor:1001"] * 3 + ["sensor:1002"] * 3, dtype="string"
            ),
            "observed_at_utc": pd.to_datetime([t7, t8, t9, t7, t8, t9], utc=True),
            "temperature_c": pd.Series([10.0, 12.5, 13.5, 9.0, 9.5, 10.0], dtype="float32"),
            "precipitation_mm": pd.Series([0.0, 0.2, 0.0, 0.0, 0.0, 0.0], dtype="float32"),
            "rain_mm": pd.Series([0.5, 0.2, np.nan, 0.0, 0.0, 0.0], dtype="float32"),
            "visibility_m": pd.Series([9000.0, 8500.0, np.nan, 10000.0, 10000.0, 10000.0], dtype="float32"),
            "wind_speed_kmh": pd.Series([15.0, 16.0, 17.0, 8.0, 8.5, 9.0], dtype="float32"),
            "weather_code": pd.Series([61, 61, pd.NA, 1, 1, 1], dtype="Int16"),
        }
    )

    builder = MadridDatasetBuilder(
        max_station_distance_km=15.0,
        max_weather_match_distance_minutes=30,
        enforce_coverage_threshold=False,
    )
    integrated, report = builder.build(
        hourly_traffic_df=traffic_df,
        sensor_catalog_df=sensors_df,
        municipal_weather_df=municipal_df,
        weather_stations_df=stations_df,
        open_meteo_df=open_meteo_df,
    )

    assert 1002 in report.sensors_without_nearby_station
    assert 1001 not in report.sensors_without_nearby_station

    s1 = integrated.loc[integrated["sensor_id"] == 1001].set_index("hour_utc")

    # 07:00Z: empate -20 min vs +20 min -> gana 06:40Z (temp=11.0, precip=2.5, rain_mm=0.5 de OM).
    assert s1.loc[t7, "temperature_c"] == pytest.approx(11.0)
    assert s1.loc[t7, "precipitation_mm"] == pytest.approx(2.5)
    assert s1.loc[t7, "rain_mm"] == pytest.approx(0.5)
    assert int(s1.loc[t7, "weather_match_distance_minutes"]) == 20
    assert int(s1.loc[t7, "municipal_fields_count"]) == 3
    assert s1.loc[t7, "weather_source"] == "madrid_municipal"

    # 08:00Z: municipal a +31 min rechazado -> cae a Open-Meteo (municipal_fields_count=0).
    assert s1.loc[t8, "temperature_c"] == pytest.approx(12.5)
    assert int(s1.loc[t8, "municipal_fields_count"]) == 0
    assert s1.loc[t8, "weather_source"] == "open_meteo"

    # 09:00Z: municipal aporta temp y precip (2 campos), viento cae a Open-Meteo (17.0),
    # precipitación municipal (3.0) NUNCA se copia en rain_mm, y visibility_m/weather_code son NaN/NA.
    assert s1.loc[t9, "temperature_c"] == pytest.approx(13.0)
    assert s1.loc[t9, "precipitation_mm"] == pytest.approx(3.0)
    assert s1.loc[t9, "wind_speed_kmh"] == pytest.approx(17.0)
    assert int(s1.loc[t9, "municipal_fields_count"]) == 2
    assert np.isnan(s1.loc[t9, "rain_mm"])
    assert np.isnan(s1.loc[t9, "visibility_m"])
    assert pd.isna(s1.loc[t9, "weather_code"])

    # Sensor 1002 (> 15 km): todas sus horas usan solo Open-Meteo con municipal_fields_count == 0.
    s2 = integrated.loc[integrated["sensor_id"] == 1002]
    assert (s2["municipal_fields_count"] == 0).all()
    assert (s2["weather_source"] == "open_meteo").all()
    assert s2["station_distance_km"].isna().all()


def test_coverage_threshold_95_percent_denominator_never_drops_failed_hours() -> None:
    """Test 7 (Spec 002 §7): cobertura >= 95 % sobre TODAS las horas elegibles."""
    start = datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc)
    hours_100 = [start + timedelta(hours=i) for i in range(100)]

    traffic_df = _make_hourly_traffic([1001], hours_100)
    sensors_df = pd.DataFrame(
        {
            "sensor_id": pd.Series([1001], dtype="int32"),
            "central_code": pd.Series(["C1"], dtype="string"),
            "sensor_name": pd.Series(["M30 Norte"], dtype="string"),
            "utm_x": pd.Series([np.nan], dtype="float64"),
            "utm_y": pd.Series([np.nan], dtype="float64"),
            "latitude": pd.Series([40.42], dtype="float64"),
            "longitude": pd.Series([-3.70], dtype="float64"),
        }
    )

    def _om_for_n_hours(n: int) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "sensor_id": pd.Series([1001] * n, dtype="int32"),
                "source_location_id": pd.Series(["sensor:1001"] * n, dtype="string"),
                "observed_at_utc": pd.to_datetime(hours_100[:n], utc=True),
                "temperature_c": pd.Series([15.0] * n, dtype="float32"),
                "precipitation_mm": pd.Series([0.0] * n, dtype="float32"),
                "rain_mm": pd.Series([0.0] * n, dtype="float32"),
                "visibility_m": pd.Series([10000.0] * n, dtype="float32"),
                "wind_speed_kmh": pd.Series([10.0] * n, dtype="float32"),
                "weather_code": pd.Series([1] * n, dtype="Int16"),
            }
        )

    builder = MadridDatasetBuilder(min_weather_coverage_ratio=0.95, enforce_coverage_threshold=True)

    # 95 de 100 horas cubiertas -> exactamente 95 % -> supera H2 y conserva las 100 filas.
    df_95, report_95 = builder.build(
        hourly_traffic_df=traffic_df,
        sensor_catalog_df=sensors_df,
        open_meteo_df=_om_for_n_hours(95),
    )
    assert len(df_95) == 100
    assert report_95.eligible_traffic_hours == 100
    assert report_95.complete_weather_hours == 95
    assert report_95.weather_coverage_ratio == pytest.approx(0.95)
    assert report_95.meets_coverage_threshold is True

    # 94 de 100 horas cubiertas -> 94 % < 95 % -> bloquea H2 con CoverageThresholdError.
    with pytest.raises(CoverageThresholdError) as exc_info:
        builder.build(
            hourly_traffic_df=traffic_df,
            sensor_catalog_df=sensors_df,
            open_meteo_df=_om_for_n_hours(94),
        )
    assert exc_info.value.report.eligible_traffic_hours == 100
    assert exc_info.value.report.complete_weather_hours == 94
    assert exc_info.value.report.weather_coverage_ratio == pytest.approx(0.94)


def test_partitioned_parquet_export_and_offline_open_meteo_client_integration(
    tmp_path: Path,
) -> None:
    """Exporta Parquet particionado por año/mes y valida lectura con dtypes exactos."""
    hours = [
        datetime(2024, 1, 31, 23, 0, tzinfo=timezone.utc),
        datetime(2024, 2, 1, 0, 0, tzinfo=timezone.utc),
    ]
    traffic_df = _make_hourly_traffic([1001], hours)
    sensors_df = pd.DataFrame(
        {
            "sensor_id": pd.Series([1001], dtype="int32"),
            "central_code": pd.Series(["C1"], dtype="string"),
            "sensor_name": pd.Series(["M30 Norte"], dtype="string"),
            "utm_x": pd.Series([np.nan], dtype="float64"),
            "utm_y": pd.Series([np.nan], dtype="float64"),
            "latitude": pd.Series([40.42], dtype="float64"),
            "longitude": pd.Series([-3.70], dtype="float64"),
        }
    )

    def _stub_http(url: str) -> dict[str, object]:
        return {
            "hourly": {
                "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
                "temperature_2m": [8.5, 8.0],
                "precipitation": [0.0, 0.2],
                "rain": [0.0, 0.2],
                "visibility": [10000.0, 9500.0],
                "wind_speed_10m": [11.0, 12.0],
                "weather_code": [1, 61],
            }
        }

    cache = FileWeatherCache(tmp_path / "cache")
    client = OpenMeteoClient(
        cache=cache,
        http_get=_stub_http,
        clock=lambda: datetime(2024, 2, 2, 0, 0, tzinfo=timezone.utc),
    )

    integrated, report = MadridDatasetBuilder().build(
        hourly_traffic_df=traffic_df,
        sensor_catalog_df=sensors_df,
        open_meteo_client=client,
    )
    assert report.weather_coverage_ratio == pytest.approx(1.0)

    out_dir = tmp_path / "processed"
    written = export_partitioned_parquet(integrated, out_dir)
    assert len(written) == 2
    assert (out_dir / "year=2024" / "month=01" / "part-00000.parquet").exists()
    assert (out_dir / "year=2024" / "month=02" / "part-00000.parquet").exists()

    reloaded = load_partitioned_parquet(out_dir)
    pd.testing.assert_frame_equal(integrated, reloaded)


def test_weather_station_catalog_handles_accented_codigo_corto(tmp_path: Path) -> None:
    """MadridWeatherStationCatalog normaliza 'CÓDIGO_CORTO' con tilde sin confundirlo con 'ESTACION'."""
    stations_csv = tmp_path / "estaciones.csv"
    stations_csv.write_text(
        "CÓDIGO;CÓDIGO_CORTO;ESTACION;LATITUD;LONGITUD\n"
        "28079004;4;Plaza España;40.4238823;-3.7122567\n"
        "28079102;102;J.M.D. Moratalaz;40.4079517;-3.6453104\n",
        encoding="utf-8",
    )
    df = MadridWeatherStationCatalog().load_file(stations_csv)
    assert df["station_id"].tolist() == ["102", "4"]
    assert df["station_name"].tolist() == ["J.M.D. Moratalaz", "Plaza España"]
