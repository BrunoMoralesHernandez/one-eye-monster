"""Tests de integración CLI para la ingesta reproducible del dataset (H2)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from one_eye_monster.data.build_dataset import build_integrated_dataset, main
from one_eye_monster.data.dataset_builder import load_partitioned_parquet
from one_eye_monster.data.madrid_traffic import ManifestChecksumError, compute_file_sha256


def _write_synthetic_raw_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Crea un directorio crudo completo con 2 sensores M30, cruce inter-mensual y manifiesto."""
    raw_dir = tmp_path / "raw"
    weather_dir = raw_dir / "weather"
    traffic_dir = raw_dir / "traffic"
    weather_dir.mkdir(parents=True)
    traffic_dir.mkdir(parents=True)

    pmed_path = raw_dir / "pmed_ubicacion.csv"
    pmed_path.write_text(
        "tipo_elem;id;cod_cent;nombre;utm_x;utm_y;longitud;latitud\n"
        "M30;1001;C1;M30 Sur;-3,685;-4,000;-3,685;40,415\n"
        "M30;1002;C2;M30 Norte;-3,682;-4,000;-3,682;40,418\n"
        "URB;9999;U1;Urbano;-3,700;-4,000;-3,700;40,420\n",
        encoding="utf-8",
    )

    stations_path = raw_dir / "estaciones_meteo.csv"
    stations_path.write_text(
        "CÓDIGO_CORTO;ESTACION;LATITUD;LONGITUD\n"
        "102;Retiro;40,4150;-3,6830\n",
        encoding="utf-8",
    )

    # Horas locales CET (UTC+1):
    # - 2024-01-31: H22 (21:00 local = 20:00Z), H23 (22:00 local = 21:00Z), H24 (23:00 local = 22:00Z)
    # - 2024-02-01: H01 (00:00 local = 23:00Z), H02 (01:00 local = 00:00Z)
    weather_path = weather_dir / "meteo_2024_01.csv"
    weather_path.write_text(
        "ESTACION;MAGNITUD;ANO;MES;DIA;H01;V01;H02;V02;H22;V22;H23;V23;H24;V24\n"
        "102;83;2024;01;31;5,0;N;5,0;N;9,0;V;8,5;V;8,0;V\n"
        "102;89;2024;01;31;0,0;N;0,0;N;0,0;V;0,2;V;0,0;V\n"
        "102;81;2024;01;31;1,0;N;1,0;N;2,0;V;2,5;V;3,0;V\n"
        "102;83;2024;02;01;7,5;V;7,0;V;0,0;N;0,0;N;0,0;N\n"
        "102;89;2024;02;01;0,4;V;0,0;V;0,0;N;0,0;N;0,0;N\n"
        "102;81;2024;02;01;2,0;V;1,5;V;0,0;N;0,0;N;0,0;N\n",
        encoding="utf-8",
    )

    # Enero 2024:
    # - 2024-01-31 21:15 (20:00Z): solo 1 obs por sensor -> registrada en dist["1"] y filtrada por min_obs=2
    # - 2024-01-31 22:15..23:00 (21:00Z): hora interior con 4 obs (sensor 1001) y 2 obs (sensor 1002)
    # - 2024-01-31 23:15..23:45 (22:00Z): 3 obs en enero que se completan con 2024-02-01 00:00:00 en febrero
    traffic_jan = traffic_dir / "trafico_2024_01.csv"
    traffic_jan.write_text(
        "id;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error;periodo_integracion\n"
        "1001;2024-01-31 21:15:00;M30;500;10;20;60;N;15\n"
        "1001;2024-01-31 22:15:00;M30;600;12;24;62;N;15\n"
        "1001;2024-01-31 22:30:00;M30;700;14;28;64;N;15\n"
        "1001;2024-01-31 22:45:00;M30;800;16;32;66;N;15\n"
        "1001;2024-01-31 23:00:00;M30;900;18;36;68;N;15\n"
        "1001;2024-01-31 23:15:00;M30;100;10;20;70;N;15\n"
        "1001;2024-01-31 23:30:00;M30;200;10;20;70;N;15\n"
        "1001;2024-01-31 23:45:00;M30;300;10;20;70;N;15\n"
        "1002;2024-01-31 22:15:00;M30;400;10;20;55;N;15\n"
        "1002;2024-01-31 22:30:00;M30;600;14;26;57;N;15\n"
        "1002;2024-01-31 23:15:00;M30;500;15;30;60;N;15\n"
        "1002;2024-01-31 23:30:00;M30;700;15;30;60;N;15\n"
        "9999;2024-01-31 22:15:00;URB;999;99;99;30;N;15\n"
        "1001;2024-01-31 22:15:00;M30;600;12;24;62;E;15\n",
        encoding="utf-8",
    )

    # Febrero 2024:
    # - 2024-02-01 00:00:00 (22:00Z del 31/01 por floor(t-1s)): cierra la hora de borde de enero!
    #   Para 1001: (100 + 200 + 300 + 400) / 4 = 250.0 con 4 obs
    #   Para 1002: (500 + 700 + 900) / 3 = 700.0 con 3 obs
    # - 2024-02-01 00:15..00:30 (23:00Z del 31/01)
    # - 2024-02-01 01:15..01:30 (00:00Z del 01/02 -> partición year=2024/month=02)
    traffic_feb = traffic_dir / "trafico_2024_02.csv"
    traffic_feb.write_text(
        "id;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error;periodo_integracion\n"
        "1001;2024-02-01 00:00:00;M30;400;10;20;70;N;15\n"
        "1002;2024-02-01 00:00:00;M30;900;15;30;60;N;15\n"
        "1001;2024-02-01 00:15:00;M30;320;8;18;72;N;15\n"
        "1001;2024-02-01 00:30:00;M30;340;9;19;74;N;15\n"
        "1002;2024-02-01 00:15:00;M30;410;11;21;58;N;15\n"
        "1002;2024-02-01 00:30:00;M30;430;13;23;60;N;15\n"
        "1001;2024-02-01 01:15:00;M30;210;6;14;75;N;15\n"
        "1001;2024-02-01 01:30:00;M30;230;7;16;77;N;15\n"
        "1002;2024-02-01 01:15:00;M30;310;9;19;61;N;15\n"
        "1002;2024-02-01 01:30:00;M30;330;10;20;63;N;15\n",
        encoding="utf-8",
    )

    om_path = raw_dir / "open_meteo_2024_m30_centroid.json"
    om_payload = {
        "latitude": 40.4167,
        "longitude": -3.6850,
        "hourly": {
            "time": [
                "2024-01-31T20:00",
                "2024-01-31T21:00",
                "2024-01-31T22:00",
                "2024-01-31T23:00",
                "2024-02-01T00:00",
            ],
            "temperature_2m": [8.8, 8.4, 7.9, 7.4, 6.9],
            "precipitation": [0.0, 0.2, 0.0, 0.4, 0.0],
            "rain": [0.0, 0.2, 0.0, 0.4, 0.0],
            "visibility": [10000.0, 9500.0, 10000.0, 8000.0, 10000.0],
            "wind_speed_10m": [7.0, 8.5, 10.0, 7.5, 5.5],
            "weather_code": [1, 51, 2, 61, 0],
        },
    }
    om_path.write_text(json.dumps(om_payload), encoding="utf-8")

    manifest_path = tmp_path / "manifest.csv"
    manifest_rows = ["file,url,downloaded_at,sha256"]
    for file_path in (
        pmed_path,
        stations_path,
        weather_path,
        traffic_jan,
        traffic_feb,
        om_path,
    ):
        rel = file_path.relative_to(tmp_path).as_posix()
        digest = compute_file_sha256(file_path)
        manifest_rows.append(f"{rel},https://datos.madrid.es,2026-01-01,{digest}")
    manifest_path.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    return raw_dir, manifest_path


def test_build_dataset_cli_cross_month_boundary_and_parquet(tmp_path: Path) -> None:
    """Ejecuta main([...]) con cruce de mes y verifica Parquet, JSON y sin duplicados."""
    raw_dir, manifest_path = _write_synthetic_raw_fixture(tmp_path)
    output_dir = tmp_path / "processed" / "integrated_hourly"
    report_path = tmp_path / "processed" / "h2_quality_report.json"

    exit_code = main(
        [
            "--raw-dir",
            str(raw_dir),
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--report-path",
            str(report_path),
            "--min-obs",
            "2",
            "--chunksize",
            "3",
            "--min-coverage-ratio",
            "0.95",
        ]
    )
    assert exit_code == 0

    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["dataset_quality_report"]["meets_coverage_threshold"] is True
    assert report["dataset_quality_report"]["eligible_traffic_hours"] == 8
    assert report["dataset_quality_report"]["complete_weather_hours"] == 8
    assert report["total_integrated_rows"] == 8
    assert report["unique_sensors"] == 2
    assert report["parquet_files_count"] == 2
    assert report["min_valid_15min_observations"] == 2

    # Distribución antes de filtrar min_obs=2:
    # 1 obs: (1001 @ 20:00Z) = 1
    # 2 obs: (1002 @ 21:00Z), (1001 @ 23:00Z), (1002 @ 23:00Z), (1001 @ 00:00Z), (1002 @ 00:00Z) = 5
    # 3 obs: (1002 @ 22:00Z) = 1
    # 4 obs: (1001 @ 21:00Z), (1001 @ 22:00Z) = 2
    assert report["valid_15min_observations_distribution"] == {
        "1": 1,
        "2": 5,
        "3": 1,
        "4": 2,
    }
    assert report["traffic_load_stats"]["rows_filtered_non_m30"] == 1
    assert report["traffic_load_stats"]["rows_filtered_error"] == 1

    assert (output_dir / "year=2024" / "month=01" / "part-00000.parquet").is_file()
    assert (output_dir / "year=2024" / "month=02" / "part-00000.parquet").is_file()

    loaded = load_partitioned_parquet(output_dir)
    assert len(loaded) == 8
    assert not loaded.duplicated(subset=["sensor_id", "hour_utc"]).any()

    # Verificar fusión exacta de frontera 2024-01-31 22:00Z (3 obs enero + 2024-02-01 00:00 febrero).
    boundary_ts = pd.Timestamp("2024-01-31 22:00:00+00:00")
    s1001_boundary = loaded.loc[
        (loaded["sensor_id"] == 1001) & (loaded["hour_utc"] == boundary_ts)
    ].iloc[0]
    assert int(s1001_boundary["valid_15min_observations"]) == 4
    assert s1001_boundary["intensity_vph"] == pytest.approx(250.0)

    s1002_boundary = loaded.loc[
        (loaded["sensor_id"] == 1002) & (loaded["hour_utc"] == boundary_ts)
    ].iloc[0]
    assert int(s1002_boundary["valid_15min_observations"]) == 3
    assert s1002_boundary["intensity_vph"] == pytest.approx(700.0)


def test_build_dataset_raises_on_missing_manifest_or_checksum_mismatch(tmp_path: Path) -> None:
    """Falla explícitamente si falta el manifiesto, falta un fichero o cambia un SHA-256."""
    raw_dir, manifest_path = _write_synthetic_raw_fixture(tmp_path)
    output_dir = tmp_path / "out"
    report_path = tmp_path / "report.json"

    with pytest.raises(FileNotFoundError):
        build_integrated_dataset(
            raw_dir=raw_dir,
            manifest_path=tmp_path / "missing_manifest.csv",
            output_dir=output_dir,
            report_path=report_path,
        )

    # Alterar el JSON de Open-Meteo sin actualizar manifest.csv debe abortar por SHA-256.
    om_path = raw_dir / "open_meteo_2024_m30_centroid.json"
    om_path.write_text(om_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ManifestChecksumError):
        build_integrated_dataset(
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            output_dir=output_dir,
            report_path=report_path,
        )

    # Eliminar un fichero obligatorio debe lanzar FileNotFoundError.
    om_path.unlink()
    with pytest.raises(FileNotFoundError):
        build_integrated_dataset(
            raw_dir=raw_dir,
            manifest_path=manifest_path,
            output_dir=output_dir,
            report_path=report_path,
        )
