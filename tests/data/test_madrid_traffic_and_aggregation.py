"""Tests de ingesta de tráfico, catálogo M30, duplicados, chunks, agregación y DST (Spec 002)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from one_eye_monster.data.aggregation import HourlyTrafficAggregator
from one_eye_monster.data.madrid_traffic import (
    MadridSchemaNormalizer,
    MadridTrafficLoader,
    ManifestChecksumError,
    TrafficLoadStats,
    TrafficSchemaError,
    compute_file_sha256,
)
from one_eye_monster.data.sensor_catalog import MadridSensorCatalogLoader


def test_filter_m30_error_and_negatives_preserve_zero(tmp_path: Path) -> None:
    """Test 1 (Spec 002 §7): filtra no-M30 y error != 'N', negativos -> NaN, conserva ceros."""
    csv_file = tmp_path / "trafico_sample.csv"
    lines = [
        "id;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error;periodo_integracion",
        "1001;2024-01-15 08:15:00;M30;0;0;0;0;N;15",
        "1001;2024-01-15 08:30:00;M30;-10;20;-5;-1;N;15",
        "1002;2024-01-15 08:15:00;URB;500;10;20;40;N;15",
        "1001;2024-01-15 08:45:00;M30;700;15;30;45;E;15",
    ]
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    loader = MadridTrafficLoader()
    df = loader.load_file(csv_file)

    assert len(df) == 2
    assert loader.last_stats.rows_filtered_non_m30 == 1
    assert loader.last_stats.rows_filtered_error == 1
    assert loader.last_stats.negative_values_converted == 3

    # Fila 0: conserva ceros exactos.
    assert df.loc[0, "intensity_vph"] == pytest.approx(0.0)
    assert df.loc[0, "occupancy_pct"] == pytest.approx(0.0)
    assert df.loc[0, "road_load"] == pytest.approx(0.0)
    assert df.loc[0, "avg_speed_kmh"] == pytest.approx(0.0)

    # Fila 1: negativos convertidos a NaN; positivo conservado.
    assert np.isnan(df.loc[1, "intensity_vph"])
    assert df.loc[1, "occupancy_pct"] == pytest.approx(20.0)
    assert np.isnan(df.loc[1, "road_load"])
    assert np.isnan(df.loc[1, "avg_speed_kmh"])

    # Dtypes exactos de Spec 002 §3.2.
    assert str(df["sensor_id"].dtype) == "int32"
    assert str(df["observed_at"].dtype) == "datetime64[ns, Europe/Madrid]"
    assert str(df["quality_status"].dtype) == "category"
    assert str(df["integration_samples"].dtype) == "Int16"


def test_schema_error_and_manifest_sha256_verification(tmp_path: Path) -> None:
    """Rechaza esquemas sin tipo_elem o columna obligatoria y verifica SHA-256 del manifiesto."""
    bad_csv = tmp_path / "sin_tipo.csv"
    bad_csv.write_text(
        "id;fecha;intensidad;ocupacion;carga;vmed;error\n"
        "1001;2024-01-15 08:15:00;400;10;20;50;N\n",
        encoding="utf-8",
    )
    with pytest.raises(TrafficSchemaError, match="tipo_elem"):
        MadridTrafficLoader().load_file(bad_csv)

    valid_csv = tmp_path / "enero_2024.csv"
    original_content = (
        "idelem;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error\n"
        "1001;2024-01-15 08:15:00;M30;400;10;20;50;N\n"
    )
    valid_csv.write_text(original_content, encoding="utf-8")
    good_hash = compute_file_sha256(valid_csv)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        f"file,url,downloaded_at,sha256\nenero_2024.csv,https://datos.madrid.es,2026-01-01,{good_hash}\n",
        encoding="utf-8",
    )
    loaded = MadridTrafficLoader().load_file(valid_csv, manifest_path=manifest)
    assert len(loaded) == 1
    assert valid_csv.read_text(encoding="utf-8") == original_content

    manifest.write_text(
        "file,url,downloaded_at,sha256\nenero_2024.csv,https://datos.madrid.es,2026-01-01,"
        + ("0" * 64)
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestChecksumError, match="SHA-256"):
        MadridTrafficLoader().load_file(valid_csv, manifest_path=manifest)


def test_idelem_variant_and_chunked_equals_full_aggregation(tmp_path: Path) -> None:
    """Test 2 (Spec 002 §7): unifica id/idelem y chunks partiendo horas dan el mismo agregado."""
    rows = [
        "idelem;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error;periodo_integracion",
        "1001;2024-01-15 08:00:00;M30;400;10;20;50;N;15",
        "1001;2024-01-15 08:15:00;M30;800;20;40;40;N;15",
        "1001;2024-01-15 08:30:00;M30;1200;30;60;30;N;15",
        "1001;2024-01-15 08:45:00;M30;600;15;30;-1;N;15",
        "1001;2024-01-15 09:00:00;M30;1000;25;50;35;N;15",
        "1002;2024-01-15 08:15:00;M30;500;12;25;70;N;15",
        "1002;2024-01-15 08:30:00;M30;700;18;35;60;N;15",
    ]
    csv_file = tmp_path / "idelem_chunks.csv"
    csv_file.write_text("\n".join(rows), encoding="utf-8")

    loader = MadridTrafficLoader()
    aggregator = HourlyTrafficAggregator(min_valid_15min_observations=1)

    full_hourly = aggregator.aggregate(loader.load_file(csv_file, chunksize=1000))
    chunked_hourly = aggregator.aggregate_chunks(loader.iter_normalized_chunks(csv_file, chunksize=2))

    pd.testing.assert_frame_equal(full_hourly, chunked_hourly)


def test_exact_and_conflicting_duplicates(tmp_path: Path) -> None:
    """Test 3 (Spec 002 §7): colapsa duplicados exactos y pone en cuarentena conflictos."""
    csv_file = tmp_path / "duplicados.csv"
    lines = [
        "id;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error;periodo_integracion",
        # Duplicado exacto en 08:15 -> debe contar como 1 sola observación.
        "1001;2024-01-15 08:15:00;M30;800;20;40;50;N;15",
        "1001;2024-01-15 08:15:00;M30;800;20;40;50;N;15",
        # Observación normal en 08:30.
        "1001;2024-01-15 08:30:00;M30;1000;30;60;40;N;15",
        # Duplicado conflictivo en 08:45 -> ambas filas descartadas a cuarentena.
        "1001;2024-01-15 08:45:00;M30;600;15;30;45;N;15",
        "1001;2024-01-15 08:45:00;M30;999;15;30;45;N;15",
    ]
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    loader = MadridTrafficLoader()
    cleaned_15min = loader.load_file(csv_file, chunksize=2)
    assert len(cleaned_15min) == 2
    assert loader.last_stats.exact_duplicates_removed == 1
    assert loader.last_stats.conflicting_duplicates_quarantined == 2

    hourly = HourlyTrafficAggregator(min_valid_15min_observations=1).aggregate(cleaned_15min)
    assert len(hourly) == 1
    assert int(hourly.loc[0, "valid_15min_observations"]) == 2
    assert hourly.loc[0, "intensity_vph"] == pytest.approx(900.0)


def test_worked_example_end_of_period_and_mean_aggregation() -> None:
    """Test 4 (Spec 002 §6 y §7): ejemplo exacto de 15 min -> 1h con floor(t - 1s)."""
    raw_df = pd.DataFrame(
        {
            "id": [1001, 1001, 1001, 1001],
            "fecha": [
                "2024-01-15 08:00:00",
                "2024-01-15 08:15:00",
                "2024-01-15 08:30:00",
                "2024-01-15 08:45:00",
            ],
            "tipo_elem": ["M30"] * 4,
            "intensidad": [400, 800, 1200, 600],
            "ocupacion": [10, 20, 30, 15],
            "carga": [20, 40, 60, 30],
            "vmed": [50, 40, 30, -1],
            "error": ["N"] * 4,
        }
    )

    normalized = MadridSchemaNormalizer().normalize(raw_df)

    # Con umbral 1: deben salir las dos horas (07:00 local = 06:00Z y 08:00 local = 07:00Z).
    hourly_all = HourlyTrafficAggregator(min_valid_15min_observations=1).aggregate(normalized)
    assert len(hourly_all) == 2

    row_07 = hourly_all.iloc[0]
    assert row_07["hour_utc"] == pd.Timestamp("2024-01-15 06:00:00+00:00")
    assert row_07["local_datetime"] == pd.Timestamp("2024-01-15 07:00:00+01:00")
    assert int(row_07["valid_15min_observations"]) == 1
    assert row_07["intensity_vph"] == pytest.approx(400.0)

    row_08 = hourly_all.iloc[1]
    assert row_08["hour_utc"] == pd.Timestamp("2024-01-15 07:00:00+00:00")
    assert row_08["local_datetime"] == pd.Timestamp("2024-01-15 08:00:00+01:00")
    assert int(row_08["valid_15min_observations"]) == 3
    assert row_08["intensity_vph"] == pytest.approx((800 + 1200 + 600) / 3.0, rel=1e-5)
    assert row_08["occupancy_pct"] == pytest.approx((20 + 30 + 15) / 3.0, rel=1e-5)
    assert row_08["road_load"] == pytest.approx((40 + 60 + 30) / 3.0, rel=1e-5)
    assert row_08["avg_speed_kmh"] == pytest.approx(35.0)

    # Con umbral 2: la hora 07:00 (1 cuarto) se excluye y queda solo la 08:00.
    agg_min2 = HourlyTrafficAggregator(min_valid_15min_observations=2)
    hourly_min2 = agg_min2.aggregate(normalized)
    assert len(hourly_min2) == 1
    assert hourly_min2.iloc[0]["hour_utc"] == pd.Timestamp("2024-01-15 07:00:00+00:00")
    assert agg_min2.last_report.dropped_below_min_observations == 1


def test_autumn_dst_fold_assignment_gaps_and_quarantine(tmp_path: Path) -> None:
    """Test 5 (Spec 002 §7): cambio de otoño fold=0/fold=1, huecos y cuarentena DST."""
    # Sensor 1001: secuencia completa coherente en 2024-10-27 (fin de periodo).
    # Sensor 1002: secuencia coherente CON huecos (faltan cuartos en ambas pasadas).
    # Sensor 1003: secuencia incoherente SIN retroceso -> cuarentena de franja ambigua.
    # Sensor 1004: hora inexistente de primavera (2024-03-31 02:15) -> cuarentena.
    rows = [
        "id;fecha;tipo_elem;intensidad;ocupacion;carga;vmed;error",
        # Sensor 1001 (completo): 00:00Z recibe 02:15,02:30,02:45(f0)+02:00(f1) -> media 200
        # 01:00Z recibe 02:15,02:30,02:45(f1)+03:00 -> media 600
        "1001;2024-10-27 02:00:00;M30;100;10;10;80;N",
        "1001;2024-10-27 02:15:00;M30;200;10;20;70;N",
        "1001;2024-10-27 02:30:00;M30;200;10;20;70;N",
        "1001;2024-10-27 02:45:00;M30;200;10;20;70;N",
        "1001;2024-10-27 02:00:00;M30;200;10;20;70;N",
        "1001;2024-10-27 02:15:00;M30;600;30;60;40;N",
        "1001;2024-10-27 02:30:00;M30;600;30;60;40;N",
        "1001;2024-10-27 02:45:00;M30;600;30;60;40;N",
        "1001;2024-10-27 03:00:00;M30;600;30;60;40;N",
        # Sensor 1002 (con huecos en ambas pasadas, 1 retroceso 02:30 -> 02:15):
        "1002;2024-10-27 02:00:00;M30;110;10;10;80;N",
        "1002;2024-10-27 02:30:00;M30;300;15;25;65;N",
        "1002;2024-10-27 02:15:00;M30;700;35;65;35;N",
        "1002;2024-10-27 02:45:00;M30;700;35;65;35;N",
        # Sensor 1003 (sin retroceso -> franja ambigua a cuarentena, 03:15 sí sobrevive):
        "1003;2024-10-27 02:00:00;M30;500;20;30;60;N",
        "1003;2024-10-27 02:15:00;M30;500;20;30;60;N",
        "1003;2024-10-27 02:30:00;M30;500;20;30;60;N",
        "1003;2024-10-27 03:15:00;M30;450;18;28;62;N",
        # Sensor 1004 (hora inexistente de primavera -> cuarentena):
        "1004;2024-03-31 02:15:00;M30;300;10;15;80;N",
    ]
    csv_file = tmp_path / "dst_october.csv"
    csv_file.write_text("\n".join(rows), encoding="utf-8")

    # Leer con chunks pequeños (chunksize=3) para verificar que no se parte el DST.
    loader = MadridTrafficLoader()
    normalized = loader.load_file(csv_file, chunksize=3)
    stats: TrafficLoadStats = loader.last_stats

    assert stats.ambiguous_quarantined_rows == 3
    assert stats.nonexistent_dst_quarantined_rows == 1

    hourly = HourlyTrafficAggregator(min_valid_15min_observations=1).aggregate(normalized)

    # Sensor 1001: 00:00Z (media 200, 4 obs) y 01:00Z (media 600, 4 obs) separadas.
    s1001 = hourly.loc[hourly["sensor_id"] == 1001].set_index("hour_utc")
    assert pd.Timestamp("2024-10-27 00:00:00+00:00") in s1001.index
    assert pd.Timestamp("2024-10-27 01:00:00+00:00") in s1001.index
    assert s1001.loc[pd.Timestamp("2024-10-27 00:00:00+00:00"), "intensity_vph"] == pytest.approx(
        200.0
    )
    assert int(
        s1001.loc[pd.Timestamp("2024-10-27 00:00:00+00:00"), "valid_15min_observations"]
    ) == 4
    assert s1001.loc[pd.Timestamp("2024-10-27 01:00:00+00:00"), "intensity_vph"] == pytest.approx(
        600.0
    )
    assert int(
        s1001.loc[pd.Timestamp("2024-10-27 01:00:00+00:00"), "valid_15min_observations"]
    ) == 4

    # Sensor 1002 con huecos: 00:00Z tiene 02:30(f0)=300; 01:00Z tiene 02:15(f1),02:45(f1)=700.
    s1002 = hourly.loc[hourly["sensor_id"] == 1002].set_index("hour_utc")
    assert s1002.loc[pd.Timestamp("2024-10-27 00:00:00+00:00"), "intensity_vph"] == pytest.approx(
        300.0
    )
    assert s1002.loc[pd.Timestamp("2024-10-27 01:00:00+00:00"), "intensity_vph"] == pytest.approx(
        700.0
    )

    # Sensor 1003: solo sobrevive 03:15 (+01:00) -> 02:00Z.
    s1003 = hourly.loc[hourly["sensor_id"] == 1003]
    assert list(s1003["hour_utc"]) == [pd.Timestamp("2024-10-27 02:00:00+00:00")]

    # Sensor 1004: cuarentena completa.
    assert hourly.loc[hourly["sensor_id"] == 1004].empty


def test_sensor_catalog_loader_filters_m30_and_parses_spanish_decimals(tmp_path: Path) -> None:
    """MadridSensorCatalogLoader filtra M30, parsea comas decimales y fija dtypes."""
    cat_file = tmp_path / "pmed_ubicacion.csv"
    lines = [
        "tipo_elem;id;cod_cent;nombre;utm_x;utm_y;longitud;latitud",
        'M30;1001;01001;M-30 PK 12.4;"441234,5";"4478123,2";"-3,70379";"40,41678"',
        'URB;2001;02001;Castellana;"441500,0";"4479000,0";"-3,69000";"40,43000"',
        'M30;1001;01001;M-30 PK 12.4;"441234,5";"4478123,2";"-3,70379";"40,41678"',
    ]
    cat_file.write_text("\n".join(lines), encoding="utf-8")

    catalog = MadridSensorCatalogLoader().load_file(cat_file)
    assert len(catalog) == 1
    assert int(catalog.loc[0, "sensor_id"]) == 1001
    assert catalog.loc[0, "central_code"] == "01001"
    assert catalog.loc[0, "latitude"] == pytest.approx(40.41678)
    assert catalog.loc[0, "longitude"] == pytest.approx(-3.70379)
    assert str(catalog["sensor_id"].dtype) == "int32"
    assert str(catalog["latitude"].dtype) == "float64"
