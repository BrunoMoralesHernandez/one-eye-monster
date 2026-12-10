"""CLI reproducible de ingesta, agregación horaria e integración del dataset M30."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from one_eye_monster.data.aggregation import HourlyTrafficAggregator, _empty_hourly_traffic_df
from one_eye_monster.data.dataset_builder import MadridDatasetBuilder, export_partitioned_parquet
from one_eye_monster.data.madrid_traffic import (
    MadridTrafficLoader,
    TrafficLoadStats,
    verify_manifest_checksum,
)
from one_eye_monster.data.madrid_weather import (
    MadridWeatherLoader,
    MadridWeatherStationCatalog,
    _empty_municipal_weather_df,
)
from one_eye_monster.data.open_meteo import (
    OPEN_METEO_OUTPUT_COLUMNS,
    _empty_open_meteo_df,
    _parse_open_meteo_hourly_payload,
)
from one_eye_monster.data.sensor_catalog import MadridSensorCatalogLoader
from one_eye_monster.data.weather_cache import DEFAULT_OPEN_METEO_VARIABLES

DEFAULT_RAW_DIR: Path = Path("data/raw")
DEFAULT_MANIFEST_PATH: Path = Path("data/manifest.csv")
DEFAULT_OUTPUT_DIR: Path = Path("data/processed/integrated_hourly")
DEFAULT_REPORT_PATH: Path = Path("data/processed/h2_quality_report.json")
DEFAULT_OPEN_METEO_SOURCE_ID: str = "madrid_m30_centroid"


def _collect_and_verify_inputs(
    raw_dir: Path,
    manifest_path: Path | None,
) -> tuple[Path, Path, list[Path], list[Path], Path]:
    """Valida la existencia de todos los ficheros de entrada y verifica sus SHA-256."""
    if manifest_path is not None and not manifest_path.is_file():
        raise FileNotFoundError(f"No se encontró el manifiesto SHA-256: {manifest_path}")

    pmed_path = raw_dir / "pmed_ubicacion.csv"
    if not pmed_path.is_file():
        raise FileNotFoundError(f"Falta el catálogo de sensores: {pmed_path}")

    stations_path = raw_dir / "estaciones_meteo.csv"
    if not stations_path.is_file():
        raise FileNotFoundError(f"Falta el catálogo de estaciones: {stations_path}")

    weather_dir = raw_dir / "weather"
    weather_csvs = sorted(weather_dir.glob("*.csv")) if weather_dir.is_dir() else []
    if not weather_csvs:
        raise FileNotFoundError(f"No se encontraron CSVs meteorológicos en: {weather_dir}")

    traffic_dir = raw_dir / "traffic"
    traffic_csvs = sorted(traffic_dir.glob("*.csv")) if traffic_dir.is_dir() else []
    if not traffic_csvs:
        raise FileNotFoundError(f"No se encontraron CSVs de tráfico en: {traffic_dir}")

    open_meteo_path = raw_dir / "open_meteo_2024_m30_centroid.json"
    if not open_meteo_path.is_file():
        raise FileNotFoundError(f"Falta el fichero de Open-Meteo: {open_meteo_path}")

    if manifest_path is not None:
        all_inputs: list[Path] = [
            pmed_path,
            stations_path,
            *weather_csvs,
            *traffic_csvs,
            open_meteo_path,
        ]
        for input_file in all_inputs:
            verify_manifest_checksum(input_file, manifest_path)

    return pmed_path, stations_path, weather_csvs, traffic_csvs, open_meteo_path


def _load_open_meteo_centroid_json(
    file_path: Path,
    *,
    source_location_id: str = DEFAULT_OPEN_METEO_SOURCE_ID,
) -> pd.DataFrame:
    """Convierte el JSON horario de Open-Meteo al esquema exacto ``OPEN_METEO_OUTPUT_COLUMNS``."""
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    parsed = _parse_open_meteo_hourly_payload(payload, DEFAULT_OPEN_METEO_VARIABLES)
    if not parsed:
        return _empty_open_meteo_df()

    rows = [
        {
            "source_location_id": source_location_id,
            "observed_at_utc": hour_utc,
            "temperature_c": values.get("temperature_2m"),
            "precipitation_mm": values.get("precipitation"),
            "rain_mm": values.get("rain"),
            "visibility_m": values.get("visibility"),
            "wind_speed_kmh": values.get("wind_speed_10m"),
            "weather_code": values.get("weather_code"),
        }
        for hour_utc, values in sorted(parsed.items(), key=lambda item: item[0])
    ]
    raw_df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "source_location_id": raw_df["source_location_id"].astype("string"),
            "observed_at_utc": pd.to_datetime(raw_df["observed_at_utc"], utc=True).astype(
                "datetime64[ns, UTC]"
            ),
            "temperature_c": pd.to_numeric(raw_df["temperature_c"], errors="coerce").astype(
                "float32"
            ),
            "precipitation_mm": pd.to_numeric(
                raw_df["precipitation_mm"], errors="coerce"
            ).astype("float32"),
            "rain_mm": pd.to_numeric(raw_df["rain_mm"], errors="coerce").astype("float32"),
            "visibility_m": pd.to_numeric(raw_df["visibility_m"], errors="coerce").astype(
                "float32"
            ),
            "wind_speed_kmh": pd.to_numeric(raw_df["wind_speed_kmh"], errors="coerce").astype(
                "float32"
            ),
            "weather_code": pd.to_numeric(raw_df["weather_code"], errors="coerce")
            .round()
            .astype("Int16"),
        }
    )
    return out.loc[:, list(OPEN_METEO_OUTPUT_COLUMNS)]


def _accumulate_traffic_stats(target: TrafficLoadStats, source: TrafficLoadStats) -> None:
    """Suma contadores de ingesta de un fichero de tráfico al acumulador global."""
    target.rows_read += source.rows_read
    target.rows_filtered_non_m30 += source.rows_filtered_non_m30
    target.rows_filtered_error += source.rows_filtered_error
    target.negative_values_converted += source.negative_values_converted
    target.exact_duplicates_removed += source.exact_duplicates_removed
    target.conflicting_duplicates_quarantined += source.conflicting_duplicates_quarantined
    target.ambiguous_quarantined_rows += source.ambiguous_quarantined_rows
    target.nonexistent_dst_quarantined_rows += source.nonexistent_dst_quarantined_rows


def _record_observation_counts(
    hourly_df: pd.DataFrame,
    distribution: dict[str, int],
) -> None:
    """Acumula la distribución de ``valid_15min_observations`` (1..4) antes del filtrado."""
    if hourly_df.empty:
        return
    counts = hourly_df["valid_15min_observations"].value_counts()
    for obs_val, row_count in counts.items():
        if pd.isna(obs_val):
            continue
        key = str(int(obs_val))
        distribution[key] = distribution.get(key, 0) + int(row_count)


def _aggregate_and_filter_part(
    raw_15min_df: pd.DataFrame,
    aggregator: HourlyTrafficAggregator,
    *,
    min_obs: int,
    stats: TrafficLoadStats,
    obs_distribution: dict[str, int],
    hourly_parts: list[pd.DataFrame],
) -> None:
    """Agrega un bloque de 15 min, registra distribución 1..4 y conserva horas ``>= min_obs``."""
    hourly_df = aggregator.aggregate(raw_15min_df)
    stats.exact_duplicates_removed += aggregator.last_report.exact_duplicates_removed
    stats.conflicting_duplicates_quarantined += (
        aggregator.last_report.conflicting_duplicates_quarantined
    )
    _record_observation_counts(hourly_df, obs_distribution)
    eligible = hourly_df.loc[hourly_df["valid_15min_observations"] >= min_obs].copy()
    if not eligible.empty:
        hourly_parts.append(eligible)


def _ingest_hourly_traffic(
    traffic_csvs: Sequence[Path],
    *,
    manifest_path: Path | None,
    chunksize: int,
    min_obs: int,
) -> tuple[pd.DataFrame, TrafficLoadStats, dict[str, int]]:
    """Ingesta CSVs mensuales por chunks evitando duplicados en bordes entre meses."""
    traffic_loader = MadridTrafficLoader(chunksize=chunksize)
    aggregator = HourlyTrafficAggregator(min_valid_15min_observations=1)
    total_stats = TrafficLoadStats()
    obs_distribution: dict[str, int] = {"1": 0, "2": 0, "3": 0, "4": 0}
    hourly_parts: list[pd.DataFrame] = []
    boundary_chunks: list[pd.DataFrame] = []

    for idx, csv_path in enumerate(traffic_csvs, start=1):
        print(
            f"[ingest {idx}/{len(traffic_csvs)}] Procesando {csv_path.name}...",
            flush=True,
        )
        month_chunks = [
            chunk
            for chunk in traffic_loader.iter_normalized_chunks(
                csv_path,
                manifest_path=manifest_path,
            )
            if not chunk.empty
        ]
        _accumulate_traffic_stats(total_stats, traffic_loader.last_stats)
        if not month_chunks:
            continue

        month_df = (
            month_chunks[0]
            if len(month_chunks) == 1
            else pd.concat(month_chunks, ignore_index=True)
        )
        observed_utc = month_df["observed_at"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        hour_utc = (observed_utc - pd.Timedelta(seconds=1)).dt.floor("h")
        min_hour = hour_utc.min()
        max_hour = hour_utc.max()
        boundary_mask = (hour_utc == min_hour) | (hour_utc == max_hour)

        if boundary_mask.any():
            boundary_chunks.append(month_df.loc[boundary_mask].copy())

        interior_df = month_df.loc[~boundary_mask]
        if not interior_df.empty:
            _aggregate_and_filter_part(
                interior_df,
                aggregator,
                min_obs=min_obs,
                stats=total_stats,
                obs_distribution=obs_distribution,
                hourly_parts=hourly_parts,
            )

    if boundary_chunks:
        boundary_df = (
            boundary_chunks[0]
            if len(boundary_chunks) == 1
            else pd.concat(boundary_chunks, ignore_index=True)
        )
        _aggregate_and_filter_part(
            boundary_df,
            aggregator,
            min_obs=min_obs,
            stats=total_stats,
            obs_distribution=obs_distribution,
            hourly_parts=hourly_parts,
        )

    if not hourly_parts:
        return _empty_hourly_traffic_df(), total_stats, obs_distribution

    hourly_traffic_df = (
        pd.concat(hourly_parts, ignore_index=True)
        .sort_values(["sensor_id", "hour_utc"], kind="mergesort")
        .reset_index(drop=True)
    )
    if hourly_traffic_df.duplicated(subset=["sensor_id", "hour_utc"]).any():
        raise ValueError(
            "Se detectaron claves (sensor_id, hour_utc) duplicadas tras la agregación horaria."
        )
    return hourly_traffic_df, total_stats, obs_distribution


def build_integrated_dataset(
    raw_dir: Path = DEFAULT_RAW_DIR,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    min_obs: int = 2,
    chunksize: int = 100_000,
    min_coverage_ratio: float = 0.95,
    enforce_coverage_threshold: bool = True,
) -> dict[str, Any]:
    """Ejecuta la ingesta reproducible completa y exporta Parquet + informe JSON H2.

    Args:
        raw_dir: Directorio raíz con catálogos, ``weather/``, ``traffic/`` y Open-Meteo JSON.
        manifest_path: Ruta al fichero ``manifest.csv`` de hashes SHA-256 (o ``None``).
        output_dir: Directorio destino para el dataset Parquet particionado.
        report_path: Ruta destino para el informe JSON de calidad H2.
        min_obs: Mínimo de observaciones válidas de 15 minutos por hora (1..4).
        chunksize: Tamaño de chunk para lectura por bloques de CSVs de tráfico.
        min_coverage_ratio: Umbral mínimo de cobertura meteorológica (0.0..1.0).
        enforce_coverage_threshold: Si es ``True``, falla si no se alcanza el umbral.

    Returns:
        Diccionario completo con estadísticas de ingesta, cobertura y exportación.

    Raises:
        FileNotFoundError: Si falta el manifiesto o algún fichero de entrada obligatorio.
        ValueError: Si ``min_obs`` está fuera de ``[1, 4]`` o hay claves horarias duplicadas.
    """
    if not 1 <= min_obs <= 4:
        raise ValueError("min_obs debe estar entre 1 y 4.")

    pmed_path, stations_path, weather_csvs, traffic_csvs, open_meteo_path = (
        _collect_and_verify_inputs(raw_dir, manifest_path)
    )

    sensor_catalog_df = MadridSensorCatalogLoader().load_file(
        pmed_path,
        manifest_path=manifest_path,
    )
    weather_stations_df = MadridWeatherStationCatalog().load_file(
        stations_path,
        manifest_path=manifest_path,
    )

    weather_loader = MadridWeatherLoader()
    weather_frames = [
        weather_loader.load_file(csv_path, manifest_path=manifest_path)
        for csv_path in weather_csvs
    ]
    non_empty_weather = [df for df in weather_frames if not df.empty]
    if non_empty_weather:
        municipal_weather_df = (
            pd.concat(non_empty_weather, ignore_index=True)
            .sort_values(["source_location_id", "observed_at_utc"], kind="mergesort")
            .drop_duplicates(subset=["source_location_id", "observed_at_utc"], keep="last")
            .reset_index(drop=True)
        )
    else:
        municipal_weather_df = _empty_municipal_weather_df()

    open_meteo_df = _load_open_meteo_centroid_json(open_meteo_path)

    hourly_traffic_df, traffic_stats, obs_distribution = _ingest_hourly_traffic(
        traffic_csvs,
        manifest_path=manifest_path,
        chunksize=chunksize,
        min_obs=min_obs,
    )

    print(
        f"[ingest] Tráfico horario agregado: {len(hourly_traffic_df)} filas elegibles. "
        "Ejecutando cruce meteorológico...",
        flush=True,
    )
    builder = MadridDatasetBuilder(
        min_weather_coverage_ratio=min_coverage_ratio,
        enforce_coverage_threshold=enforce_coverage_threshold,
    )
    integrated_df, quality_report = builder.build(
        hourly_traffic_df=hourly_traffic_df,
        sensor_catalog_df=sensor_catalog_df,
        municipal_weather_df=municipal_weather_df,
        weather_stations_df=weather_stations_df,
        open_meteo_df=open_meteo_df,
    )
    print(
        f"[ingest] Cruce meteorológico completado (cobertura="
        f"{quality_report.weather_coverage_ratio * 100:.2f}%). Exportando Parquet...",
        flush=True,
    )

    parquet_files = export_partitioned_parquet(integrated_df, output_dir)

    time_range_utc = (
        {
            "min_hour_utc": integrated_df["hour_utc"].min().isoformat(),
            "max_hour_utc": integrated_df["hour_utc"].max().isoformat(),
        }
        if not integrated_df.empty
        else {"min_hour_utc": None, "max_hour_utc": None}
    )

    report_payload: dict[str, Any] = {
        "traffic_load_stats": {
            "rows_read": int(traffic_stats.rows_read),
            "rows_filtered_non_m30": int(traffic_stats.rows_filtered_non_m30),
            "rows_filtered_error": int(traffic_stats.rows_filtered_error),
            "negative_values_converted": int(traffic_stats.negative_values_converted),
            "exact_duplicates_removed": int(traffic_stats.exact_duplicates_removed),
            "conflicting_duplicates_quarantined": int(
                traffic_stats.conflicting_duplicates_quarantined
            ),
            "ambiguous_quarantined_rows": int(traffic_stats.ambiguous_quarantined_rows),
            "nonexistent_dst_quarantined_rows": int(
                traffic_stats.nonexistent_dst_quarantined_rows
            ),
        },
        "valid_15min_observations_distribution": obs_distribution,
        "min_valid_15min_observations": int(min_obs),
        "dataset_quality_report": asdict(quality_report),
        "parquet_files_count": len(parquet_files),
        "total_integrated_rows": len(integrated_df),
        "unique_sensors": (
            int(integrated_df["sensor_id"].nunique()) if not integrated_df.empty else 0
        ),
        "time_range_utc": time_range_utc,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"Dataset integrado generado: {report_payload['total_integrated_rows']} filas, "
        f"{report_payload['unique_sensors']} sensores, "
        f"{report_payload['parquet_files_count']} ficheros Parquet, "
        f"cobertura={quality_report.weather_coverage_ratio * 100:.2f}% "
        f"(umbral={quality_report.meets_coverage_threshold})."
    )
    return report_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Construye el analizador de argumentos CLI para ``build_dataset``."""
    parser = argparse.ArgumentParser(
        description="Ingesta reproducible e integración horaria de tráfico M30 y meteorología."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directorio raíz de ficheros crudos (por defecto: data/raw).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Ruta al manifiesto SHA-256 (por defecto: data/manifest.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directorio de salida para Parquet particionado.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Ruta del informe JSON de calidad H2.",
    )
    parser.add_argument(
        "--min-obs",
        type=int,
        default=2,
        help="Mínimo de observaciones válidas de 15 minutos por hora (por defecto: 2).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=100_000,
        help="Tamaño de bloque de lectura CSV de tráfico (por defecto: 100000).",
    )
    parser.add_argument(
        "--min-coverage-ratio",
        type=float,
        default=0.95,
        help="Umbral mínimo de cobertura meteorológica (por defecto: 0.95).",
    )
    parser.add_argument(
        "--allow-low-coverage",
        action="store_true",
        default=False,
        help="Permite completar la exportación aunque la cobertura quede bajo el umbral.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada CLI para ejecutar la ingesta e integración del dataset."""
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    build_integrated_dataset(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        report_path=args.report_path,
        min_obs=args.min_obs,
        chunksize=args.chunksize,
        min_coverage_ratio=args.min_coverage_ratio,
        enforce_coverage_threshold=not args.allow_low_coverage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
