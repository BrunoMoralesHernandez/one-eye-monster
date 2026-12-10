"""Integración horaria tráfico + meteorología híbrida, informe de calidad y Parquet."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from one_eye_monster.data.madrid_weather import (
    DEFAULT_MAX_STATION_DISTANCE_KM,
    MIN_MUNICIPAL_WEATHER_YEAR,
    NearestWeatherStationResolver,
)
from one_eye_monster.data.open_meteo import OpenMeteoClient
from one_eye_monster.data.weather_cache import WeatherDataError

DEFAULT_MAX_MATCH_DISTANCE_MINUTES: int = 30
DEFAULT_MIN_WEATHER_COVERAGE_RATIO: float = 0.95

INTEGRATED_DATASET_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "hour_utc",
    "local_datetime",
    "intensity_vph",
    "occupancy_pct",
    "road_load",
    "avg_speed_kmh",
    "valid_15min_observations",
    "temperature_c",
    "precipitation_mm",
    "rain_mm",
    "visibility_m",
    "wind_speed_kmh",
    "weather_code",
    "weather_source",
    "source_location_id",
    "weather_match_distance_minutes",
    "station_distance_km",
    "municipal_fields_count",
)

_MUNICIPAL_PRIORITY_FIELDS: tuple[str, ...] = (
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
)

_OPEN_METEO_EXCLUSIVE_FIELDS: tuple[str, ...] = (
    "rain_mm",
    "visibility_m",
    "weather_code",
)

_ALL_WEATHER_FIELDS: tuple[str, ...] = (
    *_MUNICIPAL_PRIORITY_FIELDS,
    *_OPEN_METEO_EXCLUSIVE_FIELDS,
)


@dataclass
class DatasetQualityReport:
    """Informe de calidad, cobertura meteorológica y trazabilidad del cruce (Hito H2)."""

    eligible_traffic_hours: int
    matched_weather_hours: int
    complete_weather_hours: int
    weather_coverage_ratio: float
    min_weather_coverage_ratio: float
    meets_coverage_threshold: bool
    pre_min_year_rows_excluded: int = 0
    sensors_without_nearby_station: list[int] = field(default_factory=list)
    open_meteo_fallback_counts: dict[str, int] = field(default_factory=dict)
    open_meteo_failed_sensors: list[int] = field(default_factory=list)
    null_counts: dict[str, int] = field(default_factory=dict)
    max_match_distance_minutes: int | None = None
    mean_station_distance_km: float | None = None


class CoverageThresholdError(Exception):
    """Error lanzado cuando la cobertura meteorológica no alcanza el umbral mínimo (95 %)."""

    def __init__(self, report: DatasetQualityReport) -> None:
        """Adjunta el informe completo de calidad al error de bloqueo de H2."""
        self.report: DatasetQualityReport = report
        pct = report.weather_coverage_ratio * 100.0
        min_pct = report.min_weather_coverage_ratio * 100.0
        super().__init__(
            f"Cobertura meteorológica insuficiente ({pct:.2f}% < {min_pct:.2f}%): "
            f"{report.complete_weather_hours}/{report.eligible_traffic_hours} horas elegibles."
        )


def _empty_integrated_dataset_df() -> pd.DataFrame:
    """Devuelve un DataFrame integrado vacío con los dtypes exactos del Spec 002."""
    return pd.DataFrame(
        {
            "sensor_id": pd.Series(dtype="int32"),
            "hour_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "local_datetime": pd.Series(dtype="datetime64[ns, Europe/Madrid]"),
            "intensity_vph": pd.Series(dtype="float32"),
            "occupancy_pct": pd.Series(dtype="float32"),
            "road_load": pd.Series(dtype="float32"),
            "avg_speed_kmh": pd.Series(dtype="float32"),
            "valid_15min_observations": pd.Series(dtype="Int8"),
            "temperature_c": pd.Series(dtype="float32"),
            "precipitation_mm": pd.Series(dtype="float32"),
            "rain_mm": pd.Series(dtype="float32"),
            "visibility_m": pd.Series(dtype="float32"),
            "wind_speed_kmh": pd.Series(dtype="float32"),
            "weather_code": pd.Series(dtype="Int16"),
            "weather_source": pd.Categorical([], categories=["madrid_municipal", "open_meteo"]),
            "source_location_id": pd.Series(dtype="string"),
            "weather_match_distance_minutes": pd.Series(dtype="Int16"),
            "station_distance_km": pd.Series(dtype="float32"),
            "municipal_fields_count": pd.Series(dtype="Int8"),
        }
    )


def _timestamps_to_utc_ns(series: pd.Series) -> np.ndarray:
    """Convierte una serie temporal aware en nanosegundos UTC ``int64``."""
    utc_series = pd.to_datetime(series, utc=True).astype("datetime64[ns, UTC]")
    return utc_series.astype("int64").to_numpy()


def _match_nearest_within_tolerance(
    target_ns: np.ndarray,
    candidate_ns: np.ndarray,
    max_tolerance_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Empareja cada instante objetivo con el candidato más cercano dentro de la tolerancia.

    En caso de empate exacto de distancia temporal, prefiere el instante anterior
    (Spec 002 §4.2 regla 3).

    Args:
        target_ns: Vector ``int64`` de instantes objetivo en nanosegundos UTC.
        candidate_ns: Vector ``int64`` **ordenado** de instantes candidatos en ns UTC.
        max_tolerance_minutes: Tolerancia máxima en minutos (p. ej. 30).

    Returns:
        Tupla ``(matched_indices, match_distances_minutes)`` donde ``matched_indices``
        contiene ``-1`` si no hubo emparejamiento dentro de la tolerancia.
    """
    n_targets = len(target_ns)
    n_cand = len(candidate_ns)
    if n_targets == 0 or n_cand == 0:
        return np.full(n_targets, -1, dtype=np.int64), np.full(n_targets, -1, dtype=np.int64)

    max_tol_ns = int(max_tolerance_minutes) * 60 * 1_000_000_000
    pos = np.searchsorted(candidate_ns, target_ns, side="left")

    has_right = pos < n_cand
    has_left = pos > 0
    right_idx = np.minimum(pos, n_cand - 1)
    left_idx = np.maximum(pos - 1, 0)

    diff_right = np.where(has_right, candidate_ns[right_idx] - target_ns, -1)
    diff_left = np.where(has_left, target_ns - candidate_ns[left_idx], -1)

    exact_right = has_right & (diff_right == 0)
    both = (~exact_right) & has_left & has_right
    only_left = (~exact_right) & has_left & (~has_right)
    only_right = (~exact_right) & (~has_left) & has_right

    pick_right = exact_right | (both & (diff_right < diff_left)) | only_right
    pick_left = (both & (diff_left <= diff_right)) | only_left

    chosen_idx = np.where(pick_right, right_idx, np.where(pick_left, left_idx, -1))
    chosen_diff = np.where(
        exact_right,
        0,
        np.where(
            both,
            np.minimum(diff_left, diff_right),
            np.where(only_left, diff_left, np.where(only_right, diff_right, -1)),
        ),
    )

    within_tol = (chosen_idx != -1) & (chosen_diff <= max_tol_ns)
    matched_idx = np.where(within_tol, chosen_idx, -1).astype(np.int64)
    matched_dist_min = np.where(
        within_tol,
        np.rint(chosen_diff / 60_000_000_000.0).astype(np.int64),
        -1,
    )
    return matched_idx, matched_dist_min


class MadridDatasetBuilder:
    """Orquesta la integración horaria de tráfico M30 y meteorología híbrida."""

    def __init__(
        self,
        *,
        max_station_distance_km: float = DEFAULT_MAX_STATION_DISTANCE_KM,
        max_weather_match_distance_minutes: int = DEFAULT_MAX_MATCH_DISTANCE_MINUTES,
        min_weather_coverage_ratio: float = DEFAULT_MIN_WEATHER_COVERAGE_RATIO,
        min_year: int = MIN_MUNICIPAL_WEATHER_YEAR,
        enforce_coverage_threshold: bool = True,
    ) -> None:
        """Inicializa el constructor del dataset horario integrado.

        Args:
            max_station_distance_km: Distancia máxima sensor-estación municipal (15 km).
            max_weather_match_distance_minutes: Tolerancia temporal máxima del cruce (30 min).
            min_weather_coverage_ratio: Umbral mínimo de cobertura sobre horas elegibles (0.95).
            min_year: Año mínimo admitido en el dataset integrado (2019).
            enforce_coverage_threshold: Si es ``True``, lanza ``CoverageThresholdError``
                cuando la cobertura cae por debajo del umbral configurado.
        """
        if max_weather_match_distance_minutes < 0:
            raise ValueError("max_weather_match_distance_minutes no puede ser negativo.")
        if not 0.0 <= min_weather_coverage_ratio <= 1.0:
            raise ValueError("min_weather_coverage_ratio debe estar en [0.0, 1.0].")
        self._station_resolver = NearestWeatherStationResolver(
            max_station_distance_km=max_station_distance_km
        )
        self._max_match_minutes: int = max_weather_match_distance_minutes
        self._min_coverage_ratio: float = min_weather_coverage_ratio
        self._min_year: int = min_year
        self._enforce_coverage_threshold: bool = enforce_coverage_threshold

    def build(
        self,
        *,
        hourly_traffic_df: pd.DataFrame,
        sensor_catalog_df: pd.DataFrame,
        municipal_weather_df: pd.DataFrame | None = None,
        weather_stations_df: pd.DataFrame | None = None,
        open_meteo_df: pd.DataFrame | None = None,
        open_meteo_client: OpenMeteoClient | None = None,
        enforce_coverage_threshold: bool | None = None,
    ) -> tuple[pd.DataFrame, DatasetQualityReport]:
        """Construye el dataset horario integrado y su informe de calidad.

        Reglas aplicadas (Spec 002 §4.2):
        - Prioriza ``temperature_c``, ``precipitation_mm`` y ``wind_speed_kmh`` desde
          la estación municipal más cercana (<= 15 km) dentro de <= 30 min.
        - Complementa huecos y aporta exclusivamente ``rain_mm``, ``visibility_m`` y
          ``weather_code`` desde Open-Meteo (nunca copia precipitación municipal en
          ``rain_mm`` ni inventa visibilidad o código meteorológico).
        - Calcula la cobertura sobre **todas** las horas de tráfico elegibles sin
          eliminar del denominador aquellas en las que falle la meteorología.

        Args:
            hourly_traffic_df: Tráfico horario elegible (salida de ``HourlyTrafficAggregator``).
            sensor_catalog_df: Catálogo normalizado de sensores M30.
            municipal_weather_df: Observaciones municipales horarias normalizadas.
            weather_stations_df: Catálogo de estaciones meteorológicas municipales.
            open_meteo_df: Tabla pre-descargada de Open-Meteo Archive (opcional).
            open_meteo_client: Cliente Open-Meteo con caché para descarga bajo demanda.
            enforce_coverage_threshold: Si es ``True`` y la cobertura es inferior al
                umbral configurado, lanza ``CoverageThresholdError``.

        Returns:
            Tupla ``(integrated_df, quality_report)``.

        Raises:
            CoverageThresholdError: Si ``enforce_coverage_threshold=True`` y la
                cobertura meteorológica queda por debajo de ``min_weather_coverage_ratio``.
        """
        if hourly_traffic_df.empty:
            empty_report = DatasetQualityReport(
                eligible_traffic_hours=0,
                matched_weather_hours=0,
                complete_weather_hours=0,
                weather_coverage_ratio=1.0,
                min_weather_coverage_ratio=self._min_coverage_ratio,
                meets_coverage_threshold=True,
                open_meteo_fallback_counts={f: 0 for f in _MUNICIPAL_PRIORITY_FIELDS},
                null_counts={col: 0 for col in INTEGRATED_DATASET_COLUMNS},
            )
            return _empty_integrated_dataset_df(), empty_report

        base = hourly_traffic_df.copy().reset_index(drop=True)
        base["hour_utc"] = pd.to_datetime(base["hour_utc"], utc=True).astype(
            "datetime64[ns, UTC]"
        )
        base["local_datetime"] = (
            base["hour_utc"]
            .dt.tz_convert("Europe/Madrid")
            .astype("datetime64[ns, Europe/Madrid]")
        )

        min_utc = pd.Timestamp(year=self._min_year, month=1, day=1, tz="UTC")
        in_period_mask = base["hour_utc"] >= min_utc
        pre_min_year_excluded = int((~in_period_mask).sum())
        base = base.loc[in_period_mask].sort_values(
            ["sensor_id", "hour_utc"], kind="mergesort"
        ).reset_index(drop=True)

        n_rows = len(base)
        if n_rows == 0:
            empty_report = DatasetQualityReport(
                eligible_traffic_hours=0,
                matched_weather_hours=0,
                complete_weather_hours=0,
                weather_coverage_ratio=1.0,
                min_weather_coverage_ratio=self._min_coverage_ratio,
                meets_coverage_threshold=True,
                pre_min_year_rows_excluded=pre_min_year_excluded,
                open_meteo_fallback_counts={f: 0 for f in _MUNICIPAL_PRIORITY_FIELDS},
                null_counts={col: 0 for col in INTEGRATED_DATASET_COLUMNS},
            )
            return _empty_integrated_dataset_df(), empty_report

        # 1. Resolver estación municipal más cercana (límite 15 km) por sensor presente.
        present_sensors = sorted(int(s) for s in base["sensor_id"].unique())
        sensors_subset = sensor_catalog_df.loc[
            sensor_catalog_df["sensor_id"].isin(present_sensors)
        ].copy()

        station_assignments: dict[int, tuple[str | None, float]] = {}
        sensors_without_nearby: list[int] = []

        if weather_stations_df is not None and not weather_stations_df.empty:
            resolved = self._station_resolver.resolve(sensors_subset, weather_stations_df)
            resolved_by_id = {
                int(row.sensor_id): (
                    None if pd.isna(row.station_id) else str(row.station_id),
                    float(row.station_distance_km) if pd.notna(row.station_distance_km) else np.nan,
                    bool(row.within_distance_limit),
                )
                for row in resolved.itertuples(index=False)
            }
            for s_id in present_sensors:
                if s_id in resolved_by_id:
                    st_id, dist_km, within = resolved_by_id[s_id]
                    station_assignments[s_id] = (st_id, dist_km)
                    if not within:
                        sensors_without_nearby.append(s_id)
                else:
                    station_assignments[s_id] = (None, np.nan)
                    sensors_without_nearby.append(s_id)
        else:
            for s_id in present_sensors:
                station_assignments[s_id] = (None, np.nan)
                sensors_without_nearby.append(s_id)

        # 2. Preparar Open-Meteo (desde DataFrame pre-cargado o cliente con caché).
        open_meteo_failed_sensors: list[int] = []
        effective_open_meteo_df = open_meteo_df
        has_open_meteo_source = (open_meteo_df is not None) or (open_meteo_client is not None)

        if effective_open_meteo_df is None and open_meteo_client is not None:
            fetched_parts: list[pd.DataFrame] = []
            catalog_coords = {
                int(row.sensor_id): (float(row.latitude), float(row.longitude))
                for row in sensors_subset.itertuples(index=False)
                if pd.notna(getattr(row, "latitude", np.nan))
                and pd.notna(getattr(row, "longitude", np.nan))
            }
            for s_id in present_sensors:
                coords = catalog_coords.get(s_id)
                if coords is None:
                    open_meteo_failed_sensors.append(s_id)
                    continue
                sensor_hours = [
                    ts.to_pydatetime()
                    for ts in base.loc[base["sensor_id"] == s_id, "hour_utc"]
                ]
                try:
                    om_part = open_meteo_client.fetch_archive(
                        latitude=coords[0],
                        longitude=coords[1],
                        hours_utc=sensor_hours,
                        source_location_id=f"sensor:{s_id}",
                    )
                    om_part = om_part.copy()
                    om_part["sensor_id"] = np.int32(s_id)
                    fetched_parts.append(om_part)
                except WeatherDataError:
                    open_meteo_failed_sensors.append(s_id)
            if fetched_parts:
                effective_open_meteo_df = pd.concat(fetched_parts, ignore_index=True)

        # 3. Indexar tablas meteorológicas por ubicación para emparejamiento temporal rápido.
        municipal_by_station: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
        if municipal_weather_df is not None and not municipal_weather_df.empty:
            mun_sorted = municipal_weather_df.copy()
            mun_sorted["observed_at_utc"] = pd.to_datetime(
                mun_sorted["observed_at_utc"], utc=True
            ).astype("datetime64[ns, UTC]")
            mun_sorted = mun_sorted.sort_values(
                ["source_location_id", "observed_at_utc"], kind="mergesort"
            )
            for st_id, grp in mun_sorted.groupby("source_location_id", sort=False):
                grp_reset = grp.reset_index(drop=True)
                municipal_by_station[str(st_id)] = (
                    _timestamps_to_utc_ns(grp_reset["observed_at_utc"]),
                    grp_reset,
                )

        om_by_sensor: dict[int, tuple[np.ndarray, pd.DataFrame]] = {}
        om_by_location: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
        om_default_pair: tuple[np.ndarray, pd.DataFrame] | None = None

        if effective_open_meteo_df is not None and not effective_open_meteo_df.empty:
            om_sorted = effective_open_meteo_df.copy()
            om_sorted["observed_at_utc"] = pd.to_datetime(
                om_sorted["observed_at_utc"], utc=True
            ).astype("datetime64[ns, UTC]")
            if "sensor_id" in om_sorted.columns:
                om_sorted = om_sorted.sort_values(
                    ["sensor_id", "observed_at_utc"], kind="mergesort"
                )
                for s_id, grp in om_sorted.groupby("sensor_id", sort=False):
                    grp_reset = grp.reset_index(drop=True)
                    om_by_sensor[int(s_id)] = (
                        _timestamps_to_utc_ns(grp_reset["observed_at_utc"]),
                        grp_reset,
                    )
            elif "source_location_id" in om_sorted.columns:
                om_sorted = om_sorted.sort_values(
                    ["source_location_id", "observed_at_utc"], kind="mergesort"
                )
                unique_locs = om_sorted["source_location_id"].astype("string").unique()
                for loc_id, grp in om_sorted.groupby("source_location_id", sort=False):
                    grp_reset = grp.reset_index(drop=True)
                    pair = (_timestamps_to_utc_ns(grp_reset["observed_at_utc"]), grp_reset)
                    om_by_location[str(loc_id)] = pair
                if len(unique_locs) == 1:
                    only_loc = str(unique_locs[0])
                    if not only_loc.startswith("sensor:"):
                        om_default_pair = om_by_location[only_loc]

        # 4. Arrays vectorizados de salida inicializados como ausentes.
        temp_arr = np.full(n_rows, np.nan, dtype=np.float32)
        precip_arr = np.full(n_rows, np.nan, dtype=np.float32)
        rain_arr = np.full(n_rows, np.nan, dtype=np.float32)
        vis_arr = np.full(n_rows, np.nan, dtype=np.float32)
        wind_arr = np.full(n_rows, np.nan, dtype=np.float32)
        wcode_vals = np.zeros(n_rows, dtype=np.int16)
        wcode_mask = np.zeros(n_rows, dtype=bool)
        weather_source_codes = np.full(n_rows, -1, dtype=np.int8)
        source_loc_arr = np.empty(n_rows, dtype=object)
        source_loc_arr.fill(pd.NA)
        match_dist_vals = np.zeros(n_rows, dtype=np.int16)
        match_dist_mask = np.zeros(n_rows, dtype=bool)
        station_dist_arr = np.full(n_rows, np.nan, dtype=np.float32)
        mun_count_arr = np.zeros(n_rows, dtype=np.int8)

        fallback_counts: dict[str, int] = {f: 0 for f in _MUNICIPAL_PRIORITY_FIELDS}
        all_target_ns = _timestamps_to_utc_ns(base["hour_utc"])

        def _extract_float32_col(df_src: pd.DataFrame, col: str) -> np.ndarray:
            if col not in df_src.columns:
                return np.full(len(df_src), np.nan, dtype=np.float32)
            return pd.to_numeric(df_src[col], errors="coerce").to_numpy(dtype=np.float32)

        mun_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for st_id, (_, mun_grp) in municipal_by_station.items():
            mun_arrays[st_id] = (
                _extract_float32_col(mun_grp, "temperature_c"),
                _extract_float32_col(mun_grp, "precipitation_mm"),
                _extract_float32_col(mun_grp, "wind_speed_kmh"),
            )

        om_arrays_cache: dict[
            int,
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ],
        ] = {}

        def _get_om_arrays(
            om_frame: pd.DataFrame,
        ) -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]:
            key = id(om_frame)
            cached_tuple = om_arrays_cache.get(key)
            if cached_tuple is not None:
                return cached_tuple
            if "weather_code" in om_frame.columns:
                wc_num = pd.to_numeric(om_frame["weather_code"], errors="coerce")
                wc_valid = wc_num.notna().to_numpy(dtype=bool)
                wc_vals = wc_num.fillna(0).round().to_numpy(dtype=np.int16)
            else:
                wc_valid = np.zeros(len(om_frame), dtype=bool)
                wc_vals = np.zeros(len(om_frame), dtype=np.int16)

            if "source_location_id" in om_frame.columns:
                raw_locs = om_frame["source_location_id"]
                loc_arr = np.where(
                    raw_locs.notna().to_numpy(dtype=bool),
                    raw_locs.astype("string").fillna("").to_numpy(dtype=object),
                    None,
                )
            else:
                loc_arr = np.full(len(om_frame), None, dtype=object)

            packed = (
                _extract_float32_col(om_frame, "temperature_c"),
                _extract_float32_col(om_frame, "precipitation_mm"),
                _extract_float32_col(om_frame, "wind_speed_kmh"),
                _extract_float32_col(om_frame, "rain_mm"),
                _extract_float32_col(om_frame, "visibility_m"),
                wc_vals,
                wc_valid,
                loc_arr,
            )
            om_arrays_cache[key] = packed
            return packed

        for s_id, sensor_group in base.groupby("sensor_id", sort=False):
            sensor_int = int(s_id)
            row_positions = sensor_group.index.to_numpy()
            n_grp = len(row_positions)
            target_ns = all_target_ns[row_positions]

            assigned_station, assigned_dist = station_assignments.get(sensor_int, (None, np.nan))
            if assigned_station is not None:
                station_dist_arr[row_positions] = np.float32(assigned_dist)

            # Cruce municipal (si el sensor tiene estación <= 15 km y hay datos municipales).
            mun_matched_idx = np.full(n_grp, -1, dtype=np.int64)
            mun_dist_min = np.full(n_grp, -1, dtype=np.int64)
            has_mun_df = assigned_station is not None and assigned_station in municipal_by_station
            if has_mun_df:
                assert assigned_station is not None
                mun_cand_ns, _ = municipal_by_station[assigned_station]
                mun_matched_idx, mun_dist_min = _match_nearest_within_tolerance(
                    target_ns, mun_cand_ns, self._max_match_minutes
                )

            # Cruce Open-Meteo (si existe para este sensor/ubicación).
            om_pair = (
                om_by_sensor.get(sensor_int)
                or om_by_location.get(f"sensor:{sensor_int}")
                or om_by_location.get(str(sensor_int))
                or om_default_pair
            )
            om_matched_idx = np.full(n_grp, -1, dtype=np.int64)
            om_dist_min = np.full(n_grp, -1, dtype=np.int64)
            om_df: pd.DataFrame | None = None
            if om_pair is not None:
                om_cand_ns, om_df = om_pair
                om_matched_idx, om_dist_min = _match_nearest_within_tolerance(
                    target_ns, om_cand_ns, self._max_match_minutes
                )

            m_valid = mun_matched_idx >= 0
            if has_mun_df and m_valid.any():
                assert assigned_station is not None
                mun_t_src, mun_p_src, mun_w_src = mun_arrays[assigned_station]
                m_safe = np.where(m_valid, mun_matched_idx, 0)
                mun_temp = np.where(m_valid, mun_t_src[m_safe], np.nan)
                mun_precip = np.where(m_valid, mun_p_src[m_safe], np.nan)
                mun_wind = np.where(m_valid, mun_w_src[m_safe], np.nan)
            else:
                mun_temp = np.full(n_grp, np.nan, dtype=np.float32)
                mun_precip = np.full(n_grp, np.nan, dtype=np.float32)
                mun_wind = np.full(n_grp, np.nan, dtype=np.float32)

            o_valid = om_matched_idx >= 0
            if om_df is not None and o_valid.any():
                (
                    om_t_src,
                    om_p_src,
                    om_w_src,
                    om_r_src,
                    om_v_src,
                    om_wc_vals_src,
                    om_wc_valid_src,
                    om_loc_src,
                ) = _get_om_arrays(om_df)
                o_safe = np.where(o_valid, om_matched_idx, 0)
                om_temp = np.where(o_valid, om_t_src[o_safe], np.nan)
                om_precip = np.where(o_valid, om_p_src[o_safe], np.nan)
                om_wind = np.where(o_valid, om_w_src[o_safe], np.nan)
                om_rain = np.where(o_valid, om_r_src[o_safe], np.nan)
                om_vis = np.where(o_valid, om_v_src[o_safe], np.nan)
                om_wc_valid = o_valid & om_wc_valid_src[o_safe]
                om_wc_vals = om_wc_vals_src[o_safe]
            else:
                om_temp = np.full(n_grp, np.nan, dtype=np.float32)
                om_precip = np.full(n_grp, np.nan, dtype=np.float32)
                om_wind = np.full(n_grp, np.nan, dtype=np.float32)
                om_rain = np.full(n_grp, np.nan, dtype=np.float32)
                om_vis = np.full(n_grp, np.nan, dtype=np.float32)
                om_wc_valid = np.zeros(n_grp, dtype=bool)
                om_wc_vals = np.zeros(n_grp, dtype=np.int16)
                om_loc_src = None
                o_safe = np.zeros(n_grp, dtype=np.int64)

            use_mun_temp = ~np.isnan(mun_temp)
            use_om_temp = (~use_mun_temp) & (~np.isnan(om_temp))
            temp_arr[row_positions] = np.where(
                use_mun_temp, mun_temp, np.where(use_om_temp, om_temp, np.nan)
            )
            fallback_counts["temperature_c"] += int(use_om_temp.sum())

            use_mun_precip = ~np.isnan(mun_precip)
            use_om_precip = (~use_mun_precip) & (~np.isnan(om_precip))
            precip_arr[row_positions] = np.where(
                use_mun_precip, mun_precip, np.where(use_om_precip, om_precip, np.nan)
            )
            fallback_counts["precipitation_mm"] += int(use_om_precip.sum())

            use_mun_wind = ~np.isnan(mun_wind)
            use_om_wind = (~use_mun_wind) & (~np.isnan(om_wind))
            wind_arr[row_positions] = np.where(
                use_mun_wind, mun_wind, np.where(use_om_wind, om_wind, np.nan)
            )
            fallback_counts["wind_speed_kmh"] += int(use_om_wind.sum())

            rain_arr[row_positions] = om_rain
            vis_arr[row_positions] = om_vis
            if om_wc_valid.any():
                wc_pos = row_positions[om_wc_valid]
                wcode_vals[wc_pos] = om_wc_vals[om_wc_valid]
                wcode_mask[wc_pos] = True

            mun_fields_used = (
                use_mun_temp.astype(np.int8)
                + use_mun_precip.astype(np.int8)
                + use_mun_wind.astype(np.int8)
            )
            mun_count_arr[row_positions] = mun_fields_used

            has_mun_source = mun_fields_used > 0
            has_om_source = (~has_mun_source) & o_valid
            weather_source_codes[row_positions] = np.where(
                has_mun_source, 0, np.where(has_om_source, 1, -1)
            ).astype(np.int8)

            has_any_source = has_mun_source | has_om_source
            if has_any_source.any():
                any_pos = row_positions[has_any_source]
                match_dist_vals[any_pos] = np.where(
                    has_mun_source[has_any_source],
                    mun_dist_min[has_any_source],
                    om_dist_min[has_any_source],
                ).astype(np.int16)
                match_dist_mask[any_pos] = True

            if has_mun_source.any():
                source_loc_arr[row_positions[has_mun_source]] = assigned_station
            if has_om_source.any() and om_loc_src is not None:
                fallback_loc = f"sensor:{sensor_int}"
                raw_om_locs = om_loc_src[o_safe[has_om_source]]
                source_loc_arr[row_positions[has_om_source]] = np.where(
                    pd.notna(raw_om_locs), raw_om_locs, fallback_loc
                )

        wcode_series = pd.Series(pd.array(wcode_vals, dtype="Int16"))
        wcode_series = wcode_series.mask(~wcode_mask, pd.NA).astype("Int16")
        match_dist_series = pd.Series(pd.array(match_dist_vals, dtype="Int16"))
        match_dist_series = match_dist_series.mask(~match_dist_mask, pd.NA).astype("Int16")

        integrated = pd.DataFrame(
            {
                "sensor_id": base["sensor_id"].astype("int32"),
                "hour_utc": base["hour_utc"].astype("datetime64[ns, UTC]"),
                "local_datetime": base["local_datetime"].astype("datetime64[ns, Europe/Madrid]"),
                "intensity_vph": base["intensity_vph"].astype("float32"),
                "occupancy_pct": base["occupancy_pct"].astype("float32"),
                "road_load": base["road_load"].astype("float32"),
                "avg_speed_kmh": base["avg_speed_kmh"].astype("float32"),
                "valid_15min_observations": base["valid_15min_observations"].astype("Int8"),
                "temperature_c": pd.Series(temp_arr, dtype="float32"),
                "precipitation_mm": pd.Series(precip_arr, dtype="float32"),
                "rain_mm": pd.Series(rain_arr, dtype="float32"),
                "visibility_m": pd.Series(vis_arr, dtype="float32"),
                "wind_speed_kmh": pd.Series(wind_arr, dtype="float32"),
                "weather_code": wcode_series,
                "weather_source": pd.Categorical.from_codes(
                    weather_source_codes,
                    categories=["madrid_municipal", "open_meteo"],
                ),
                "source_location_id": pd.Series(source_loc_arr, dtype="string"),
                "weather_match_distance_minutes": match_dist_series,
                "station_distance_km": pd.Series(station_dist_arr, dtype="float32"),
                "municipal_fields_count": pd.Series(mun_count_arr, dtype="Int8"),
            }
        )

        # 5. Informe de calidad y cobertura sobre TODAS las horas elegibles (denominador fijo).
        matched_mask = integrated["weather_source"].notna()
        required_fields = (
            _ALL_WEATHER_FIELDS if has_open_meteo_source else _MUNICIPAL_PRIORITY_FIELDS
        )
        complete_mask = matched_mask.copy()
        for col in required_fields:
            complete_mask = complete_mask & integrated[col].notna()

        matched_count = int(matched_mask.sum())
        complete_count = int(complete_mask.sum())
        coverage_ratio = complete_count / n_rows

        valid_match_dists = integrated["weather_match_distance_minutes"].dropna()
        max_match_dist = int(valid_match_dists.max()) if not valid_match_dists.empty else None
        valid_station_dists = integrated["station_distance_km"].dropna()
        mean_station_dist = (
            float(valid_station_dists.mean()) if not valid_station_dists.empty else None
        )

        report = DatasetQualityReport(
            eligible_traffic_hours=n_rows,
            matched_weather_hours=matched_count,
            complete_weather_hours=complete_count,
            weather_coverage_ratio=coverage_ratio,
            min_weather_coverage_ratio=self._min_coverage_ratio,
            meets_coverage_threshold=coverage_ratio >= self._min_coverage_ratio,
            pre_min_year_rows_excluded=pre_min_year_excluded,
            sensors_without_nearby_station=sorted(set(sensors_without_nearby)),
            open_meteo_fallback_counts=fallback_counts,
            open_meteo_failed_sensors=sorted(set(open_meteo_failed_sensors)),
            null_counts={col: int(integrated[col].isna().sum()) for col in integrated.columns},
            max_match_distance_minutes=max_match_dist,
            mean_station_distance_km=mean_station_dist,
        )

        should_enforce = (
            self._enforce_coverage_threshold
            if enforce_coverage_threshold is None
            else enforce_coverage_threshold
        )
        if should_enforce and not report.meets_coverage_threshold:
            raise CoverageThresholdError(report)

        return integrated, report

    def export_partitioned_parquet(
        self,
        integrated_df: pd.DataFrame,
        output_dir: Path,
    ) -> list[Path]:
        """Exporta el dataset integrado a Parquet particionado por ``year`` y ``month``."""
        return export_partitioned_parquet(integrated_df, output_dir)

    def load_partitioned_parquet(self, input_dir: Path) -> pd.DataFrame:
        """Lee un dataset Parquet particionado restaurando el esquema y dtypes exactos."""
        return load_partitioned_parquet(input_dir)


def export_partitioned_parquet(
    integrated_df: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    """Exporta el dataset integrado a Parquet particionado por ``year`` y ``month``.

    Args:
        integrated_df: DataFrame producido por ``MadridDatasetBuilder.build``.
        output_dir: Directorio destino donde crear particiones ``year=YYYY/month=MM``.

    Returns:
        Lista ordenada de ficheros ``.parquet`` generados.
    """
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if integrated_df.empty:
        return []

    to_write = integrated_df.copy()
    utc_col = pd.to_datetime(to_write["hour_utc"], utc=True).astype("datetime64[ns, UTC]")
    to_write["year"] = utc_col.dt.year.astype("int32")
    to_write["month"] = utc_col.dt.month.astype("int32")

    written_files: list[Path] = []
    for (year_val, month_val), part_df in to_write.groupby(["year", "month"], sort=True):
        part_dir = target_dir / f"year={int(year_val)}" / f"month={int(month_val):02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part_file = part_dir / "part-00000.parquet"
        part_df.drop(columns=["year", "month"]).to_parquet(
            part_file,
            engine="pyarrow",
            index=False,
        )
        written_files.append(part_file)

    return sorted(written_files)


def load_partitioned_parquet(input_dir: Path) -> pd.DataFrame:
    """Lee un dataset Parquet particionado restaurando el esquema y dtypes exactos."""
    source_dir = Path(input_dir)
    parquet_files = sorted(source_dir.rglob("*.parquet"))
    if not parquet_files:
        return _empty_integrated_dataset_df()

    frames = [pd.read_parquet(path, engine="pyarrow") for path in parquet_files]
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.drop(columns=[c for c in ("year", "month") if c in raw.columns])
    raw = raw.sort_values(["sensor_id", "hour_utc"], kind="mergesort").reset_index(drop=True)

    hour_utc = pd.to_datetime(raw["hour_utc"], utc=True).astype("datetime64[ns, UTC]")
    local_dt = hour_utc.dt.tz_convert("Europe/Madrid").astype("datetime64[ns, Europe/Madrid]")

    return pd.DataFrame(
        {
            "sensor_id": raw["sensor_id"].astype("int32"),
            "hour_utc": hour_utc,
            "local_datetime": local_dt,
            "intensity_vph": raw["intensity_vph"].astype("float32"),
            "occupancy_pct": raw["occupancy_pct"].astype("float32"),
            "road_load": raw["road_load"].astype("float32"),
            "avg_speed_kmh": raw["avg_speed_kmh"].astype("float32"),
            "valid_15min_observations": raw["valid_15min_observations"].astype("Int8"),
            "temperature_c": raw["temperature_c"].astype("float32"),
            "precipitation_mm": raw["precipitation_mm"].astype("float32"),
            "rain_mm": raw["rain_mm"].astype("float32"),
            "visibility_m": raw["visibility_m"].astype("float32"),
            "wind_speed_kmh": raw["wind_speed_kmh"].astype("float32"),
            "weather_code": raw["weather_code"].astype("Int16"),
            "weather_source": pd.Categorical(
                raw["weather_source"],
                categories=["madrid_municipal", "open_meteo"],
            ),
            "source_location_id": raw["source_location_id"].astype("string"),
            "weather_match_distance_minutes": raw["weather_match_distance_minutes"].astype(
                "Int16"
            ),
            "station_distance_km": raw["station_distance_km"].astype("float32"),
            "municipal_fields_count": raw["municipal_fields_count"].astype("Int8"),
        }
    )
