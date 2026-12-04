"""Agregación horaria de mediciones de tráfico de 15 minutos en UTC y Europe/Madrid."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import pandas as pd

from one_eye_monster.data.madrid_traffic import (
    NUMERIC_MEASURE_COLUMNS,
    TrafficLoadStats,
    resolve_traffic_duplicates,
)

HOURLY_TRAFFIC_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "hour_utc",
    "local_datetime",
    "intensity_vph",
    "occupancy_pct",
    "road_load",
    "avg_speed_kmh",
    "valid_15min_observations",
)


@dataclass
class AggregationReport:
    """Resumen de calidad y cobertura de la agregación horaria."""

    input_15min_rows: int = 0
    deduplicated_15min_rows: int = 0
    exact_duplicates_removed: int = 0
    conflicting_duplicates_quarantined: int = 0
    total_hours_before_threshold: int = 0
    eligible_hours: int = 0
    dropped_below_min_observations: int = 0
    quarantined_records: list[dict[str, object]] = field(default_factory=list)


def _empty_hourly_traffic_df() -> pd.DataFrame:
    """Devuelve un DataFrame horario vacío con los dtypes exactos del Spec 002."""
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
        }
    )


class HourlyTrafficAggregator:
    """Agrega medidas de tráfico de 15 minutos a resolución horaria por sensor.

    Convención temporal (Spec 002 §4.1): cada marca ``t`` indica el **fin** del
    periodo de 15 minutos, por lo que pertenece a la hora ``floor(t_utc - 1s)``.
    Todas las magnitudes (incluida ``intensity_vph``) se agregan mediante media
    aritmética sobre los valores no nulos de cada columna.
    """

    def __init__(self, *, min_valid_15min_observations: int = 1) -> None:
        """Inicializa el agregador horario.

        Args:
            min_valid_15min_observations: Mínimo de cuartos de hora válidos (1 a 4)
                requeridos para que una hora sea elegible.

        Raises:
            ValueError: Si ``min_valid_15min_observations`` está fuera de ``[1, 4]``.
        """
        if not 1 <= min_valid_15min_observations <= 4:
            raise ValueError("min_valid_15min_observations debe estar entre 1 y 4.")
        self._min_valid_obs: int = min_valid_15min_observations
        self.last_report: AggregationReport = AggregationReport()

    @property
    def min_valid_15min_observations(self) -> int:
        """Umbral mínimo de observaciones de 15 minutos válidas por hora."""
        return self._min_valid_obs

    def aggregate(self, traffic_15min_df: pd.DataFrame) -> pd.DataFrame:
        """Agrega un DataFrame normalizado de 15 minutos a horas UTC.

        Args:
            traffic_15min_df: DataFrame producido por ``MadridTrafficLoader``.

        Returns:
            DataFrame horario ordenado por ``(sensor_id, hour_utc)`` cumpliendo
            el esquema de ``PLAN.md`` §4.3 y ``Spec 002`` §3.2.
        """
        report = AggregationReport(input_15min_rows=len(traffic_15min_df))
        self.last_report = report

        if traffic_15min_df.empty:
            return _empty_hourly_traffic_df()

        dup_stats = TrafficLoadStats()
        deduped = resolve_traffic_duplicates(traffic_15min_df, stats=dup_stats)
        report.deduplicated_15min_rows = len(deduped)
        report.exact_duplicates_removed = dup_stats.exact_duplicates_removed
        report.conflicting_duplicates_quarantined = dup_stats.conflicting_duplicates_quarantined
        report.quarantined_records.extend(dup_stats.quarantined_records)

        if deduped.empty:
            return _empty_hourly_traffic_df()

        observed_utc = deduped["observed_at"].dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
        hour_utc = (observed_utc - pd.Timedelta(seconds=1)).dt.floor("h")

        working = deduped.loc[:, ["sensor_id", *NUMERIC_MEASURE_COLUMNS]].copy()
        working["hour_utc"] = hour_utc

        grouped = working.groupby(["sensor_id", "hour_utc"], sort=True, as_index=False).agg(
            intensity_vph=("intensity_vph", "mean"),
            occupancy_pct=("occupancy_pct", "mean"),
            road_load=("road_load", "mean"),
            avg_speed_kmh=("avg_speed_kmh", "mean"),
            valid_15min_observations=("hour_utc", "size"),
        )

        report.total_hours_before_threshold = len(grouped)
        eligible = grouped.loc[
            grouped["valid_15min_observations"] >= self._min_valid_obs
        ].copy()
        report.eligible_hours = len(eligible)
        report.dropped_below_min_observations = (
            report.total_hours_before_threshold - report.eligible_hours
        )

        if eligible.empty:
            return _empty_hourly_traffic_df()

        eligible = eligible.sort_values(["sensor_id", "hour_utc"], kind="mergesort").reset_index(
            drop=True
        )
        hour_utc_col = eligible["hour_utc"].astype("datetime64[ns, UTC]")
        local_dt_col = hour_utc_col.dt.tz_convert("Europe/Madrid").astype(
            "datetime64[ns, Europe/Madrid]"
        )

        return pd.DataFrame(
            {
                "sensor_id": eligible["sensor_id"].astype("int32"),
                "hour_utc": hour_utc_col,
                "local_datetime": local_dt_col,
                "intensity_vph": eligible["intensity_vph"].astype("float32"),
                "occupancy_pct": eligible["occupancy_pct"].astype("float32"),
                "road_load": eligible["road_load"].astype("float32"),
                "avg_speed_kmh": eligible["avg_speed_kmh"].astype("float32"),
                "valid_15min_observations": eligible["valid_15min_observations"].astype("Int8"),
            }
        )

    def aggregate_chunks(self, chunks: Iterable[pd.DataFrame]) -> pd.DataFrame:
        """Agrega un flujo de chunks normalizados preservando exactamente los bordes horarios.

        Garantiza que dividir un fichero en bloques de cualquier tamaño (incluso
        partiendo una hora por la mitad) produce el mismo agregado horario y la misma
        detección de duplicados que procesarlo de golpe.

        Args:
            chunks: Iterable de DataFrames de 15 minutos normalizados (ya filtrados a M30).

        Returns:
            DataFrame horario agregado.
        """
        non_empty = [chunk for chunk in chunks if not chunk.empty]
        if not non_empty:
            self.last_report = AggregationReport()
            return _empty_hourly_traffic_df()
        combined = pd.concat(non_empty, ignore_index=True)
        return self.aggregate(combined)
