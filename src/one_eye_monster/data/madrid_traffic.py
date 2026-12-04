"""Ingesta por bloques, normalización y control de calidad del tráfico de Madrid."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

MADRID_TZ: ZoneInfo = ZoneInfo("Europe/Madrid")

NORMALIZED_TRAFFIC_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "observed_at",
    "intensity_vph",
    "occupancy_pct",
    "road_load",
    "avg_speed_kmh",
    "quality_status",
    "integration_samples",
)

NUMERIC_MEASURE_COLUMNS: tuple[str, ...] = (
    "intensity_vph",
    "occupancy_pct",
    "road_load",
    "avg_speed_kmh",
)

_VALUE_COMPARE_COLUMNS: tuple[str, ...] = (
    "intensity_vph",
    "occupancy_pct",
    "road_load",
    "avg_speed_kmh",
    "integration_samples",
)

_SENSOR_ID_ALIASES: tuple[str, ...] = ("id", "idelem", "sensor_id")
_REQUIRED_CANONICAL_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "fecha",
    "tipo_elem",
    "intensidad",
    "ocupacion",
    "carga",
    "vmed",
    "error",
)


class TrafficDataError(Exception):
    """Error base de ingesta y limpieza de datos de tráfico."""


class TrafficSchemaError(TrafficDataError):
    """Faltan columnas obligatorias o no se pueden identificar sensores M30."""


class ManifestChecksumError(TrafficDataError):
    """La huella SHA-256 de un fichero crudo no coincide con el manifiesto."""


@dataclass
class TrafficLoadStats:
    """Contadores de calidad y cuarentena generados durante la ingesta de tráfico."""

    rows_read: int = 0
    rows_filtered_non_m30: int = 0
    rows_filtered_error: int = 0
    negative_values_converted: int = 0
    exact_duplicates_removed: int = 0
    conflicting_duplicates_quarantined: int = 0
    ambiguous_quarantined_rows: int = 0
    nonexistent_dst_quarantined_rows: int = 0
    quarantined_records: list[dict[str, object]] = field(default_factory=list)


def compute_file_sha256(file_path: Path, *, chunk_bytes: int = 65_536) -> str:
    """Calcula la huella SHA-256 de un archivo leyendo por bloques.

    Args:
        file_path: Ruta al archivo a verificar.
        chunk_bytes: Tamaño del bloque de lectura en bytes.

    Returns:
        Digest hexadecimal SHA-256 de 64 caracteres.
    """
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while block := handle.read(chunk_bytes):
            hasher.update(block)
    return hasher.hexdigest()


def verify_manifest_checksum(file_path: Path, manifest_path: Path) -> str:
    """Comprueba que ``file_path`` coincide con su SHA-256 en ``manifest.csv``.

    Args:
        file_path: Archivo crudo a validar sin modificarlo.
        manifest_path: Ruta a ``data/manifest.csv``.

    Returns:
        Huella SHA-256 verificada.

    Raises:
        ManifestChecksumError: Si falta el manifiesto, no existe entrada para el
            archivo o la huella SHA-256 difiere.
    """
    if not manifest_path.exists():
        raise ManifestChecksumError(f"No existe el manifiesto de datos: {manifest_path}")

    actual_hash = compute_file_sha256(file_path).lower()
    target_names = {file_path.name, file_path.as_posix()}
    try:
        target_names.add(file_path.relative_to(manifest_path.parent).as_posix())
    except ValueError:
        pass

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ManifestChecksumError(f"Manifiesto vacío o sin cabecera: {manifest_path}")
        lowered_fields = {name.strip().lower(): name for name in reader.fieldnames}
        sha_col = lowered_fields.get("sha256") or lowered_fields.get("sha_256")
        file_col = (
            lowered_fields.get("file")
            or lowered_fields.get("filename")
            or lowered_fields.get("path")
            or lowered_fields.get("archivo")
        )
        if sha_col is None or file_col is None:
            raise ManifestChecksumError(
                "El manifiesto debe contener columnas de archivo y sha256."
            )

        for row in reader:
            entry_file = (row.get(file_col) or "").strip()
            entry_name = Path(entry_file).name
            if entry_file in target_names or entry_name == file_path.name:
                expected_hash = (row.get(sha_col) or "").strip().lower()
                if expected_hash != actual_hash:
                    raise ManifestChecksumError(
                        f"SHA-256 no coincide para {file_path.name}: "
                        f"esperado={expected_hash}, real={actual_hash}."
                    )
                return actual_hash

    raise ManifestChecksumError(
        f"El archivo {file_path.name} no está registrado en {manifest_path}."
    )


def _normalize_column_name(name: str) -> str:
    """Limpia espacios, BOM y mayúsculas de un nombre de columna."""
    return name.lstrip("\ufeff").strip().lower()


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    """Convierte una serie potencialmente con coma decimal española a numérico."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def _empty_normalized_traffic_df() -> pd.DataFrame:
    """Devuelve un DataFrame vacío con el esquema exacto de tráfico normalizado."""
    return pd.DataFrame(
        {
            "sensor_id": pd.Series(dtype="int32"),
            "observed_at": pd.Series(dtype="datetime64[ns, Europe/Madrid]"),
            "intensity_vph": pd.Series(dtype="float32"),
            "occupancy_pct": pd.Series(dtype="float32"),
            "road_load": pd.Series(dtype="float32"),
            "avg_speed_kmh": pd.Series(dtype="float32"),
            "quality_status": pd.Categorical([], categories=["N"]),
            "integration_samples": pd.Series(dtype="Int16"),
        }
    )


def _is_nonexistent_madrid_local(naive_dt: datetime) -> bool:
    """Indica si un ``datetime`` naive no existe en ``Europe/Madrid`` (salto primavera)."""
    aware = naive_dt.replace(tzinfo=MADRID_TZ, fold=0)
    roundtrip = aware.astimezone(timezone.utc).astimezone(MADRID_TZ)
    return roundtrip.replace(tzinfo=None) != naive_dt


def _is_ambiguous_madrid_local(naive_dt: datetime) -> bool:
    """Indica si un ``datetime`` naive es ambiguo en ``Europe/Madrid`` (cambio otoño)."""
    if _is_nonexistent_madrid_local(naive_dt):
        return False
    offset_0 = naive_dt.replace(tzinfo=MADRID_TZ, fold=0).utcoffset()
    offset_1 = naive_dt.replace(tzinfo=MADRID_TZ, fold=1).utcoffset()
    return offset_0 != offset_1


def _has_explicit_timezone_offset(raw_strings: pd.Series) -> bool:
    """Comprueba si una serie no vacía de fechas incluye desplazamiento horario explícito."""
    sample = raw_strings.dropna().astype("string").str.strip()
    if sample.empty:
        return False
    return bool(sample.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all())


def _localize_madrid_timestamps(
    df: pd.DataFrame,
    stats: TrafficLoadStats,
) -> pd.DataFrame:
    """Localiza ``_raw_fecha`` a ``Europe/Madrid`` gestionando saltos y ambigüedades DST.

    Reglas aplicadas (Spec 002 §4.1):
    - Las horas locales inexistentes (primavera) se ponen en cuarentena.
    - Las horas ambiguas (otoño) asignan ``fold=0`` en la primera pasada y ``fold=1``
      tras el único retroceso coherente (``t_i <= t_{i-1}``) por ``(sensor_id, fecha)``.
    - Si falta el retroceso, hay más de un retroceso o la franja aparece fragmentada
      tras marcas ``>= 03:00``, la franja ambigua de ese sensor se pone en cuarentena.
    """
    if df.empty:
        return _empty_normalized_traffic_df()

    raw_series = df["_raw_fecha"]
    if _has_explicit_timezone_offset(raw_series):
        parsed_utc = pd.to_datetime(raw_series, utc=True, format="mixed", errors="coerce")
        valid_mask = parsed_utc.notna()
        out = df.loc[valid_mask].copy()
        out["observed_at"] = (
            parsed_utc.loc[valid_mask]
            .dt.tz_convert("Europe/Madrid")
            .astype("datetime64[ns, Europe/Madrid]")
        )
        return out.drop(columns=["_raw_fecha"])

    naive_series = pd.to_datetime(raw_series, format="mixed", errors="coerce")
    valid_parse_mask = naive_series.notna()
    working = df.loc[valid_parse_mask].copy().reset_index(drop=True)
    naive_series = naive_series.loc[valid_parse_mask].reset_index(drop=True)

    if working.empty:
        return _empty_normalized_traffic_df()

    # Clasificación sobre instantes únicos para mantener O(instantes únicos).
    unique_py_dts = [ts.to_pydatetime() for ts in pd.Series(naive_series.unique())]
    nonexistent_set = {dt for dt in unique_py_dts if _is_nonexistent_madrid_local(dt)}
    ambiguous_set = {dt for dt in unique_py_dts if _is_ambiguous_madrid_local(dt)}

    py_dts = [ts.to_pydatetime() for ts in naive_series]
    keep_mask = np.ones(len(working), dtype=bool)
    localized_utc: list[datetime | None] = [None] * len(working)

    # 1. Marcar horas inexistentes y localizar las inequívocas.
    ambiguous_indices_by_key: dict[tuple[int, object], list[int]] = {}
    sensor_ids = working["sensor_id"].to_numpy()

    for idx, dt in enumerate(py_dts):
        if dt in nonexistent_set:
            keep_mask[idx] = False
            stats.nonexistent_dst_quarantined_rows += 1
            stats.quarantined_records.append(
                {
                    "reason": "nonexistent_dst_hour",
                    "sensor_id": int(sensor_ids[idx]),
                    "raw_timestamp": dt.isoformat(),
                }
            )
        elif dt in ambiguous_set:
            key = (int(sensor_ids[idx]), dt.date())
            ambiguous_indices_by_key.setdefault(key, []).append(idx)
        else:
            localized_utc[idx] = dt.replace(tzinfo=MADRID_TZ, fold=0).astimezone(timezone.utc)

    # 2. Resolver franjas ambiguas por (sensor_id, día) según orden de aparición.
    for (sensor_id, local_day), indices in ambiguous_indices_by_key.items():
        first_idx = indices[0]
        last_idx = indices[-1]

        # Comprobar si alguna marca >= 03:00 del mismo sensor y día rompe la franja.
        interleaved_after_three = False
        for mid_idx in range(first_idx + 1, last_idx):
            if int(sensor_ids[mid_idx]) != sensor_id:
                continue
            mid_dt = py_dts[mid_idx]
            if mid_dt.date() == local_day and mid_dt not in ambiguous_set and mid_dt.hour >= 3:
                interleaved_after_three = True
                break

        ambiguous_dts = [py_dts[i] for i in indices]
        rollback_positions = [
            pos
            for pos in range(1, len(ambiguous_dts))
            if ambiguous_dts[pos] <= ambiguous_dts[pos - 1]
        ]

        if interleaved_after_three or len(rollback_positions) != 1:
            for idx in indices:
                keep_mask[idx] = False
            stats.ambiguous_quarantined_rows += len(indices)
            stats.quarantined_records.append(
                {
                    "reason": "incoherent_ambiguous_dst_sequence",
                    "sensor_id": sensor_id,
                    "date": str(local_day),
                    "row_count": len(indices),
                }
            )
            continue

        split_pos = rollback_positions[0]
        for pos, idx in enumerate(indices):
            fold = 0 if pos < split_pos else 1
            localized_utc[idx] = (
                py_dts[idx].replace(tzinfo=MADRID_TZ, fold=fold).astimezone(timezone.utc)
            )

    kept_positions = np.flatnonzero(keep_mask)
    if len(kept_positions) == 0:
        return _empty_normalized_traffic_df()

    result = working.iloc[kept_positions].copy().reset_index(drop=True)
    utc_values = [localized_utc[int(i)] for i in kept_positions]
    result["observed_at"] = (
        pd.Series(pd.to_datetime(utc_values, utc=True))
        .dt.tz_convert("Europe/Madrid")
        .astype("datetime64[ns, Europe/Madrid]")
    )
    return result.drop(columns=["_raw_fecha"])


def resolve_traffic_duplicates(
    df: pd.DataFrame,
    stats: TrafficLoadStats | None = None,
) -> pd.DataFrame:
    """Elimina duplicados exactos y pone en cuarentena duplicados conflictivos.

    Clave lógica: ``(sensor_id, instante_utc)``.

    Args:
        df: DataFrame de tráfico normalizado de 15 minutos.
        stats: Acumulador opcional de métricas de calidad.

    Returns:
        DataFrame sin claves ``(sensor_id, instante_utc)`` duplicadas.
    """
    if df.empty:
        return _empty_normalized_traffic_df()

    active_stats = TrafficLoadStats() if stats is None else stats
    working = df.copy().reset_index(drop=True)
    working["_observed_at_utc"] = working["observed_at"].dt.tz_convert("UTC")

    dup_mask = working.duplicated(subset=["sensor_id", "_observed_at_utc"], keep=False)
    if not dup_mask.any():
        return working.drop(columns=["_observed_at_utc"])

    keep_indices: list[int] = list(working.index[~dup_mask])
    duplicated_df = working.loc[dup_mask]

    for (sensor_id, ts_utc), group in duplicated_df.groupby(
        ["sensor_id", "_observed_at_utc"], sort=False
    ):
        compare_frame = group.loc[:, list(_VALUE_COMPARE_COLUMNS)]
        # Compara la primera fila con todas las demás tratando NaN == NaN como iguales.
        first_row = compare_frame.iloc[0]
        is_exact = True
        for row_pos in range(1, len(compare_frame)):
            row = compare_frame.iloc[row_pos]
            for col in _VALUE_COMPARE_COLUMNS:
                left = first_row[col]
                right = row[col]
                both_na = bool(pd.isna(left)) and bool(pd.isna(right))
                if not both_na and left != right:
                    is_exact = False
                    break
            if not is_exact:
                break

        if is_exact:
            keep_indices.append(int(group.index[0]))
            active_stats.exact_duplicates_removed += len(group) - 1
        else:
            active_stats.conflicting_duplicates_quarantined += len(group)
            active_stats.quarantined_records.append(
                {
                    "reason": "conflicting_duplicate",
                    "sensor_id": int(sensor_id),
                    "observed_at_utc": ts_utc.isoformat(),
                    "row_count": len(group),
                }
            )

    keep_indices.sort()
    cleaned = working.iloc[keep_indices].drop(columns=["_observed_at_utc"]).reset_index(drop=True)
    return _enforce_normalized_dtypes(cleaned)


def _enforce_normalized_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Asegura el orden de columnas y dtypes exactos de tráfico normalizado (Spec 002 §3.2)."""
    if df.empty:
        return _empty_normalized_traffic_df()

    out = pd.DataFrame(
        {
            "sensor_id": df["sensor_id"].astype("int32"),
            "observed_at": df["observed_at"].astype("datetime64[ns, Europe/Madrid]"),
            "intensity_vph": df["intensity_vph"].astype("float32"),
            "occupancy_pct": df["occupancy_pct"].astype("float32"),
            "road_load": df["road_load"].astype("float32"),
            "avg_speed_kmh": df["avg_speed_kmh"].astype("float32"),
            "quality_status": pd.Categorical(
                ["N"] * len(df),
                categories=["N"],
            ),
            "integration_samples": df["integration_samples"].astype("Int16"),
        }
    )
    return out


class MadridSchemaNormalizer:
    """Normaliza variantes históricas de columnas y aplica el filtro temprano de calidad."""

    def normalize_raw_chunk(
        self,
        raw_df: pd.DataFrame,
        stats: TrafficLoadStats | None = None,
    ) -> pd.DataFrame:
        """Unifica columnas, filtra ``M30`` + ``error == 'N'`` y convierte negativos a ``NaN``.

        Conserva la columna temporal sin localizar en ``_raw_fecha`` para que el
        cargador pueda resolver la secuencia DST sin cortes entre bloques.

        Args:
            raw_df: Bloque crudo leído de un CSV del Ayuntamiento de Madrid.
            stats: Estadísticas acumuladas opcionales.

        Returns:
            DataFrame filtrado y tipado listo para localización DST.

        Raises:
            TrafficSchemaError: Si faltan columnas obligatorias o ``tipo_elem``.
        """
        active_stats = TrafficLoadStats() if stats is None else stats
        active_stats.rows_read += len(raw_df)

        renamed = {_normalize_column_name(col): col for col in raw_df.columns}
        sensor_source = next((renamed[alias] for alias in _SENSOR_ID_ALIASES if alias in renamed), None)
        if sensor_source is None:
            raise TrafficSchemaError(
                "No se encontró ninguna columna de identificador de sensor (id / idelem)."
            )

        rename_map: dict[str, str] = {sensor_source: "sensor_id"}
        for canonical in _REQUIRED_CANONICAL_COLUMNS:
            if canonical == "sensor_id":
                continue
            if canonical not in renamed:
                raise TrafficSchemaError(
                    f"Columna obligatoria ausente en el fichero de tráfico: '{canonical}'."
                )
            rename_map[renamed[canonical]] = canonical

        if "periodo_integracion" in renamed:
            rename_map[renamed["periodo_integracion"]] = "periodo_integracion"

        working = raw_df.rename(columns=rename_map)

        # Filtro temprano: solo M30 y error == 'N'.
        tipo_clean = working["tipo_elem"].astype("string").str.strip().str.upper()
        m30_mask = tipo_clean == "M30"
        active_stats.rows_filtered_non_m30 += int((~m30_mask).sum())
        working = working.loc[m30_mask]

        if working.empty:
            return pd.DataFrame(
                columns=[
                    "sensor_id",
                    "_raw_fecha",
                    "intensity_vph",
                    "occupancy_pct",
                    "road_load",
                    "avg_speed_kmh",
                    "integration_samples",
                ]
            )

        error_clean = working["error"].astype("string").str.strip().str.upper()
        valid_error_mask = error_clean == "N"
        active_stats.rows_filtered_error += int((~valid_error_mask).sum())
        working = working.loc[valid_error_mask].copy()

        if working.empty:
            return pd.DataFrame(
                columns=[
                    "sensor_id",
                    "_raw_fecha",
                    "intensity_vph",
                    "occupancy_pct",
                    "road_load",
                    "avg_speed_kmh",
                    "integration_samples",
                ]
            )

        sensor_ids = pd.to_numeric(working["sensor_id"], errors="coerce")
        valid_sensor_mask = sensor_ids.notna()
        working = working.loc[valid_sensor_mask].copy()
        sensor_ids = sensor_ids.loc[valid_sensor_mask].astype("int32")

        measures: dict[str, pd.Series] = {}
        source_to_target = (
            ("intensidad", "intensity_vph"),
            ("ocupacion", "occupancy_pct"),
            ("carga", "road_load"),
            ("vmed", "avg_speed_kmh"),
        )
        for src_col, dst_col in source_to_target:
            values = _parse_numeric_series(working[src_col]).astype("float32")
            neg_mask = values < 0
            neg_count = int(neg_mask.sum())
            if neg_count > 0:
                active_stats.negative_values_converted += neg_count
                values = values.mask(neg_mask, np.nan)
            measures[dst_col] = values

        if "periodo_integracion" in working.columns:
            samples = _parse_numeric_series(working["periodo_integracion"])
            samples = samples.mask(samples < 0, np.nan).round().astype("Int16")
        else:
            samples = pd.Series(pd.NA, index=working.index, dtype="Int16")

        return pd.DataFrame(
            {
                "sensor_id": sensor_ids.to_numpy(dtype="int32"),
                "_raw_fecha": working["fecha"].astype("string").str.strip().to_numpy(),
                "intensity_vph": measures["intensity_vph"].to_numpy(dtype="float32"),
                "occupancy_pct": measures["occupancy_pct"].to_numpy(dtype="float32"),
                "road_load": measures["road_load"].to_numpy(dtype="float32"),
                "avg_speed_kmh": measures["avg_speed_kmh"].to_numpy(dtype="float32"),
                "integration_samples": samples.to_numpy(),
            }
        )

    def normalize(
        self,
        raw_df: pd.DataFrame,
        stats: TrafficLoadStats | None = None,
    ) -> pd.DataFrame:
        """Normaliza un DataFrame completo incluyendo localización DST y deduplicación."""
        active_stats = TrafficLoadStats() if stats is None else stats
        staged = self.normalize_raw_chunk(raw_df, stats=active_stats)
        if staged.empty:
            return _empty_normalized_traffic_df()
        localized = _localize_madrid_timestamps(staged, stats=active_stats)
        return resolve_traffic_duplicates(localized, stats=active_stats)


def _detect_csv_separator(file_path: Path, encoding: str) -> str:
    """Detecta si el CSV usa punto y coma o coma a partir de la primera línea."""
    with file_path.open("r", encoding=encoding) as handle:
        header = handle.readline()
    return ";" if header.count(";") >= header.count(",") else ","


class MadridTrafficLoader:
    """Cargador de históricos de tráfico de Madrid con lectura por bloques (*chunks*)."""

    def __init__(
        self,
        *,
        normalizer: MadridSchemaNormalizer | None = None,
        chunksize: int = 100_000,
        sep: str | None = None,
        encoding: str = "utf-8",
    ) -> None:
        """Inicializa el cargador de tráfico de Madrid.

        Args:
            normalizer: Normalizador de esquema; si es ``None`` crea uno por defecto.
            chunksize: Número de filas crudas por bloque de lectura.
            sep: Separador CSV explícito; si es ``None`` se detecta automáticamente.
            encoding: Codificación de lectura de los archivos CSV.
        """
        if chunksize <= 0:
            raise ValueError("chunksize debe ser un entero positivo.")
        self._normalizer: MadridSchemaNormalizer = (
            MadridSchemaNormalizer() if normalizer is None else normalizer
        )
        self._chunksize: int = chunksize
        self._sep: str | None = sep
        self._encoding: str = encoding
        self.last_stats: TrafficLoadStats = TrafficLoadStats()

    def iter_normalized_chunks(
        self,
        file_path: Path,
        *,
        manifest_path: Path | None = None,
        chunksize: int | None = None,
    ) -> Iterator[pd.DataFrame]:
        """Lee un archivo mensual por chunks filtrando temprano y preservando bordes DST.

        Las filas cuya marca local pertenece a la hora ambigua de cambio de otoño se
        acumulan en un búfer reducido hasta el final del fichero para que el corte
        de bloques nunca fragmente la secuencia ``fold=0`` / ``fold=1``.

        Args:
            file_path: Ruta al CSV crudo de tráfico (solo lectura).
            manifest_path: Ruta opcional a ``data/manifest.csv`` para verificar SHA-256.
            chunksize: Tamaño de chunk opcional que sobrescribe el valor por defecto.

        Yields:
            DataFrames normalizados (15 min) listos para agregación horaria.
        """
        active_chunksize = self._chunksize if chunksize is None else chunksize
        if active_chunksize <= 0:
            raise ValueError("chunksize debe ser un entero positivo.")

        if manifest_path is not None:
            verify_manifest_checksum(file_path, manifest_path)

        separator = (
            _detect_csv_separator(file_path, self._encoding)
            if self._sep is None
            else self._sep
        )

        stats = TrafficLoadStats()
        self.last_stats = stats

        # Búfer reducido solo para días con cambio DST de otoño, evitando partir
        # secuencias ambiguas entre chunks.
        dst_day_buffers: list[pd.DataFrame] = []

        reader = pd.read_csv(
            file_path,
            sep=separator,
            chunksize=active_chunksize,
            dtype=str,
            encoding=self._encoding,
        )

        for raw_chunk in reader:
            staged = self._normalizer.normalize_raw_chunk(raw_chunk, stats=stats)
            if staged.empty:
                continue

            if _has_explicit_timezone_offset(staged["_raw_fecha"]):
                localized = _localize_madrid_timestamps(staged, stats=stats)
                if not localized.empty:
                    yield _enforce_normalized_dtypes(localized)
                continue

            parsed_naive = pd.to_datetime(staged["_raw_fecha"], format="mixed", errors="coerce")
            unique_dts = [ts.to_pydatetime() for ts in pd.Series(parsed_naive.dropna().unique())]
            ambiguous_dates = {
                dt.date() for dt in unique_dts if _is_ambiguous_madrid_local(dt)
            }

            if ambiguous_dates:
                row_dates = parsed_naive.dt.date
                is_dst_day = row_dates.isin(ambiguous_dates)
                if is_dst_day.any():
                    dst_day_buffers.append(staged.loc[is_dst_day].copy())
                regular = staged.loc[~is_dst_day].copy()
            else:
                regular = staged

            if not regular.empty:
                localized_regular = _localize_madrid_timestamps(regular, stats=stats)
                if not localized_regular.empty:
                    yield _enforce_normalized_dtypes(localized_regular)

        if dst_day_buffers:
            combined_dst = pd.concat(dst_day_buffers, ignore_index=True)
            localized_dst = _localize_madrid_timestamps(combined_dst, stats=stats)
            if not localized_dst.empty:
                yield _enforce_normalized_dtypes(localized_dst)

    def load_file(
        self,
        file_path: Path,
        *,
        manifest_path: Path | None = None,
        chunksize: int | None = None,
    ) -> pd.DataFrame:
        """Carga, normaliza y deduplica un archivo de tráfico leyendo por bloques.

        Args:
            file_path: Ruta al CSV crudo de tráfico.
            manifest_path: Ruta opcional al manifiesto SHA-256.
            chunksize: Tamaño de chunk opcional.

        Returns:
            DataFrame normalizado de 15 minutos con esquema y dtypes validados.
        """
        chunks = list(
            self.iter_normalized_chunks(
                file_path,
                manifest_path=manifest_path,
                chunksize=chunksize,
            )
        )
        if not chunks:
            return _empty_normalized_traffic_df()

        combined = pd.concat(chunks, ignore_index=True)
        return resolve_traffic_duplicates(combined, stats=self.last_stats)
