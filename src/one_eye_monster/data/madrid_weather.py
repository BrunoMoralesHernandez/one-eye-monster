"""Carga de estaciones y observaciones meteorológicas municipales de Madrid."""

from __future__ import annotations

import math
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from one_eye_monster.data.madrid_traffic import (
    TrafficSchemaError,
    verify_manifest_checksum,
)

MADRID_TZ: ZoneInfo = ZoneInfo("Europe/Madrid")
EARTH_RADIUS_KM: float = 6371.0088
DEFAULT_MAX_STATION_DISTANCE_KM: float = 15.0
MIN_MUNICIPAL_WEATHER_YEAR: int = 2019

STATION_CATALOG_COLUMNS: tuple[str, ...] = (
    "station_id",
    "station_name",
    "latitude",
    "longitude",
    "utm_x",
    "utm_y",
)

MUNICIPAL_WEATHER_COLUMNS: tuple[str, ...] = (
    "source_location_id",
    "observed_at_utc",
    "temperature_c",
    "precipitation_mm",
    "wind_speed_kmh",
)

# Códigos oficiales de magnitud meteorológica del Ayuntamiento de Madrid:
# 81: Velocidad del viento (m/s -> se convierte a km/h multiplicando por 3.6)
# 83: Temperatura (°C)
# 89: Precipitación (mm / l/m²)
_MADRID_MAGNITUDE_MAP: dict[int, tuple[str, float]] = {
    81: ("wind_speed_kmh", 3.6),
    83: ("temperature_c", 1.0),
    89: ("precipitation_mm", 1.0),
}

_STATION_ID_ALIASES: tuple[str, ...] = (
    "codigo_corto",
    "estacion_id",
    "station_id",
    "codigo",
    "estacion",
    "id",
)
_STATION_NAME_ALIASES: tuple[str, ...] = ("estacion", "nombre", "station_name", "name")
_LAT_ALIASES: tuple[str, ...] = ("latitud", "latitude", "lat")
_LON_ALIASES: tuple[str, ...] = ("longitud", "longitude", "lon", "lng")
_UTM_X_ALIASES: tuple[str, ...] = ("coordenada_x_etrs89", "utm_x", "x")
_UTM_Y_ALIASES: tuple[str, ...] = ("coordenada_y_etrs89", "utm_y", "y")


def _clean_col(name: str) -> str:
    """Normaliza un nombre de columna eliminando BOM, tildes, espacios y mayúsculas."""
    stripped = name.lstrip("\ufeff").strip()
    ascii_folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", stripped) if not unicodedata.combining(ch)
    )
    return ascii_folded.lower()


def _parse_float(series: pd.Series) -> pd.Series:
    """Convierte valores con posible coma decimal española a ``float64``."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    cleaned = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _detect_separator(file_path: Path, encoding: str) -> str:
    """Detecta separador ``;`` o ``,`` desde la cabecera del CSV."""
    with file_path.open("r", encoding=encoding) as handle:
        header = handle.readline()
    return ";" if header.count(";") >= header.count(",") else ","


def _empty_station_catalog_df() -> pd.DataFrame:
    """Devuelve un catálogo de estaciones vacío con el esquema estándar."""
    return pd.DataFrame(
        {
            "station_id": pd.Series(dtype="string"),
            "station_name": pd.Series(dtype="string"),
            "latitude": pd.Series(dtype="float64"),
            "longitude": pd.Series(dtype="float64"),
            "utm_x": pd.Series(dtype="float64"),
            "utm_y": pd.Series(dtype="float64"),
        }
    )


def _empty_municipal_weather_df() -> pd.DataFrame:
    """Devuelve un DataFrame meteorológico municipal vacío con dtypes exactos."""
    return pd.DataFrame(
        {
            "source_location_id": pd.Series(dtype="string"),
            "observed_at_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "temperature_c": pd.Series(dtype="float32"),
            "precipitation_mm": pd.Series(dtype="float32"),
            "wind_speed_kmh": pd.Series(dtype="float32"),
        }
    )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula la distancia geodésica en kilómetros usando la fórmula de Haversine.

    Args:
        lat1: Latitud del primer punto en grados decimales.
        lon1: Longitud del primer punto en grados decimales.
        lat2: Latitud del segundo punto en grados decimales.
        lon2: Longitud del segundo punto en grados decimales.

    Returns:
        Distancia en kilómetros.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


class MadridWeatherStationCatalog:
    """Carga y normaliza el catálogo de estaciones meteorológicas del Ayuntamiento."""

    def __init__(self, *, sep: str | None = None, encoding: str = "utf-8") -> None:
        """Inicializa el cargador del catálogo de estaciones.

        Args:
            sep: Separador CSV explícito; si es ``None`` se detecta automáticamente.
            encoding: Codificación de lectura del archivo CSV.
        """
        self._sep: str | None = sep
        self._encoding: str = encoding

    def normalize(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Normaliza el catálogo municipal de estaciones descartando ubicaciones sin coordenadas.

        Args:
            raw_df: DataFrame crudo del catálogo de estaciones.

        Returns:
            DataFrame con columnas ``station_id``, ``station_name``, ``latitude``,
            ``longitude``, ``utm_x``, ``utm_y``.

        Raises:
            TrafficSchemaError: Si falta la columna identificadora de estación.
        """
        col_map = {_clean_col(col): col for col in raw_df.columns}
        id_col = next((col_map[a] for a in _STATION_ID_ALIASES if a in col_map), None)
        if id_col is None:
            raise TrafficSchemaError(
                "El catálogo de estaciones debe contener identificador "
                "(codigo_corto / station_id / codigo)."
            )

        if raw_df.empty:
            return _empty_station_catalog_df()

        name_col = next(
            (col_map[a] for a in _STATION_NAME_ALIASES if a in col_map and col_map[a] != id_col),
            id_col,
        )

        def _opt_coord(aliases: tuple[str, ...]) -> pd.Series:
            found = next((col_map[a] for a in aliases if a in col_map), None)
            if found is None:
                return pd.Series(float("nan"), index=raw_df.index, dtype="float64")
            return _parse_float(raw_df[found])

        station_ids = raw_df[id_col].astype("string").str.strip()
        station_names = raw_df[name_col].astype("string").str.strip().fillna(station_ids)
        lat = _opt_coord(_LAT_ALIASES)
        lon = _opt_coord(_LON_ALIASES)
        utm_x = _opt_coord(_UTM_X_ALIASES)
        utm_y = _opt_coord(_UTM_Y_ALIASES)

        has_latlon = lat.notna() & lon.notna()
        has_utm = utm_x.notna() & utm_y.notna()
        valid_mask = station_ids.notna() & (station_ids != "") & (has_latlon | has_utm)

        if not valid_mask.any():
            return _empty_station_catalog_df()

        out = pd.DataFrame(
            {
                "station_id": station_ids.loc[valid_mask].astype("string").to_numpy(),
                "station_name": station_names.loc[valid_mask].astype("string").to_numpy(),
                "latitude": lat.loc[valid_mask].to_numpy(dtype="float64"),
                "longitude": lon.loc[valid_mask].to_numpy(dtype="float64"),
                "utm_x": utm_x.loc[valid_mask].to_numpy(dtype="float64"),
                "utm_y": utm_y.loc[valid_mask].to_numpy(dtype="float64"),
            }
        )
        out["station_id"] = out["station_id"].astype("string")
        out["station_name"] = out["station_name"].astype("string")
        return (
            out.drop_duplicates(subset=["station_id"], keep="first")
            .sort_values("station_id", kind="mergesort")
            .reset_index(drop=True)
        )

    def load_file(
        self,
        file_path: Path,
        *,
        manifest_path: Path | None = None,
    ) -> pd.DataFrame:
        """Lee y normaliza el catálogo de estaciones desde disco.

        Args:
            file_path: Ruta al CSV de estaciones municipales.
            manifest_path: Ruta opcional a ``data/manifest.csv`` para validar SHA-256.

        Returns:
            DataFrame normalizado de estaciones meteorológicas.
        """
        if manifest_path is not None:
            verify_manifest_checksum(file_path, manifest_path)
        separator = (
            _detect_separator(file_path, self._encoding) if self._sep is None else self._sep
        )
        raw_df = pd.read_csv(file_path, sep=separator, dtype=str, encoding=self._encoding)
        return self.normalize(raw_df)


class NearestWeatherStationResolver:
    """Asocia cada sensor M30 a su estación meteorológica municipal más cercana."""

    def __init__(
        self,
        *,
        max_station_distance_km: float = DEFAULT_MAX_STATION_DISTANCE_KM,
    ) -> None:
        """Inicializa el resolutor geográfico con límite máximo de distancia.

        Args:
            max_station_distance_km: Distancia máxima permitida en kilómetros
                (por defecto 15 km según Spec 002 §4.2).

        Raises:
            ValueError: Si ``max_station_distance_km`` no es positivo.
        """
        if max_station_distance_km <= 0.0:
            raise ValueError("max_station_distance_km debe ser mayor que 0.")
        self._max_distance_km: float = float(max_station_distance_km)

    @property
    def max_station_distance_km(self) -> float:
        """Distancia máxima en kilómetros para aceptar el cruce municipal."""
        return self._max_distance_km

    def resolve(
        self,
        sensors_df: pd.DataFrame,
        stations_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Asigna la estación municipal más cercana a cada sensor dentro del límite.

        Usa distancia Haversine sobre ``(latitude, longitude)`` cuando ambas tablas
        disponen de coordenadas geográficas válidas y recurre a distancia euclídea
        sobre ``(utm_x, utm_y)`` si faltan latitud/longitud.

        Args:
            sensors_df: Catálogo de sensores M30.
            stations_df: Catálogo de estaciones meteorológicas municipales.

        Returns:
            DataFrame con columnas ``sensor_id`` (``int32``), ``station_id``
            (``string`` o ``pd.NA`` si excede el límite), ``station_distance_km``
            (``float32``), ``nearest_candidate_distance_km`` (``float32``) y
            ``within_distance_limit`` (``bool``).
        """
        if sensors_df.empty:
            return pd.DataFrame(
                {
                    "sensor_id": pd.Series(dtype="int32"),
                    "station_id": pd.Series(dtype="string"),
                    "station_distance_km": pd.Series(dtype="float32"),
                    "nearest_candidate_distance_km": pd.Series(dtype="float32"),
                    "within_distance_limit": pd.Series(dtype="bool"),
                }
            )

        station_records: list[tuple[str, float, float, float, float]] = []
        if not stations_df.empty:
            for row in stations_df.itertuples(index=False):
                st_lat = float(getattr(row, "latitude", np.nan))
                st_lon = float(getattr(row, "longitude", np.nan))
                st_ux = float(getattr(row, "utm_x", np.nan))
                st_uy = float(getattr(row, "utm_y", np.nan))
                station_records.append((str(row.station_id), st_lat, st_lon, st_ux, st_uy))

        rows_out: list[dict[str, object]] = []
        for sensor in sensors_df.itertuples(index=False):
            sensor_id = int(sensor.sensor_id)
            s_lat = float(getattr(sensor, "latitude", np.nan))
            s_lon = float(getattr(sensor, "longitude", np.nan))
            s_ux = float(getattr(sensor, "utm_x", np.nan))
            s_uy = float(getattr(sensor, "utm_y", np.nan))

            best_station_id: str | None = None
            best_distance_km: float = math.inf

            for st_id, st_lat, st_lon, st_ux, st_uy in station_records:
                dist: float | None = None
                if (
                    math.isfinite(s_lat)
                    and math.isfinite(s_lon)
                    and math.isfinite(st_lat)
                    and math.isfinite(st_lon)
                ):
                    dist = haversine_km(s_lat, s_lon, st_lat, st_lon)
                elif (
                    math.isfinite(s_ux)
                    and math.isfinite(s_uy)
                    and math.isfinite(st_ux)
                    and math.isfinite(st_uy)
                ):
                    dist = math.hypot(s_ux - st_ux, s_uy - st_uy) / 1000.0

                if dist is None:
                    continue
                if dist < best_distance_km or (
                    dist == best_distance_km
                    and best_station_id is not None
                    and st_id < best_station_id
                ):
                    best_distance_km = dist
                    best_station_id = st_id

            if best_station_id is not None and best_distance_km <= self._max_distance_km:
                rows_out.append(
                    {
                        "sensor_id": sensor_id,
                        "station_id": best_station_id,
                        "station_distance_km": best_distance_km,
                        "nearest_candidate_distance_km": best_distance_km,
                        "within_distance_limit": True,
                    }
                )
            else:
                rows_out.append(
                    {
                        "sensor_id": sensor_id,
                        "station_id": pd.NA,
                        "station_distance_km": np.nan,
                        "nearest_candidate_distance_km": (
                            best_distance_km if math.isfinite(best_distance_km) else np.nan
                        ),
                        "within_distance_limit": False,
                    }
                )

        result = pd.DataFrame(rows_out)
        result["sensor_id"] = result["sensor_id"].astype("int32")
        result["station_id"] = result["station_id"].astype("string")
        result["station_distance_km"] = result["station_distance_km"].astype("float32")
        result["nearest_candidate_distance_km"] = result["nearest_candidate_distance_km"].astype(
            "float32"
        )
        result["within_distance_limit"] = result["within_distance_limit"].astype("bool")
        return result.sort_values("sensor_id", kind="mergesort").reset_index(drop=True)


def _localize_municipal_hour(naive_dt: datetime) -> datetime | None:
    """Convierte una hora local de Madrid a UTC, descartando horas inexistentes."""
    aware = naive_dt.replace(tzinfo=MADRID_TZ, fold=0)
    utc_dt = aware.astimezone(timezone.utc)
    if utc_dt.astimezone(MADRID_TZ).replace(tzinfo=None) != naive_dt:
        return None
    return utc_dt


class MadridWeatherLoader:
    """Normaliza observaciones horarias meteorológicas del Ayuntamiento de Madrid.

    Soporta tanto el formato oficial ancho diario (``ESTACION``, ``MAGNITUD``,
    ``ANO``, ``MES``, ``DIA``, ``H01``..``H24``, ``V01``..``V24``) como tablas en
    formato largo ya estructuradas. Nunca genera ni copia ``rain_mm``,
    ``visibility_m`` ni ``weather_code``.
    """

    def __init__(
        self,
        *,
        sep: str | None = None,
        encoding: str = "utf-8",
        min_year: int = MIN_MUNICIPAL_WEATHER_YEAR,
    ) -> None:
        """Inicializa el cargador de meteorología municipal.

        Args:
            sep: Separador CSV explícito; si es ``None`` se detecta automáticamente.
            encoding: Codificación de lectura.
            min_year: Año mínimo aceptado (2019 por defecto según Spec 002 §2).
        """
        self._sep: str | None = sep
        self._encoding: str = encoding
        self._min_year: int = min_year

    def normalize(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Normaliza observaciones municipales a esquema horario UTC.

        Args:
            raw_df: DataFrame crudo en formato ancho oficial o formato largo.

        Returns:
            DataFrame con columnas ``source_location_id``, ``observed_at_utc``,
            ``temperature_c``, ``precipitation_mm`` y ``wind_speed_kmh``.

        Raises:
            TrafficSchemaError: Si el esquema no coincide con ninguno de los formatos.
        """
        if raw_df.empty:
            return _empty_municipal_weather_df()

        col_map = {_clean_col(col): col for col in raw_df.columns}
        is_wide_official = {"estacion", "magnitud", "ano", "mes", "dia", "h01", "v01"} <= set(
            col_map.keys()
        )

        if is_wide_official:
            normalized = self._normalize_wide_official(raw_df, col_map)
        else:
            normalized = self._normalize_long_format(raw_df, col_map)

        if normalized.empty:
            return _empty_municipal_weather_df()

        min_utc = pd.Timestamp(year=self._min_year, month=1, day=1, tz="UTC")
        normalized = normalized.loc[normalized["observed_at_utc"] >= min_utc].copy()
        if normalized.empty:
            return _empty_municipal_weather_df()

        normalized = (
            normalized.sort_values(["source_location_id", "observed_at_utc"], kind="mergesort")
            .drop_duplicates(subset=["source_location_id", "observed_at_utc"], keep="last")
            .reset_index(drop=True)
        )
        return pd.DataFrame(
            {
                "source_location_id": normalized["source_location_id"].astype("string"),
                "observed_at_utc": normalized["observed_at_utc"].astype("datetime64[ns, UTC]"),
                "temperature_c": normalized["temperature_c"].astype("float32"),
                "precipitation_mm": normalized["precipitation_mm"].astype("float32"),
                "wind_speed_kmh": normalized["wind_speed_kmh"].astype("float32"),
            }
        )

    def _normalize_wide_official(
        self,
        raw_df: pd.DataFrame,
        col_map: dict[str, str],
    ) -> pd.DataFrame:
        """Despliega filas diarias ``H01``..``H24`` / ``V01``..``V24`` del Ayuntamiento."""
        station_col = col_map["estacion"]
        mag_col = col_map["magnitud"]
        ano_col = col_map["ano"]
        mes_col = col_map["mes"]
        dia_col = col_map["dia"]

        records: dict[tuple[str, datetime], dict[str, float]] = {}

        for row in raw_df.to_dict(orient="records"):
            try:
                magnitude = int(str(row[mag_col]).strip())
            except (TypeError, ValueError):
                continue

            if magnitude not in _MADRID_MAGNITUDE_MAP:
                continue

            target_field, scale_factor = _MADRID_MAGNITUDE_MAP[magnitude]
            station_id = str(row[station_col]).strip()
            try:
                year = int(str(row[ano_col]).strip())
                month = int(str(row[mes_col]).strip())
                day = int(str(row[dia_col]).strip())
            except (TypeError, ValueError):
                continue

            for hour_idx in range(1, 25):
                h_key = col_map.get(f"h{hour_idx:02d}")
                v_key = col_map.get(f"v{hour_idx:02d}")
                if h_key is None or v_key is None:
                    continue

                flag = str(row.get(v_key, "")).strip().upper()
                if flag != "V":
                    continue

                raw_val = row.get(h_key)
                if raw_val is None or pd.isna(raw_val):
                    continue
                try:
                    numeric_val = float(str(raw_val).strip().replace(",", "."))
                except ValueError:
                    continue

                # H01 -> hora 00:00 local, ..., H24 -> hora 23:00 local.
                naive_local = datetime(year, month, day, hour_idx - 1, 0)
                utc_dt = _localize_municipal_hour(naive_local)
                if utc_dt is None:
                    continue

                entry = records.setdefault((station_id, utc_dt), {})
                entry[target_field] = numeric_val * scale_factor

        if not records:
            return _empty_municipal_weather_df()

        rows = [
            {
                "source_location_id": st_id,
                "observed_at_utc": ts_utc,
                "temperature_c": vals.get("temperature_c", np.nan),
                "precipitation_mm": vals.get("precipitation_mm", np.nan),
                "wind_speed_kmh": vals.get("wind_speed_kmh", np.nan),
            }
            for (st_id, ts_utc), vals in records.items()
        ]
        df = pd.DataFrame(rows)
        df["observed_at_utc"] = pd.to_datetime(df["observed_at_utc"], utc=True)
        return df

    def _normalize_long_format(
        self,
        raw_df: pd.DataFrame,
        col_map: dict[str, str],
    ) -> pd.DataFrame:
        """Normaliza tablas meteorológicas municipales ya dispuestas en formato largo."""
        loc_col = next(
            (
                col_map[a]
                for a in ("source_location_id", "station_id", "estacion", "codigo_corto")
                if a in col_map
            ),
            None,
        )
        ts_col = next(
            (
                col_map[a]
                for a in ("observed_at_utc", "observed_at", "timestamp", "fecha")
                if a in col_map
            ),
            None,
        )
        if loc_col is None or ts_col is None:
            raise TrafficSchemaError(
                "El archivo meteorológico municipal carece de columnas de estación o fecha."
            )

        raw_ts = raw_df[ts_col]
        if pd.api.types.is_datetime64_any_dtype(raw_ts):
            parsed_ts = (
                raw_ts.dt.tz_convert("UTC")
                if raw_ts.dt.tz is not None
                else raw_ts.dt.tz_localize("Europe/Madrid").dt.tz_convert("UTC")
            )
        else:
            as_str = raw_ts.astype("string").str.strip()
            has_offset = bool(as_str.dropna().str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all())
            if has_offset:
                parsed_ts = pd.to_datetime(as_str, utc=True, format="mixed", errors="coerce")
            else:
                naive = pd.to_datetime(as_str, format="mixed", errors="coerce")
                utc_list = [
                    _localize_municipal_hour(ts.to_pydatetime()) if pd.notna(ts) else None
                    for ts in naive
                ]
                parsed_ts = pd.to_datetime(utc_list, utc=True)

        valid_mask = parsed_ts.notna()
        working = raw_df.loc[valid_mask].copy()
        parsed_ts = parsed_ts.loc[valid_mask]

        def _extract_measure(aliases: tuple[str, ...], scale: float = 1.0) -> pd.Series:
            found = next((col_map[a] for a in aliases if a in col_map), None)
            if found is None:
                return pd.Series(np.nan, index=working.index, dtype="float64")
            return _parse_float(working[found]) * scale

        temp = _extract_measure(("temperature_c", "temperatura", "temp"))
        precip = _extract_measure(("precipitation_mm", "precipitacion", "precip"))
        if "wind_speed_kmh" in col_map:
            wind = _extract_measure(("wind_speed_kmh",))
        elif "wind_speed_ms" in col_map or "velocidad_viento" in col_map:
            wind = _extract_measure(("wind_speed_ms", "velocidad_viento"), scale=3.6)
        else:
            wind = pd.Series(np.nan, index=working.index, dtype="float64")

        return pd.DataFrame(
            {
                "source_location_id": working[loc_col].astype("string").str.strip().to_numpy(),
                "observed_at_utc": parsed_ts.to_numpy(),
                "temperature_c": temp.to_numpy(dtype="float32"),
                "precipitation_mm": precip.to_numpy(dtype="float32"),
                "wind_speed_kmh": wind.to_numpy(dtype="float32"),
            }
        )

    def load_file(
        self,
        file_path: Path,
        *,
        manifest_path: Path | None = None,
    ) -> pd.DataFrame:
        """Lee y normaliza un CSV meteorológico municipal desde disco sin modificarlo.

        Args:
            file_path: Ruta al CSV municipal.
            manifest_path: Ruta opcional al manifiesto SHA-256.

        Returns:
            DataFrame normalizado con observaciones municipales en UTC.
        """
        if manifest_path is not None:
            verify_manifest_checksum(file_path, manifest_path)
        separator = (
            _detect_separator(file_path, self._encoding) if self._sep is None else self._sep
        )
        raw_df = pd.read_csv(file_path, sep=separator, dtype=str, encoding=self._encoding)
        return self.normalize(raw_df)
