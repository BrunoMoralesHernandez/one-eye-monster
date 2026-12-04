"""Carga y normalización del catálogo de puntos de medida M30 de Madrid."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from one_eye_monster.data.madrid_traffic import (
    TrafficSchemaError,
    verify_manifest_checksum,
)

SENSOR_CATALOG_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "central_code",
    "sensor_name",
    "utm_x",
    "utm_y",
    "latitude",
    "longitude",
)

_ID_ALIASES: tuple[str, ...] = ("id", "idelem", "sensor_id")
_NAME_ALIASES: tuple[str, ...] = ("nombre", "sensor_name", "name")
_CENTRAL_CODE_ALIASES: tuple[str, ...] = ("cod_cent", "central_code")
_UTM_X_ALIASES: tuple[str, ...] = ("utm_x", "x", "coordenada_x_etrs89")
_UTM_Y_ALIASES: tuple[str, ...] = ("utm_y", "y", "coordenada_y_etrs89")
_LAT_ALIASES: tuple[str, ...] = ("latitud", "latitude", "lat")
_LON_ALIASES: tuple[str, ...] = ("longitud", "longitude", "lon", "lng")


def _clean_col(name: str) -> str:
    """Normaliza un nombre de columna eliminando BOM, espacios y mayúsculas."""
    return name.lstrip("\ufeff").strip().lower()


def _parse_float64(series: pd.Series) -> pd.Series:
    """Convierte una columna numérica con posible coma decimal española a ``float64``."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    cleaned = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _detect_separator(file_path: Path, encoding: str) -> str:
    """Detecta separador ``;`` o ``,`` desde la cabecera del CSV."""
    with file_path.open("r", encoding=encoding) as handle:
        header = handle.readline()
    return ";" if header.count(";") >= header.count(",") else ","


def _empty_sensor_catalog_df() -> pd.DataFrame:
    """Devuelve un catálogo de sensores vacío con los dtypes exactos del plan."""
    return pd.DataFrame(
        {
            "sensor_id": pd.Series(dtype="int32"),
            "central_code": pd.Series(dtype="string"),
            "sensor_name": pd.Series(dtype="string"),
            "utm_x": pd.Series(dtype="float64"),
            "utm_y": pd.Series(dtype="float64"),
            "latitude": pd.Series(dtype="float64"),
            "longitude": pd.Series(dtype="float64"),
        }
    )


class MadridSensorCatalogLoader:
    """Carga el catálogo oficial de puntos de medida filtrando sensores ``M30``."""

    def __init__(
        self,
        *,
        sep: str | None = None,
        encoding: str = "utf-8",
        filter_m30: bool = True,
    ) -> None:
        """Inicializa el cargador del catálogo de sensores.

        Args:
            sep: Separador CSV explícito; si es ``None`` se detecta automáticamente.
            encoding: Codificación del archivo CSV.
            filter_m30: Si es ``True``, exige ``tipo_elem`` y conserva solo ``M30``.
        """
        self._sep: str | None = sep
        self._encoding: str = encoding
        self._filter_m30: bool = filter_m30

    def normalize(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """Normaliza un DataFrame crudo del catálogo al esquema de ``PLAN.md`` §4.2.

        Args:
            raw_df: Tabla cruda del catálogo municipal.

        Returns:
            DataFrame normalizado sin duplicados en ``sensor_id``.

        Raises:
            TrafficSchemaError: Si faltan columnas obligatorias o ``tipo_elem`` cuando
                ``filter_m30=True``.
        """
        col_map = {_clean_col(col): col for col in raw_df.columns}

        id_col = next((col_map[a] for a in _ID_ALIASES if a in col_map), None)
        name_col = next((col_map[a] for a in _NAME_ALIASES if a in col_map), None)
        if id_col is None or name_col is None:
            raise TrafficSchemaError(
                "El catálogo de sensores debe contener identificador (id/idelem) y nombre."
            )

        working = raw_df.copy()
        if self._filter_m30:
            tipo_col = col_map.get("tipo_elem")
            if tipo_col is None:
                raise TrafficSchemaError(
                    "El catálogo de sensores carece de columna 'tipo_elem' para filtrar M30."
                )
            m30_mask = working[tipo_col].astype("string").str.strip().str.upper() == "M30"
            working = working.loc[m30_mask].copy()

        if working.empty:
            return _empty_sensor_catalog_df()

        sensor_ids = pd.to_numeric(working[id_col], errors="coerce")
        valid_mask = sensor_ids.notna()
        working = working.loc[valid_mask].copy()
        sensor_ids = sensor_ids.loc[valid_mask].astype("int32")

        if working.empty:
            return _empty_sensor_catalog_df()

        names = working[name_col].astype("string").str.strip().fillna("")
        non_empty_names = names.where(
            names != "",
            "Sensor M30 " + sensor_ids.astype("string"),
        )

        central_col = next((col_map[a] for a in _CENTRAL_CODE_ALIASES if a in col_map), None)
        central = (
            working[central_col].astype("string").str.strip().replace("", pd.NA)
            if central_col is not None
            else pd.Series(pd.NA, index=working.index, dtype="string")
        )

        def _optional_float(aliases: tuple[str, ...]) -> pd.Series:
            found = next((col_map[a] for a in aliases if a in col_map), None)
            if found is None:
                return pd.Series(float("nan"), index=working.index, dtype="float64")
            return _parse_float64(working[found])

        out = pd.DataFrame(
            {
                "sensor_id": sensor_ids.to_numpy(dtype="int32"),
                "central_code": central.astype("string").to_numpy(),
                "sensor_name": non_empty_names.astype("string").to_numpy(),
                "utm_x": _optional_float(_UTM_X_ALIASES).to_numpy(dtype="float64"),
                "utm_y": _optional_float(_UTM_Y_ALIASES).to_numpy(dtype="float64"),
                "latitude": _optional_float(_LAT_ALIASES).to_numpy(dtype="float64"),
                "longitude": _optional_float(_LON_ALIASES).to_numpy(dtype="float64"),
            }
        )
        out["central_code"] = out["central_code"].astype("string")
        out["sensor_name"] = out["sensor_name"].astype("string")

        # Eliminar filas duplicadas por sensor_id conservando la primera aparición estable.
        out = out.drop_duplicates(subset=["sensor_id"], keep="first")
        return out.sort_values("sensor_id", kind="mergesort").reset_index(drop=True)

    def load_file(
        self,
        file_path: Path,
        *,
        manifest_path: Path | None = None,
    ) -> pd.DataFrame:
        """Lee y normaliza un catálogo de sensores desde disco sin modificar el archivo.

        Args:
            file_path: Ruta al CSV del catálogo de puntos de medida.
            manifest_path: Ruta opcional al manifiesto SHA-256.

        Returns:
            DataFrame normalizado de sensores M30.
        """
        if manifest_path is not None:
            verify_manifest_checksum(file_path, manifest_path)

        separator = (
            _detect_separator(file_path, self._encoding) if self._sep is None else self._sep
        )
        raw_df = pd.read_csv(file_path, sep=separator, dtype=str, encoding=self._encoding)
        return self.normalize(raw_df)
