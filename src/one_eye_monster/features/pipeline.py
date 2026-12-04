"""Pipeline de features compatible con scikit-learn y allowlist estricta (Spec 003)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from one_eye_monster.features.temporal import (
    DEFAULT_CALENDAR_MAX_YEAR,
    DEFAULT_CALENDAR_MIN_YEAR,
    CyclicalFeatures,
    MadridCalendarFeatures,
)

NUMERIC_WEATHER_COLUMNS: tuple[str, ...] = (
    "temperature_c",
    "precipitation_mm",
    "rain_mm",
    "visibility_m",
    "wind_speed_kmh",
)

CATEGORICAL_WEATHER_COLUMN: str = "weather_code"

OPTIONAL_COORDINATE_COLUMNS: tuple[str, ...] = (
    "utm_x",
    "utm_y",
    "latitude",
    "longitude",
)

FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "intensity_vph",
        "occupancy_pct",
        "road_load",
        "avg_speed_kmh",
        "traffic_state",
        "delay_minutes_per_km",
        "free_flow_speed_kmh",
        "v_ff",
    }
)

_WEATHER_CODE_MISSING_TOKEN: str = "missing"
_WEATHER_CODE_UNKNOWN_TOKEN: str = "unknown"


def _normalize_weather_code_tokens(
    series: pd.Series,
    *,
    known_codes: frozenset[str] | None = None,
) -> np.ndarray:
    """Convierte ``weather_code`` WMO a tokens categóricos de texto (nunca número continuo)."""
    numeric = pd.to_numeric(series, errors="coerce")
    tokens: list[str] = []
    for val in numeric:
        if pd.isna(val) or not np.isfinite(float(val)):
            tokens.append(_WEATHER_CODE_MISSING_TOKEN)
        else:
            code_str = str(round(float(val)))
            if known_codes is not None and code_str not in known_codes:
                tokens.append(_WEATHER_CODE_UNKNOWN_TOKEN)
            else:
                tokens.append(code_str)
    return np.asarray(tokens, dtype=object).reshape(-1, 1)


def _extract_sensor_ids(series: pd.Series) -> np.ndarray:
    """Valida y extrae ``sensor_id`` como vector columna entero."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise ValueError("sensor_id contiene valores nulos o no numéricos.")
    return numeric.astype("int64").to_numpy().reshape(-1, 1)


class TrafficFeaturePipeline(BaseEstimator, TransformerMixin):
    """Pipeline ``scikit-learn`` compartido entre entrenamiento e inferencia futura.

    Características clave (Spec 003 §4.3):
    - **Allowlist estricta:** solo consume ``sensor_id``, ``hour_utc``, las 5 variables
      meteorológicas numéricas, ``weather_code`` (categórico) y opcionalmente
      coordenadas (desactivadas por defecto). Jamás usa ``intensity_vph``,
      ``occupancy_pct``, ``road_load``, ``avg_speed_kmh``, ``v_ff`` ni lags.
    - **Cero fuga temporal:** medianas de imputación, escaladores y categorías se
      ajustan exclusivamente con ``fit(train_df)``.
    - **Rechazo de sensores desconocidos:** si en ``transform`` aparece un ``sensor_id``
      no visto durante ``fit``, lanza ``ValueError``.
    """

    def __init__(
        self,
        *,
        calendar_min_year: int = DEFAULT_CALENDAR_MIN_YEAR,
        calendar_max_year: int = DEFAULT_CALENDAR_MAX_YEAR,
        scale_numeric: bool = True,
        include_coordinates: bool = False,
        coordinate_columns: Sequence[str] = ("latitude", "longitude"),
        reject_all_missing_weather: bool = False,
    ) -> None:
        """Inicializa el pipeline de features.

        Args:
            calendar_min_year: Año mínimo cubierto por ``MadridCalendarFeatures``.
            calendar_max_year: Año máximo cubierto por ``MadridCalendarFeatures``.
            scale_numeric: Si es ``True``, aplica ``StandardScaler`` ajustado en ``train``
                sobre las variables numéricas tras la imputación por mediana.
            include_coordinates: Si es ``True``, incluye ``coordinate_columns`` (por
                defecto ``False`` según Spec 003 §4.3).
            coordinate_columns: Subconjunto de coordenadas permitidas si
                ``include_coordinates=True``.
            reject_all_missing_weather: Si es ``True``, rechaza filas sin ninguna
                variable meteorológica disponible en ``transform``.
        """
        coord_tuple = tuple(coordinate_columns)
        invalid_coords = [c for c in coord_tuple if c not in OPTIONAL_COORDINATE_COLUMNS]
        if invalid_coords:
            raise ValueError(
                f"Coordenadas no permitidas en la allowlist: {invalid_coords}. "
                f"Permitidas: {OPTIONAL_COORDINATE_COLUMNS}."
            )
        self.calendar_min_year: int = int(calendar_min_year)
        self.calendar_max_year: int = int(calendar_max_year)
        self.scale_numeric: bool = bool(scale_numeric)
        self.include_coordinates: bool = bool(include_coordinates)
        self.coordinate_columns: tuple[str, ...] = coord_tuple
        self.reject_all_missing_weather: bool = bool(reject_all_missing_weather)

    def _active_numeric_columns(self) -> tuple[str, ...]:
        """Devuelve la tupla ordenada de columnas numéricas activas en la allowlist."""
        if self.include_coordinates:
            return (*NUMERIC_WEATHER_COLUMNS, *self.coordinate_columns)
        return NUMERIC_WEATHER_COLUMNS

    def _validate_input_schema(self, X: pd.DataFrame) -> None:
        """Verifica que el DataFrame contiene todas las columnas obligatorias de la allowlist."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TrafficFeaturePipeline requiere un pandas.DataFrame como entrada.")

        required = ["sensor_id", *self._active_numeric_columns(), CATEGORICAL_WEATHER_COLUMN]
        missing = [col for col in required if col not in X.columns]
        if "hour_utc" not in X.columns and "local_datetime" not in X.columns:
            missing.append("hour_utc")
        if missing:
            raise ValueError(
                f"Esquema incompatible en TrafficFeaturePipeline; faltan columnas: {missing}."
            )

        if self.reject_all_missing_weather and not X.empty:
            weather_cols = [*NUMERIC_WEATHER_COLUMNS, CATEGORICAL_WEATHER_COLUMN]
            all_missing = X.loc[:, weather_cols].isna().all(axis=1)
            if bool(all_missing.any()):
                raise ValueError(
                    "Existen filas con ausencia total de variables meteorológicas; "
                    "no se rellenan con medianas de entrenamiento."
                )

    def _check_is_fitted(self) -> None:
        """Lanza ``NotFittedError`` si ``fit`` aún no ha sido ejecutado."""
        if not getattr(self, "_is_fitted", False):
            raise NotFittedError(
                "TrafficFeaturePipeline debe ajustarse con fit(train_df) antes de transform()."
            )

    def fit(self, X: pd.DataFrame, y: object = None) -> TrafficFeaturePipeline:
        """Ajusta categorías, medianas de imputación y escalador exclusivamente sobre ``train``.

        Args:
            X: DataFrame de entrenamiento (partición ``train``).
            y: Parámetro ignorado (compatibilidad ``scikit-learn``).

        Returns:
            La propia instancia ajustada.
        """
        del y
        self._validate_input_schema(X)
        if X.empty:
            raise ValueError("No se puede ajustar TrafficFeaturePipeline con un DataFrame vacío.")

        self._cyclical_ = CyclicalFeatures()
        self._calendar_ = MadridCalendarFeatures(
            min_year=self.calendar_min_year,
            max_year=self.calendar_max_year,
        )
        self._cyclical_.fit(X)
        self._calendar_.fit(X)

        # 1. Codificador de sensor_id (estricto: rechaza sensores desconocidos en transform).
        sensor_array = _extract_sensor_ids(X["sensor_id"])
        sorted_sensors = sorted({int(s) for s in sensor_array.ravel()})
        self.supported_sensor_ids_: tuple[int, ...] = tuple(sorted_sensors)
        self._sensor_encoder_ = OneHotEncoder(
            categories=[list(self.supported_sensor_ids_)],
            sparse_output=False,
            handle_unknown="error",
            dtype=np.float32,
        )
        self._sensor_encoder_.fit(sensor_array)

        # 2. Imputador por mediana y escalador opcional para clima numérico (y coords si activas).
        num_cols = list(self._active_numeric_columns())
        num_df = X.loc[:, num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        self._numeric_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        imputed_num = self._numeric_imputer_.fit_transform(num_df)
        self.numeric_medians_: dict[str, float] = {
            col: float(val)
            for col, val in zip(num_cols, self._numeric_imputer_.statistics_, strict=True)
        }

        if self.scale_numeric:
            self._numeric_scaler_: StandardScaler | None = StandardScaler()
            self._numeric_scaler_.fit(imputed_num)
        else:
            self._numeric_scaler_ = None

        # 3. Codificador categórico de weather_code con categorías explícitas missing/unknown.
        raw_tokens = _normalize_weather_code_tokens(X[CATEGORICAL_WEATHER_COLUMN])
        known_codes = sorted(
            {
                str(tok)
                for tok in raw_tokens.ravel()
                if tok not in (_WEATHER_CODE_MISSING_TOKEN, _WEATHER_CODE_UNKNOWN_TOKEN)
            },
            key=int,
        )
        self._known_weather_codes_: frozenset[str] = frozenset(known_codes)
        self.weather_code_categories_: tuple[str, ...] = (
            *known_codes,
            _WEATHER_CODE_MISSING_TOKEN,
            _WEATHER_CODE_UNKNOWN_TOKEN,
        )
        self._weather_code_encoder_ = OneHotEncoder(
            categories=[list(self.weather_code_categories_)],
            sparse_output=False,
            handle_unknown="error",
            dtype=np.float32,
        )
        self._weather_code_encoder_.fit(raw_tokens)

        sensor_feature_names = [f"sensor_id_{sid}" for sid in self.supported_sensor_ids_]
        cyclical_names = list(self._cyclical_.get_feature_names_out())
        calendar_names = list(self._calendar_.get_feature_names_out())
        weather_code_names = [f"weather_code_{cat}" for cat in self.weather_code_categories_]

        all_names = (
            *sensor_feature_names,
            *cyclical_names,
            *calendar_names,
            *num_cols,
            *weather_code_names,
        )
        self.feature_names_: tuple[str, ...] = all_names
        self._is_fitted: bool = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transforma ``X`` en la matriz de features fija sin reajustar ningún parámetro.

        Args:
            X: DataFrame de entrenamiento, validación, test o consulta futura.

        Returns:
            DataFrame ``float32`` con columnas exactas ``self.feature_names_`` y mismo índice.

        Raises:
            NotFittedError: Si se llama antes de ``fit``.
            ValueError: Si faltan columnas obligatorias o llega un ``sensor_id`` desconocido.
        """
        self._check_is_fitted()
        self._validate_input_schema(X)

        if X.empty:
            return pd.DataFrame(
                {col: pd.Series(dtype="float32", index=X.index) for col in self.feature_names_}
            )

        sensor_array = _extract_sensor_ids(X["sensor_id"])
        unknown_sensors = sorted(
            {int(s) for s in sensor_array.ravel()} - set(self.supported_sensor_ids_)
        )
        if unknown_sensors:
            raise ValueError(
                f"sensor_id desconocido no visto durante el entrenamiento: {unknown_sensors}."
            )
        sensor_encoded = self._sensor_encoder_.transform(sensor_array)

        cyclical_df = self._cyclical_.transform(X)
        calendar_df = self._calendar_.transform(X)

        num_cols = list(self._active_numeric_columns())
        num_raw = X.loc[:, num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(
            dtype=np.float64
        )
        num_imputed = self._numeric_imputer_.transform(num_raw)
        if self._numeric_scaler_ is not None:
            num_transformed = self._numeric_scaler_.transform(num_imputed)
        else:
            num_transformed = num_imputed

        weather_tokens = _normalize_weather_code_tokens(
            X[CATEGORICAL_WEATHER_COLUMN],
            known_codes=self._known_weather_codes_,
        )
        weather_code_encoded = self._weather_code_encoder_.transform(weather_tokens)

        matrix = np.hstack(
            [
                sensor_encoded.astype(np.float32),
                cyclical_df.to_numpy(dtype=np.float32),
                calendar_df.to_numpy(dtype=np.float32),
                num_transformed.astype(np.float32),
                weather_code_encoded.astype(np.float32),
            ]
        )

        return pd.DataFrame(
            matrix,
            columns=list(self.feature_names_),
            index=X.index,
            dtype=np.float32,
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Devuelve ``feature_names_`` en formato estándar de ``scikit-learn``."""
        del input_features
        self._check_is_fitted()
        return np.asarray(self.feature_names_, dtype=object)
