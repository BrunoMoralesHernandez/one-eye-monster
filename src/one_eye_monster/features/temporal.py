"""Variables temporales cíclicas y calendario dinámico de festivos de Madrid (Spec 003)."""

from __future__ import annotations

import math
from collections.abc import Collection
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MADRID_TZ: ZoneInfo = ZoneInfo("Europe/Madrid")
DEFAULT_CALENDAR_MIN_YEAR: int = 2019
DEFAULT_CALENDAR_MAX_YEAR: int = 2030

CYCLICAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)

CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "is_weekend",
    "is_holiday",
)

# Festivos fijos nacionales, de la Comunidad de Madrid y locales de Madrid capital:
# Nacionales: 1 ene, 6 ene, 1 may, 15 ago, 12 oct, 1 nov, 6 dic, 8 dic, 25 dic
# Comunidad de Madrid: 2 may
# Locales de Madrid capital: 15 may (San Isidro), 9 nov (La Almudena)
_MADRID_FIXED_HOLIDAYS: tuple[tuple[int, int], ...] = (
    (1, 1),
    (1, 6),
    (5, 1),
    (5, 2),
    (5, 15),
    (8, 15),
    (10, 12),
    (11, 1),
    (11, 9),
    (12, 6),
    (12, 8),
    (12, 25),
)


class CalendarOutOfRangeError(ValueError):
    """Error lanzado al consultar una fecha fuera de los años cubiertos por el calendario."""


def gregorian_easter_sunday(year: int) -> date:
    """Calcula el Domingo de Pascua gregoriano mediante el algoritmo de Meeus/Jones/Butcher.

    Args:
        year: Año calendario gregoriano.

    Returns:
        Fecha del Domingo de Pascua para ``year``.
    """
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def get_madrid_holidays_for_year(
    year: int,
    *,
    observe_sunday_on_monday: bool = True,
) -> frozenset[date]:
    """Devuelve los festivos nacionales, autonómicos y locales de Madrid capital para un año.

    Incluye festivos móviles (Jueves Santo y Viernes Santo) derivados del Domingo de Pascua.

    Args:
        year: Año objetivo.
        observe_sunday_on_monday: Si es ``True``, los festivos fijos que caen en domingo
            añaden el traslado al lunes siguiente cuando este no es ya festivo.

    Returns:
        Conjunto inmutable de fechas festivas en Madrid capital.
    """
    holidays_set: set[date] = set()
    for month, day in _MADRID_FIXED_HOLIDAYS:
        fixed_date = date(year, month, day)
        holidays_set.add(fixed_date)
        if observe_sunday_on_monday and fixed_date.weekday() == 6:
            holidays_set.add(fixed_date + timedelta(days=1))

    easter = gregorian_easter_sunday(year)
    holidays_set.add(easter - timedelta(days=3))  # Jueves Santo (Comunidad de Madrid)
    holidays_set.add(easter - timedelta(days=2))  # Viernes Santo (Nacional)
    return frozenset(holidays_set)


def _extract_madrid_local_series(
    df: pd.DataFrame,
    *,
    timestamp_column: str = "hour_utc",
) -> pd.Series:
    """Extrae y convierte la columna temporal a ``datetime64[ns, Europe/Madrid]``.

    Args:
        df: DataFrame de entrada.
        timestamp_column: Columna temporal principal (por defecto ``hour_utc``).

    Returns:
        Serie temporal en zona horaria ``Europe/Madrid``.

    Raises:
        ValueError: Si falta la columna temporal o si contiene fechas *naive*.
    """
    col = timestamp_column
    if col not in df.columns:
        if "local_datetime" in df.columns:
            col = "local_datetime"
        else:
            raise ValueError(
                f"Falta la columna temporal '{timestamp_column}' (o 'local_datetime')."
            )

    ts = df[col]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        raise ValueError(f"La columna '{col}' debe ser de tipo datetime con zona horaria.")
    if ts.dt.tz is None:
        raise ValueError(f"La columna '{col}' no puede ser naive; debe incluir zona horaria.")

    return ts.dt.tz_convert(MADRID_TZ).astype("datetime64[ns, Europe/Madrid]")


class CyclicalFeatures(BaseEstimator, TransformerMixin):
    """Genera variables cíclicas de hora y día de la semana en ``Europe/Madrid``."""

    def __init__(self, *, timestamp_column: str = "hour_utc") -> None:
        """Inicializa el transformador de características cíclicas.

        Args:
            timestamp_column: Columna temporal de referencia (``hour_utc`` por defecto).
        """
        self.timestamp_column: str = timestamp_column

    def fit(self, X: pd.DataFrame, y: object = None) -> CyclicalFeatures:
        """Transformador determinista sin parámetros aprendidos."""
        del y
        _extract_madrid_local_series(X, timestamp_column=self.timestamp_column)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calcula ``hour_sin``, ``hour_cos``, ``weekday_sin`` y ``weekday_cos``.

        Args:
            X: DataFrame con columna temporal con zona horaria.

        Returns:
            DataFrame ``float32`` con las 4 variables cíclicas alineado a ``X.index``.
        """
        local_dt = _extract_madrid_local_series(X, timestamp_column=self.timestamp_column)
        hours = local_dt.dt.hour.to_numpy(dtype=np.float64)
        weekdays = local_dt.dt.day_of_week.to_numpy(dtype=np.float64)

        hour_angle = (2.0 * math.pi * hours) / 24.0
        weekday_angle = (2.0 * math.pi * weekdays) / 7.0

        return pd.DataFrame(
            {
                "hour_sin": np.sin(hour_angle).astype(np.float32),
                "hour_cos": np.cos(hour_angle).astype(np.float32),
                "weekday_sin": np.sin(weekday_angle).astype(np.float32),
                "weekday_cos": np.cos(weekday_angle).astype(np.float32),
            },
            index=X.index,
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Devuelve los nombres de columnas de salida compatibles con ``scikit-learn``."""
        del input_features
        return np.asarray(CYCLICAL_FEATURE_COLUMNS, dtype=object)


class MadridCalendarFeatures(BaseEstimator, TransformerMixin):
    """Genera ``is_weekend`` e ``is_holiday`` en ``Europe/Madrid`` con rango de años explícito.

    Lanza ``CalendarOutOfRangeError`` si alguna fecha cae fuera de ``[min_year, max_year]``
    en lugar de asumir silenciosamente que el día es laborable.
    """

    def __init__(
        self,
        *,
        min_year: int = DEFAULT_CALENDAR_MIN_YEAR,
        max_year: int = DEFAULT_CALENDAR_MAX_YEAR,
        observe_sunday_on_monday: bool = True,
        extra_holidays: Collection[date] = (),
        removed_holidays: Collection[date] = (),
        timestamp_column: str = "hour_utc",
    ) -> None:
        """Inicializa el generador de calendario local de Madrid.

        Args:
            min_year: Primer año cubierto por el calendario (inclusive).
            max_year: Último año cubierto por el calendario (inclusive).
            observe_sunday_on_monday: Aplica traslado al lunes para festivos fijos en domingo.
            extra_holidays: Fechas adicionales a marcar como festivas.
            removed_holidays: Fechas a excluir del conjunto festivo estándar.
            timestamp_column: Columna temporal con zona horaria.

        Raises:
            ValueError: Si ``min_year > max_year``.
        """
        if min_year > max_year:
            raise ValueError("min_year no puede ser mayor que max_year.")
        self.min_year: int = int(min_year)
        self.max_year: int = int(max_year)
        self.observe_sunday_on_monday: bool = bool(observe_sunday_on_monday)
        self.extra_holidays: tuple[date, ...] = tuple(extra_holidays)
        self.removed_holidays: tuple[date, ...] = tuple(removed_holidays)
        self.timestamp_column: str = timestamp_column

    def _build_holiday_table(self) -> frozenset[date]:
        """Construye la tabla completa de festivos para ``[min_year, max_year]``."""
        all_holidays: set[date] = set()
        for yr in range(self.min_year, self.max_year + 1):
            all_holidays.update(
                get_madrid_holidays_for_year(
                    yr,
                    observe_sunday_on_monday=self.observe_sunday_on_monday,
                )
            )
        all_holidays.update(self.extra_holidays)
        all_holidays.difference_update(self.removed_holidays)
        return frozenset(all_holidays)

    def fit(self, X: pd.DataFrame, y: object = None) -> MadridCalendarFeatures:
        """Valida el rango temporal de entrada y construye la tabla de festivos."""
        del y
        local_dt = _extract_madrid_local_series(X, timestamp_column=self.timestamp_column)
        self._validate_years(local_dt)
        return self

    def _validate_years(self, local_dt: pd.Series) -> None:
        """Verifica que todas las fechas locales caen dentro de ``[min_year, max_year]``."""
        if local_dt.empty:
            return
        years = local_dt.dt.year
        out_of_range = sorted(
            {int(y) for y in years.unique() if int(y) < self.min_year or int(y) > self.max_year}
        )
        if out_of_range:
            raise CalendarOutOfRangeError(
                f"Años fuera del rango cubierto por el calendario de Madrid "
                f"[{self.min_year}, {self.max_year}]: {out_of_range}."
            )

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calcula ``is_weekend`` e ``is_holiday`` (``int8``) en hora local de Madrid.

        Args:
            X: DataFrame con columna temporal con zona horaria.

        Returns:
            DataFrame ``int8`` con ``is_weekend`` e ``is_holiday`` alineado a ``X.index``.

        Raises:
            CalendarOutOfRangeError: Si alguna fecha cae fuera de ``[min_year, max_year]``.
        """
        local_dt = _extract_madrid_local_series(X, timestamp_column=self.timestamp_column)
        self._validate_years(local_dt)

        if X.empty:
            return pd.DataFrame(
                {
                    "is_weekend": pd.Series(dtype="int8", index=X.index),
                    "is_holiday": pd.Series(dtype="int8", index=X.index),
                }
            )

        holidays_table = self._build_holiday_table()
        is_weekend = (local_dt.dt.day_of_week >= 5).astype(np.int8).to_numpy()
        local_dates = local_dt.dt.date
        is_holiday = np.fromiter(
            (1 if d in holidays_table else 0 for d in local_dates),
            dtype=np.int8,
            count=len(X),
        )

        return pd.DataFrame(
            {
                "is_weekend": is_weekend,
                "is_holiday": is_holiday,
            },
            index=X.index,
        )

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Devuelve los nombres de columnas de salida compatibles con ``scikit-learn``."""
        del input_features
        return np.asarray(CALENDAR_FEATURE_COLUMNS, dtype=object)
