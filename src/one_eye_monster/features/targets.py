"""División cronológica global y generadores de etiquetas sin fuga temporal (Spec 003)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

REFERENCE_LENGTH_KM: float = 1.0
DEFAULT_FREE_FLOW_QUANTILE: float = 0.90


def _ensure_exact_utc_hour(dt: datetime, name: str) -> datetime:
    """Valida que una fecha de corte tenga zona horaria y esté alineada a hora UTC exacta."""
    if not isinstance(dt, datetime):
        raise TypeError(f"{name} debe ser una instancia de datetime.")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{name} debe incluir zona horaria explícita.")
    utc_dt = dt.astimezone(timezone.utc)
    if utc_dt.minute != 0 or utc_dt.second != 0 or utc_dt.microsecond != 0:
        raise ValueError(f"{name} debe estar alineada a una hora UTC en punto.")
    return utc_dt


@dataclass(frozen=True)
class ChronologicalSplitConfig:
    """Fechas de corte globales en UTC (``T0 < T1 < T2 < T3``) para ``train/validation/test``.

    Reglas sobre ``hour_utc``:
    - ``train``: ``T0 <= hour_utc < T1``
    - ``validation``: ``T1 <= hour_utc < T2``
    - ``test``: ``T2 <= hour_utc < T3``
    """

    t0: datetime
    t1: datetime
    t2: datetime
    t3: datetime

    def __post_init__(self) -> None:
        """Valida zona horaria, alineación a hora UTC y orden estricto ``T0 < T1 < T2 < T3``."""
        t0_utc = _ensure_exact_utc_hour(self.t0, "t0")
        t1_utc = _ensure_exact_utc_hour(self.t1, "t1")
        t2_utc = _ensure_exact_utc_hour(self.t2, "t2")
        t3_utc = _ensure_exact_utc_hour(self.t3, "t3")
        if not (t0_utc < t1_utc < t2_utc < t3_utc):
            raise ValueError("Las fechas de corte deben cumplir estrictamente T0 < T1 < T2 < T3.")
        object.__setattr__(self, "t0", t0_utc)
        object.__setattr__(self, "t1", t1_utc)
        object.__setattr__(self, "t2", t2_utc)
        object.__setattr__(self, "t3", t3_utc)


@dataclass(frozen=True)
class ChronologicalSplits:
    """Resultado ordenado y sin barajar de la división cronológica global."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    config: ChronologicalSplitConfig
    excluded_out_of_range_rows: int


def _validate_hourly_keys(df: pd.DataFrame) -> pd.Series:
    """Valida presencia de ``sensor_id``/``hour_utc``, zona horaria y unicidad de claves."""
    missing = [col for col in ("sensor_id", "hour_utc") if col not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias para la división cronológica: {missing}.")

    hour_series = df["hour_utc"]
    if not pd.api.types.is_datetime64_any_dtype(hour_series):
        raise ValueError("La columna 'hour_utc' debe ser de tipo datetime con zona horaria.")
    if hour_series.dt.tz is None:
        raise ValueError("La columna 'hour_utc' no puede ser naive; debe incluir zona horaria.")

    hour_utc = hour_series.dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if df.assign(_hour_utc_check=hour_utc).duplicated(
        subset=["sensor_id", "_hour_utc_check"]
    ).any():
        raise ValueError(
            "Existen claves (sensor_id, hour_utc) duplicadas; resuelva duplicados antes de dividir."
        )
    return hour_utc


def assign_chronological_split(
    df: pd.DataFrame,
    config: ChronologicalSplitConfig,
) -> pd.Series:
    """Asigna ``'train'``, ``'validation'``, ``'test'`` o ``pd.NA`` por fila según ``hour_utc``.

    Args:
        df: Dataset horario integrado.
        config: Fechas de corte globales ``T0 < T1 < T2 < T3``.

    Returns:
        Serie ``string`` alineada con ``df.index`` indicando la partición de cada fila.
    """
    hour_utc = _validate_hourly_keys(df)
    t0 = pd.Timestamp(config.t0)
    t1 = pd.Timestamp(config.t1)
    t2 = pd.Timestamp(config.t2)
    t3 = pd.Timestamp(config.t3)

    labels = pd.Series(pd.NA, index=df.index, dtype="string")
    labels = labels.mask((hour_utc >= t0) & (hour_utc < t1), "train")
    labels = labels.mask((hour_utc >= t1) & (hour_utc < t2), "validation")
    labels = labels.mask((hour_utc >= t2) & (hour_utc < t3), "test")
    labels.name = "split"
    return labels


def split_chronologically(
    df: pd.DataFrame,
    config: ChronologicalSplitConfig,
) -> ChronologicalSplits:
    """Ordena por ``(hour_utc, sensor_id)`` sin barajar y corta en ``train/validation/test``.

    Todas las filas de una misma ``hour_utc`` caen siempre en el mismo split.

    Args:
        df: Dataset horario integrado.
        config: Configuración de cortes temporales UTC.

    Returns:
        Objeto ``ChronologicalSplits`` con copias independientes de cada partición.
    """
    hour_utc = _validate_hourly_keys(df)
    working = df.copy()
    working["hour_utc"] = hour_utc
    working = working.sort_values(["hour_utc", "sensor_id"], kind="mergesort").reset_index(
        drop=True
    )

    split_labels = assign_chronological_split(working, config)
    train_df = working.loc[split_labels == "train"].reset_index(drop=True)
    val_df = working.loc[split_labels == "validation"].reset_index(drop=True)
    test_df = working.loc[split_labels == "test"].reset_index(drop=True)
    excluded = int(split_labels.isna().sum())

    return ChronologicalSplits(
        train=train_df,
        validation=val_df,
        test=test_df,
        config=config,
        excluded_out_of_range_rows=excluded,
    )


class TrafficStateLabeler:
    """Genera la etiqueta de clasificación ``traffic_state`` desde ``road_load`` (Spec 003 §4.2).

    Umbrales fijos sin redondeo previo sobre ``road_load`` en ``[0, 100]``:
    - ``0`` (Fluido): ``0 <= road_load < 25``
    - ``1`` (Moderado): ``25 <= road_load < 50``
    - ``2`` (Denso): ``50 <= road_load < 75``
    - ``3`` (Retención): ``75 <= road_load <= 100``
    - ``NA``: valores nulos, no finitos, ``< 0`` o ``> 100``.
    """

    def __init__(self, *, road_load_column: str = "road_load") -> None:
        """Inicializa el etiquetador de estado del tráfico.

        Args:
            road_load_column: Nombre de la columna de carga horaria (por defecto ``road_load``).
        """
        self._road_load_column: str = road_load_column

    def fit(self, X: pd.DataFrame | pd.Series, y: object = None) -> TrafficStateLabeler:
        """Método sin estado compatible con la interfaz de ``scikit-learn``."""
        del X, y
        return self

    def transform(self, data: pd.DataFrame | pd.Series) -> pd.Series:
        """Calcula la serie ``traffic_state`` (``Int8`` nullable) sin imputar ausentes.

        Args:
            data: DataFrame que contiene ``road_load`` o Serie numérica directa.

        Returns:
            Serie ``Int8`` llamada ``traffic_state`` con valores ``0..3`` o ``pd.NA``.
        """
        if isinstance(data, pd.DataFrame):
            if self._road_load_column not in data.columns:
                raise ValueError(
                    f"Columna obligatoria '{self._road_load_column}' ausente en el DataFrame."
                )
            series = data[self._road_load_column]
        else:
            series = data

        numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(numeric) & (numeric >= 0.0) & (numeric <= 100.0)

        out = pd.Series(pd.NA, index=series.index, dtype="Int8", name="traffic_state")
        if not valid.any():
            return out

        codes = np.empty(int(valid.sum()), dtype=np.int8)
        vals = numeric[valid]
        codes[vals < 25.0] = 0
        codes[(vals >= 25.0) & (vals < 50.0)] = 1
        codes[(vals >= 50.0) & (vals < 75.0)] = 2
        codes[vals >= 75.0] = 3

        out.iloc[np.flatnonzero(valid)] = codes
        return out

    def label(self, data: pd.DataFrame | pd.Series) -> pd.Series:
        """Alias descriptivo de ``transform``."""
        return self.transform(data)


class DelayLabeler:
    """Calcula la demora en ``min/km`` usando la velocidad P90 aprendida solo en ``train``.

    Para cada sensor ``s`` con al menos ``min_train_speed_samples`` observaciones válidas
    (``avg_speed_kmh > 0``) en entrenamiento:

    - ``v_ff_s = Q_0.90(V_train_s)`` [km/h]
    - ``T_obs = 60 * L / avg_speed_kmh`` [min]
    - ``T_ff_s = 60 * L / v_ff_s`` [min]
    - ``delay_minutes_per_km = max(0.0, T_obs - T_ff_s)`` [min/km]

    No aplica fallback global a sensores sin referencia válida en ``train`` y nunca
    imputa etiquetas ausentes.
    """

    def __init__(
        self,
        *,
        min_train_speed_samples: int = 1,
        reference_length_km: float = REFERENCE_LENGTH_KM,
        free_flow_quantile: float = DEFAULT_FREE_FLOW_QUANTILE,
        sensor_column: str = "sensor_id",
        speed_column: str = "avg_speed_kmh",
    ) -> None:
        """Inicializa el etiquetador de demora.

        Args:
            min_train_speed_samples: Mínimo de velocidades válidas (> 0) en ``train``
                requeridas para calcular ``v_ff_s`` de un sensor.
            reference_length_km: Longitud del tramo de referencia en km (1.0 en el MVP).
            free_flow_quantile: Cuantil de flujo libre (0.90 por defecto).
            sensor_column: Nombre de la columna de sensor.
            speed_column: Nombre de la columna de velocidad media horaria.
        """
        if min_train_speed_samples < 1:
            raise ValueError("min_train_speed_samples debe ser >= 1.")
        if reference_length_km <= 0.0:
            raise ValueError("reference_length_km debe ser > 0.")
        if not 0.0 < free_flow_quantile <= 1.0:
            raise ValueError("free_flow_quantile debe estar en (0.0, 1.0].")

        self._min_train_speed_samples: int = int(min_train_speed_samples)
        self._reference_length_km: float = float(reference_length_km)
        self._free_flow_quantile: float = float(free_flow_quantile)
        self._sensor_column: str = sensor_column
        self._speed_column: str = speed_column

        self.free_flow_speeds_: dict[int, float] = {}
        self.excluded_sensor_ids_: tuple[int, ...] = ()
        self._is_fitted: bool = False

    @property
    def free_flow_speeds(self) -> dict[int, float]:
        """Copia del diccionario ``{sensor_id: v_ff_kmh}`` aprendido en ``train``."""
        self._check_is_fitted()
        return dict(self.free_flow_speeds_)

    @property
    def excluded_sensor_ids(self) -> tuple[int, ...]:
        """Sensores excluidos por no alcanzar ``min_train_speed_samples`` en ``train``."""
        self._check_is_fitted()
        return self.excluded_sensor_ids_

    def _check_is_fitted(self) -> None:
        """Lanza ``NotFittedError`` si el etiquetador aún no ha sido ajustado con ``train``."""
        if not self._is_fitted:
            raise NotFittedError(
                "DelayLabeler debe ajustarse con fit(train_df) antes de llamar a transform()."
            )

    def _validate_columns(self, df: pd.DataFrame) -> None:
        """Verifica que existan las columnas de sensor y velocidad."""
        missing = [c for c in (self._sensor_column, self._speed_column) if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas obligatorias en DelayLabeler: {missing}.")

    def fit(self, train_df: pd.DataFrame, y: object = None) -> DelayLabeler:
        """Aprende la velocidad de flujo libre (P90) por sensor exclusivamente sobre ``train``.

        Args:
            train_df: Partición de entrenamiento.
            y: Parámetro ignorado (compatibilidad con ``scikit-learn``).

        Returns:
            La propia instancia ajustada.
        """
        del y
        self._validate_columns(train_df)

        speeds_by_sensor: dict[int, float] = {}
        excluded: list[int] = []

        if not train_df.empty:
            sensors = pd.to_numeric(train_df[self._sensor_column], errors="coerce")
            speeds = pd.to_numeric(train_df[self._speed_column], errors="coerce").to_numpy(
                dtype=np.float64
            )
            working = pd.DataFrame({"sensor_id": sensors, "speed": speeds}).dropna(
                subset=["sensor_id"]
            )
            working["sensor_id"] = working["sensor_id"].astype("int64")

            for sensor_id, group in working.groupby("sensor_id", sort=True):
                sid = int(sensor_id)
                raw_vals = group["speed"].to_numpy(dtype=np.float64)
                valid_vals = raw_vals[np.isfinite(raw_vals) & (raw_vals > 0.0)]
                if len(valid_vals) >= self._min_train_speed_samples:
                    speeds_by_sensor[sid] = float(
                        np.quantile(valid_vals, self._free_flow_quantile)
                    )
                else:
                    excluded.append(sid)

        self.free_flow_speeds_ = speeds_by_sensor
        self.excluded_sensor_ids_ = tuple(sorted(excluded))
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        """Calcula ``delay_minutes_per_km`` usando únicamente los P90 aprendidos en ``train``.

        Args:
            df: Partición ``train``, ``validation`` o ``test``.

        Returns:
            Serie ``float32`` llamada ``delay_minutes_per_km`` (``>= 0.0`` o ``NaN``).
        """
        self._check_is_fitted()
        self._validate_columns(df)

        if df.empty:
            return pd.Series(dtype="float32", index=df.index, name="delay_minutes_per_km")

        sensor_ids = pd.to_numeric(df[self._sensor_column], errors="coerce")
        speeds = pd.to_numeric(df[self._speed_column], errors="coerce").to_numpy(dtype=np.float64)
        v_ff = sensor_ids.map(self.free_flow_speeds_).to_numpy(dtype=np.float64)

        valid = np.isfinite(speeds) & (speeds > 0.0) & np.isfinite(v_ff) & (v_ff > 0.0)
        delays = np.full(len(df), np.nan, dtype=np.float64)

        if valid.any():
            numerator = 60.0 * self._reference_length_km
            t_obs = numerator / speeds[valid]
            t_ff = numerator / v_ff[valid]
            delays[valid] = np.maximum(0.0, t_obs - t_ff)

        return pd.Series(
            delays.astype(np.float32),
            index=df.index,
            dtype="float32",
            name="delay_minutes_per_km",
        )

    def fit_transform(self, train_df: pd.DataFrame, y: object = None) -> pd.Series:
        """Ajusta con ``train_df`` y devuelve ``delay_minutes_per_km`` sobre ``train_df``."""
        return self.fit(train_df, y=y).transform(train_df)
