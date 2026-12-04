"""Cliente Open-Meteo (Archive y Forecast) con caché obligatoria y consultas parciales."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from one_eye_monster.data.weather_cache import (
    DEFAULT_FORECAST_TTL_MINUTES,
    DEFAULT_OPEN_METEO_UNITS,
    DEFAULT_OPEN_METEO_VARIABLES,
    WeatherCache,
    WeatherCacheError,
    WeatherCacheKey,
    WeatherDataError,
    WeatherRequestType,
)

ARCHIVE_BASE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_BASE_URL: str = "https://api.open-meteo.com/v1/forecast"

OPEN_METEO_OUTPUT_COLUMNS: tuple[str, ...] = (
    "source_location_id",
    "observed_at_utc",
    "temperature_c",
    "precipitation_mm",
    "rain_mm",
    "visibility_m",
    "wind_speed_kmh",
    "weather_code",
)

HttpGetFn = Callable[[str], dict[str, Any]]
ClockFn = Callable[[], datetime]


class OpenMeteoClientError(WeatherDataError):
    """Error al consultar Open-Meteo o al faltar horas solicitadas en la respuesta."""


def _default_utc_clock() -> datetime:
    """Devuelve el instante actual en UTC."""
    return datetime.now(timezone.utc)


def _default_http_get(url: str, *, timeout_seconds: float = 15.0) -> dict[str, Any]:
    """Realiza una petición HTTP GET usando únicamente ``urllib`` de la biblioteca estándar."""
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as response:
            raw_bytes = response.read()
        data = json.loads(raw_bytes.decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise OpenMeteoClientError(f"Error consultando Open-Meteo: {exc}") from exc

    if not isinstance(data, dict):
        raise OpenMeteoClientError("Respuesta JSON inesperada de Open-Meteo.")
    return data


def _empty_open_meteo_df() -> pd.DataFrame:
    """Devuelve un DataFrame vacío con el esquema meteorológico normalizado."""
    return pd.DataFrame(
        {
            "source_location_id": pd.Series(dtype="string"),
            "observed_at_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "temperature_c": pd.Series(dtype="float32"),
            "precipitation_mm": pd.Series(dtype="float32"),
            "rain_mm": pd.Series(dtype="float32"),
            "visibility_m": pd.Series(dtype="float32"),
            "wind_speed_kmh": pd.Series(dtype="float32"),
            "weather_code": pd.Series(dtype="Int16"),
        }
    )


def _split_contiguous_hour_runs(hours_utc: Sequence[datetime]) -> list[tuple[datetime, datetime]]:
    """Agrupa horas UTC ordenadas en bloques contiguos ``(start_hour, end_hour)``."""
    if not hours_utc:
        return []
    runs: list[tuple[datetime, datetime]] = []
    run_start = hours_utc[0]
    run_prev = hours_utc[0]
    one_hour = timedelta(hours=1)
    for cur in hours_utc[1:]:
        if cur - run_prev == one_hour:
            run_prev = cur
        else:
            runs.append((run_start, run_prev))
            run_start = cur
            run_prev = cur
    runs.append((run_start, run_prev))
    return runs


def _parse_open_meteo_hourly_payload(
    payload: dict[str, Any],
    variables: Sequence[str],
) -> dict[datetime, dict[str, float | int | None]]:
    """Extrae un mapa ``{hour_utc: {var: valor}}`` del bloque ``hourly`` de Open-Meteo."""
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise OpenMeteoClientError("La respuesta de Open-Meteo no contiene el bloque 'hourly'.")

    times = hourly.get("time")
    if not isinstance(times, list):
        raise OpenMeteoClientError("El bloque 'hourly' de Open-Meteo carece de lista 'time'.")

    n_times = len(times)
    parsed: dict[datetime, dict[str, float | int | None]] = {}

    for idx, raw_ts in enumerate(times):
        try:
            dt = datetime.fromisoformat(str(raw_ts))
        except ValueError as exc:
            raise OpenMeteoClientError(f"Marca horaria inválida en Open-Meteo: {raw_ts!r}.") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)

        row_values: dict[str, float | int | None] = {}
        for var in variables:
            series = hourly.get(var)
            if isinstance(series, list) and idx < len(series):
                val = series[idx]
                if val is None:
                    row_values[var] = None
                elif var == "weather_code":
                    row_values[var] = int(val)
                else:
                    row_values[var] = float(val)
            else:
                row_values[var] = None
        parsed[dt] = row_values

    if len(parsed) == 0 and n_times > 0:
        raise OpenMeteoClientError("No se pudieron interpretar marcas horarias de Open-Meteo.")
    return parsed


class OpenMeteoClient:
    """Cliente Open-Meteo con caché en disco obligatoria y consultas parciales por hora."""

    def __init__(
        self,
        *,
        cache: WeatherCache,
        http_get: HttpGetFn | None = None,
        clock: ClockFn | None = None,
        forecast_ttl_minutes: int = DEFAULT_FORECAST_TTL_MINUTES,
        timeout_seconds: float = 15.0,
        archive_base_url: str = ARCHIVE_BASE_URL,
        forecast_base_url: str = FORECAST_BASE_URL,
    ) -> None:
        """Inicializa el cliente Open-Meteo.

        Args:
            cache: Instancia de ``WeatherCache`` (p. ej. ``FileWeatherCache``).
            http_get: Función HTTP GET inyectable para pruebas sin red.
            clock: Reloj UTC inyectable para control determinista de TTL.
            forecast_ttl_minutes: Caducidad de previsiones en minutos (por defecto 15).
            timeout_seconds: Tiempo máximo de espera HTTP por defecto.
            archive_base_url: URL base del endpoint histórico de Open-Meteo.
            forecast_base_url: URL base del endpoint de previsiones de Open-Meteo.
        """
        if forecast_ttl_minutes <= 0:
            raise ValueError("forecast_ttl_minutes debe ser positivo.")
        self._cache: WeatherCache = cache
        self._http_get: HttpGetFn = (
            (lambda url: _default_http_get(url, timeout_seconds=timeout_seconds))
            if http_get is None
            else http_get
        )
        self._clock: ClockFn = _default_utc_clock if clock is None else clock
        self._forecast_ttl_minutes: int = forecast_ttl_minutes
        self._archive_base_url: str = archive_base_url
        self._forecast_base_url: str = forecast_base_url

    def _build_url(
        self,
        *,
        request_type: WeatherRequestType,
        latitude: float,
        longitude: float,
        start_hour_utc: datetime,
        end_hour_utc: datetime,
        variables: Sequence[str],
        units: tuple[tuple[str, str], ...],
    ) -> str:
        """Construye la URL de consulta de Open-Meteo para un bloque horario exacto en UTC."""
        base_url = (
            self._archive_base_url if request_type == "archive" else self._forecast_base_url
        )
        params: dict[str, str] = {
            "latitude": f"{latitude:.5f}",
            "longitude": f"{longitude:.5f}",
            "hourly": ",".join(variables),
            "timezone": "UTC",
            "start_hour": start_hour_utc.strftime("%Y-%m-%dT%H:%M"),
            "end_hour": end_hour_utc.strftime("%Y-%m-%dT%H:%M"),
        }
        for unit_key, unit_val in units:
            params[unit_key] = unit_val
        return f"{base_url}?{urllib.parse.urlencode(params)}"

    def fetch_hourly(
        self,
        *,
        latitude: float,
        longitude: float,
        hours_utc: Collection[datetime],
        request_type: WeatherRequestType,
        source_location_id: str | None = None,
        variables: Sequence[str] = DEFAULT_OPEN_METEO_VARIABLES,
        units: tuple[tuple[str, str], ...] = DEFAULT_OPEN_METEO_UNITS,
    ) -> pd.DataFrame:
        """Obtiene datos horarios de Open-Meteo pasando siempre por caché local.

        Solo solicita por HTTP las horas faltantes o caducadas; nunca devuelve una
        previsión ``forecast`` caducada si falla la renovación en red.

        Args:
            latitude: Latitud del sensor en grados decimales.
            longitude: Longitud del sensor en grados decimales.
            hours_utc: Colección de horas (con zona horaria) a consultar.
            request_type: ``"archive"`` (histórico) o ``"forecast"`` (previsión).
            source_location_id: Identificador de ubicación trazable en el DataFrame.
            variables: Variables horarias de Open-Meteo solicitadas.
            units: Pares de unidades de Open-Meteo.

        Returns:
            DataFrame normalizado ordenado por ``observed_at_utc``.

        Raises:
            OpenMeteoClientError: Si falla la petición HTTP o falta alguna hora solicitada.
            ValueError: Si alguna hora o el reloj son *naive*.
        """
        if not hours_utc:
            return _empty_open_meteo_df()

        normalized_hours: list[datetime] = []
        for dt in hours_utc:
            if dt.tzinfo is None or dt.utcoffset() is None:
                raise ValueError("Todas las horas en hours_utc deben incluir zona horaria.")
            normalized_hours.append(dt.astimezone(timezone.utc))
        unique_sorted_hours = sorted(set(normalized_hours))

        now_raw = self._clock()
        if now_raw.tzinfo is None or now_raw.utcoffset() is None:
            raise ValueError("El reloj inyectado en OpenMeteoClient debe incluir zona horaria.")
        now_utc = now_raw.astimezone(timezone.utc)

        vars_tuple = tuple(variables)
        units_tuple = tuple(sorted(units))

        # Agrupar horas por día UTC (un fichero JSON por sensor, día y tipo).
        hours_by_day: dict[Any, list[datetime]] = {}
        for h in unique_sorted_hours:
            hours_by_day.setdefault(h.date(), []).append(h)

        resolved_values: dict[datetime, dict[str, float | int | None]] = {}

        for utc_day, day_hours in sorted(hours_by_day.items()):
            key = WeatherCacheKey(
                request_type=request_type,
                latitude=latitude,
                longitude=longitude,
                utc_day=utc_day,
                variables=vars_tuple,
                units=units_tuple,
            )

            try:
                cached = self._cache.get_valid_hours(
                    key,
                    day_hours,
                    now_utc=now_utc,
                    forecast_ttl_minutes=self._forecast_ttl_minutes,
                )
            except WeatherCacheError:
                # La caché ya invalidó el archivo corrupto; intentamos renovar por red.
                cached = {}

            for h_utc, entry in cached.items():
                resolved_values[h_utc] = entry.values

            missing_hours = [h for h in day_hours if h not in cached]
            if not missing_hours:
                continue

            fetched_for_day: dict[datetime, dict[str, float | int | None]] = {}
            for run_start, run_end in _split_contiguous_hour_runs(missing_hours):
                url = self._build_url(
                    request_type=request_type,
                    latitude=key.latitude,
                    longitude=key.longitude,
                    start_hour_utc=run_start,
                    end_hour_utc=run_end,
                    variables=vars_tuple,
                    units=units_tuple,
                )
                try:
                    payload = self._http_get(url)
                except OpenMeteoClientError:
                    raise
                except Exception as exc:
                    raise OpenMeteoClientError(
                        f"Fallo al consultar Open-Meteo ({request_type}): {exc}"
                    ) from exc

                parsed = _parse_open_meteo_hourly_payload(payload, vars_tuple)
                for h_utc, vals in parsed.items():
                    if h_utc.date() == utc_day:
                        fetched_for_day[h_utc] = vals

            if fetched_for_day:
                self._cache.put_hours(key, fetched_for_day, fetched_at_utc=now_utc)

            for h in missing_hours:
                if h not in fetched_for_day:
                    raise OpenMeteoClientError(
                        f"Open-Meteo ({request_type}) no devolvió la hora solicitada "
                        f"{h.isoformat()}."
                    )
                resolved_values[h] = fetched_for_day[h]

        loc_id = (
            source_location_id
            if source_location_id is not None
            else f"open_meteo:{round(latitude, 5):.5f},{round(longitude, 5):.5f}"
        )

        rows = []
        for h in unique_sorted_hours:
            vals = resolved_values[h]
            rows.append(
                {
                    "source_location_id": loc_id,
                    "observed_at_utc": h,
                    "temperature_c": vals.get("temperature_2m"),
                    "precipitation_mm": vals.get("precipitation"),
                    "rain_mm": vals.get("rain"),
                    "visibility_m": vals.get("visibility"),
                    "wind_speed_kmh": vals.get("wind_speed_10m"),
                    "weather_code": vals.get("weather_code"),
                }
            )

        df = pd.DataFrame(rows)
        return pd.DataFrame(
            {
                "source_location_id": df["source_location_id"].astype("string"),
                "observed_at_utc": pd.to_datetime(df["observed_at_utc"], utc=True).astype(
                    "datetime64[ns, UTC]"
                ),
                "temperature_c": pd.to_numeric(df["temperature_c"], errors="coerce").astype(
                    "float32"
                ),
                "precipitation_mm": pd.to_numeric(df["precipitation_mm"], errors="coerce").astype(
                    "float32"
                ),
                "rain_mm": pd.to_numeric(df["rain_mm"], errors="coerce").astype("float32"),
                "visibility_m": pd.to_numeric(df["visibility_m"], errors="coerce").astype(
                    "float32"
                ),
                "wind_speed_kmh": pd.to_numeric(df["wind_speed_kmh"], errors="coerce").astype(
                    "float32"
                ),
                "weather_code": pd.to_numeric(df["weather_code"], errors="coerce")
                .round()
                .astype("Int16"),
            }
        )

    def fetch_archive(
        self,
        *,
        latitude: float,
        longitude: float,
        hours_utc: Collection[datetime],
        source_location_id: str | None = None,
        variables: Sequence[str] = DEFAULT_OPEN_METEO_VARIABLES,
    ) -> pd.DataFrame:
        """Atajo para consultar Open-Meteo Archive (histórico sin caducidad)."""
        return self.fetch_hourly(
            latitude=latitude,
            longitude=longitude,
            hours_utc=hours_utc,
            request_type="archive",
            source_location_id=source_location_id,
            variables=variables,
        )

    def fetch_forecast(
        self,
        *,
        latitude: float,
        longitude: float,
        hours_utc: Collection[datetime],
        source_location_id: str | None = None,
        variables: Sequence[str] = DEFAULT_OPEN_METEO_VARIABLES,
    ) -> pd.DataFrame:
        """Atajo para consultar Open-Meteo Forecast (con TTL estricto sin datos stale)."""
        return self.fetch_hourly(
            latitude=latitude,
            longitude=longitude,
            hours_utc=hours_utc,
            request_type="forecast",
            source_location_id=source_location_id,
            variables=variables,
        )
