"""Caché persistente en disco por sensor y día UTC para consultas a Open-Meteo."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

CACHE_SCHEMA_VERSION: str = "1"
DEFAULT_FORECAST_TTL_MINUTES: int = 15

DEFAULT_OPEN_METEO_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "precipitation",
    "rain",
    "visibility",
    "wind_speed_10m",
    "weather_code",
)

DEFAULT_OPEN_METEO_UNITS: tuple[tuple[str, str], ...] = (
    ("precipitation_unit", "mm"),
    ("temperature_unit", "celsius"),
    ("wind_speed_unit", "kmh"),
)

WeatherRequestType = Literal["archive", "forecast"]


class WeatherDataError(Exception):
    """Error base al obtener o recuperar datos meteorológicos."""


class WeatherCacheError(WeatherDataError):
    """Error de integridad o corrupción en la caché local de meteorología."""


@dataclass(frozen=True)
class WeatherCacheKey:
    """Clave inmutable que identifica un fichero de caché por tipo, ubicación y día UTC.

    Attributes:
        request_type: ``'archive'`` (histórico cerrado) o ``'forecast'`` (previsión).
        latitude: Latitud del sensor en grados decimales.
        longitude: Longitud del sensor en grados decimales.
        utc_day: Fecha calendario en UTC (``YYYY-MM-DD``).
        variables: Lista ordenada de variables horarias solicitadas a Open-Meteo.
        units: Pares ``(unidad, valor)`` ordenados.
        schema_version: Versión de esquema del formato de caché.
    """

    request_type: WeatherRequestType
    latitude: float
    longitude: float
    utc_day: date
    variables: tuple[str, ...] = DEFAULT_OPEN_METEO_VARIABLES
    units: tuple[tuple[str, str], ...] = DEFAULT_OPEN_METEO_UNITS
    schema_version: str = CACHE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Valida los campos esenciales de la clave de caché."""
        if self.request_type not in ("archive", "forecast"):
            raise ValueError(f"request_type inválido: {self.request_type!r}.")

    def digest(self) -> str:
        """Calcula el hash SHA-256 determinista de la clave de caché."""
        payload = {
            "request_type": self.request_type,
            "latitude": round(float(self.latitude), 5),
            "longitude": round(float(self.longitude), 5),
            "utc_day": self.utc_day.isoformat(),
            "variables": list(self.variables),
            "units": sorted([list(pair) for pair in self.units]),
            "schema_version": self.schema_version,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedWeatherHour:
    """Entrada horaria almacenada en caché junto con su instante de descarga UTC."""

    hour_utc: datetime
    values: dict[str, float | int | None]
    fetched_at_utc: datetime


class WeatherCache(Protocol):
    """Contrato de almacenamiento en caché para respuestas de Open-Meteo."""

    def get_valid_hours(
        self,
        key: WeatherCacheKey,
        requested_hours_utc: Collection[datetime],
        *,
        now_utc: datetime,
        forecast_ttl_minutes: int = DEFAULT_FORECAST_TTL_MINUTES,
    ) -> dict[datetime, CachedWeatherHour]:
        """Recupera las horas vigentes presentes en caché para ``key``."""
        ...

    def put_hours(
        self,
        key: WeatherCacheKey,
        hours: Mapping[datetime, Mapping[str, float | int | None]],
        *,
        fetched_at_utc: datetime,
    ) -> None:
        """Guarda o actualiza bloques horarios en el fichero del día de forma atómica."""
        ...

    def invalidate(self, key: WeatherCacheKey) -> None:
        """Elimina la entrada de caché asociada a ``key`` si existe."""
        ...


def _ensure_utc_datetime(dt: datetime, field_name: str) -> datetime:
    """Comprueba que ``dt`` tiene zona horaria y lo normaliza a UTC."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} debe ser un datetime con zona horaria.")
    return dt.astimezone(timezone.utc)


def _compute_hours_checksum(hours_payload: Mapping[str, Any]) -> str:
    """Calcula el SHA-256 canónico del diccionario ``hours`` para validar integridad."""
    canonical = json.dumps(hours_payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class FileWeatherCache:
    """Caché en disco con un JSON por clave (tipo, coordenadas y día UTC) y escritura atómica.

    Reglas de caducidad (Spec 002 §4.3):
    - ``archive``: no caduca mientras coincidan clave, versión de esquema y checksum.
    - ``forecast``: cada hora guarda ``fetched_at_utc`` y caduca cuando
      ``now_utc - fetched_at_utc >= forecast_ttl_minutes``. Nunca devuelve horas
      caducadas (*stale*) como si fueran vigentes.
    """

    def __init__(self, cache_dir: Path) -> None:
        """Inicializa la caché sobre ``cache_dir``.

        Args:
            cache_dir: Directorio raíz donde se almacenarán los ficheros JSON.
        """
        self._cache_dir: Path = Path(cache_dir)

    @property
    def cache_dir(self) -> Path:
        """Directorio raíz de almacenamiento en disco."""
        return self._cache_dir

    def path_for_key(self, key: WeatherCacheKey) -> Path:
        """Devuelve la ruta del fichero JSON asociado a ``key``."""
        return self._cache_dir / key.request_type / f"{key.digest()}.json"

    def invalidate(self, key: WeatherCacheKey) -> None:
        """Borra el fichero de caché correspondiente a ``key`` si existe."""
        path = self.path_for_key(key)
        try:
            path.unlink()
        except FileNotFoundError:
            return

    def _read_verified_payload(self, key: WeatherCacheKey) -> dict[str, Any] | None:
        """Lee y verifica integridad de clave, esquema y checksum del JSON en disco.

        Raises:
            WeatherCacheError: Si el archivo está corrupto o manipulado (tras
                invalidarlo en disco).
        """
        path = self.path_for_key(key)
        if not path.exists():
            return None

        try:
            raw_text = path.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            self.invalidate(key)
            raise WeatherCacheError(f"Entrada de caché corrupta ({path.name}): {exc}") from exc

        if not isinstance(payload, dict):
            self.invalidate(key)
            raise WeatherCacheError(f"Formato raíz inválido en caché ({path.name}).")

        expected_digest = key.digest()
        hours_obj = payload.get("hours")
        if (
            payload.get("schema_version") != key.schema_version
            or payload.get("key_digest") != expected_digest
            or payload.get("request_type") != key.request_type
            or not isinstance(hours_obj, dict)
        ):
            self.invalidate(key)
            raise WeatherCacheError(
                f"Metadatos o clave inconsistentes en caché ({path.name}); entrada invalidada."
            )

        expected_checksum = _compute_hours_checksum(hours_obj)
        if payload.get("checksum") != expected_checksum:
            self.invalidate(key)
            raise WeatherCacheError(
                f"Checksum inválido en caché ({path.name}); entrada invalidada."
            )

        return payload

    def get_valid_hours(
        self,
        key: WeatherCacheKey,
        requested_hours_utc: Collection[datetime],
        *,
        now_utc: datetime,
        forecast_ttl_minutes: int = DEFAULT_FORECAST_TTL_MINUTES,
    ) -> dict[datetime, CachedWeatherHour]:
        """Devuelve únicamente las horas solicitadas presentes y vigentes en caché.

        Args:
            key: Clave de caché del sensor, tipo y día UTC.
            requested_hours_utc: Horas UTC concretas a consultar.
            now_utc: Instante actual en UTC del reloj inyectado.
            forecast_ttl_minutes: Tiempo de vigencia en minutos para ``forecast``.

        Returns:
            Diccionario ``{hour_utc: CachedWeatherHour}`` solo con entradas vigentes.

        Raises:
            WeatherCacheError: Si el archivo en disco está corrupto (se invalida).
        """
        if forecast_ttl_minutes <= 0:
            raise ValueError("forecast_ttl_minutes debe ser positivo.")
        current_utc = _ensure_utc_datetime(now_utc, "now_utc")
        payload = self._read_verified_payload(key)
        if payload is None:
            return {}

        hours_map: dict[str, Any] = payload["hours"]
        ttl = timedelta(minutes=forecast_ttl_minutes)
        valid: dict[datetime, CachedWeatherHour] = {}

        for raw_hour in requested_hours_utc:
            hour_utc = _ensure_utc_datetime(raw_hour, "requested_hours_utc")
            iso_key = hour_utc.isoformat()
            entry = hours_map.get(iso_key)
            if not isinstance(entry, dict):
                continue

            raw_fetched = entry.get("fetched_at_utc")
            raw_values = entry.get("values")
            if not isinstance(raw_fetched, str) or not isinstance(raw_values, dict):
                self.invalidate(key)
                raise WeatherCacheError(f"Estructura horaria corrupta en caché para {iso_key}.")

            try:
                fetched_at = datetime.fromisoformat(raw_fetched).astimezone(timezone.utc)
            except ValueError as exc:
                self.invalidate(key)
                raise WeatherCacheError(
                    f"Fecha fetched_at_utc inválida en caché para {iso_key}."
                ) from exc

            if key.request_type == "forecast":
                age = current_utc - fetched_at
                if age < timedelta(0) or age >= ttl:
                    # Bloque caducado: jamás se devuelve como vigente.
                    continue

            valid[hour_utc] = CachedWeatherHour(
                hour_utc=hour_utc,
                values=dict(raw_values),
                fetched_at_utc=fetched_at,
            )

        return valid

    def put_hours(
        self,
        key: WeatherCacheKey,
        hours: Mapping[datetime, Mapping[str, float | int | None]],
        *,
        fetched_at_utc: datetime,
    ) -> None:
        """Mezcla las horas indicadas con las existentes del día y escribe atómicamente.

        Escribe primero a un fichero temporal en el mismo directorio, sincroniza a
        disco con ``os.fsync`` y reemplaza el destino con ``os.replace``. Si ocurre
        cualquier fallo durante la escritura, el fichero previo permanece intacto.

        Args:
            key: Clave del fichero JSON diario.
            hours: Mapa ``{hour_utc: {variable: valor}}`` a persistir.
            fetched_at_utc: Instante UTC de descarga del bloque.
        """
        fetched_utc = _ensure_utc_datetime(fetched_at_utc, "fetched_at_utc")
        target_path = self.path_for_key(key)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        existing_hours: dict[str, Any] = {}
        try:
            existing_payload = self._read_verified_payload(key)
            if existing_payload is not None:
                existing_hours = dict(existing_payload["hours"])
        except WeatherCacheError:
            existing_hours = {}

        for raw_hour, values in hours.items():
            hour_utc = _ensure_utc_datetime(raw_hour, "hours")
            if hour_utc.date() != key.utc_day:
                raise ValueError(
                    f"La hora {hour_utc.isoformat()} no pertenece al día UTC {key.utc_day}."
                )
            existing_hours[hour_utc.isoformat()] = {
                "fetched_at_utc": fetched_utc.isoformat(),
                "values": {var: values.get(var) for var in key.variables},
            }

        payload = {
            "schema_version": key.schema_version,
            "key_digest": key.digest(),
            "request_type": key.request_type,
            "utc_day": key.utc_day.isoformat(),
            "latitude": round(float(key.latitude), 5),
            "longitude": round(float(key.longitude), 5),
            "variables": list(key.variables),
            "units": [list(pair) for pair in key.units],
            "checksum": _compute_hours_checksum(existing_hours),
            "hours": existing_hours,
        }

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target_path.parent,
                prefix=f".{target_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(payload, tmp_file, sort_keys=True, separators=(",", ":"))
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, target_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
