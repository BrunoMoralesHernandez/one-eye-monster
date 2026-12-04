"""Validación temporal y normalización UTC de peticiones de predicción."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from one_eye_monster.models.contracts import ForecastRequest
from one_eye_monster.models.errors import InvalidForecastRequestError

MADRID_TZ: ZoneInfo = ZoneInfo("Europe/Madrid")
_ONE_HOUR: timedelta = timedelta(hours=1)

Clock = Callable[[], datetime]


def _default_utc_clock() -> datetime:
    """Devuelve el instante actual en UTC."""
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class ValidatedForecastRequest:
    """Representación validada y normalizada a UTC de una ``ForecastRequest``.

    Attributes:
        sensor_id: Identificador entero del sensor M30 solicitado.
        start_utc: Inicio del intervalo en UTC (incluido).
        end_utc: Fin del intervalo en UTC (excluido).
        hours_utc: Secuencia ordenada de horas UTC dentro de ``[start_utc, end_utc)``.
        validated_at_utc: Instante UTC proporcionado por el reloj al validar la petición.
    """

    sensor_id: int
    start_utc: datetime
    end_utc: datetime
    hours_utc: tuple[datetime, ...]
    validated_at_utc: datetime


def _validate_and_convert_to_utc(value: datetime, field_name: str) -> datetime:
    """Valida una fecha-hora aware, sin huecos DST y alineada a hora en punto UTC.

    Args:
        value: Instante a validar.
        field_name: Nombre del campo para los mensajes de error.

    Returns:
        Instante equivalente normalizado a ``timezone.utc``.

    Raises:
        InvalidForecastRequestError: Si el valor no es un ``datetime`` con zona,
            corresponde a una hora local inexistente (salto DST de primavera) o no
            está alineado a hora exacta en UTC.
    """
    if not isinstance(value, datetime):
        raise InvalidForecastRequestError(f"{field_name} debe ser una instancia de datetime.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise InvalidForecastRequestError(
            f"{field_name} debe incluir zona horaria explícita (no se admiten fechas naive)."
        )

    utc_dt = value.astimezone(timezone.utc)
    roundtrip = utc_dt.astimezone(value.tzinfo)
    if roundtrip.replace(tzinfo=None) != value.replace(tzinfo=None):
        raise InvalidForecastRequestError(
            f"{field_name} ({value.isoformat()}) corresponde a una hora local "
            "inexistente por cambio de hora (DST)."
        )

    if utc_dt.minute != 0 or utc_dt.second != 0 or utc_dt.microsecond != 0:
        raise InvalidForecastRequestError(
            f"{field_name} debe corresponder a una hora en punto en UTC "
            "(minutos, segundos y microsegundos iguales a 0)."
        )

    return utc_dt


def validate_forecast_request(
    request: ForecastRequest,
    *,
    clock: Clock | None = None,
) -> ValidatedForecastRequest:
    """Valida una ``ForecastRequest`` y construye su rejilla horaria en UTC.

    Aplica las reglas del Spec 001:
    - Intervalo semiabierto ``[start_at, end_at)``.
    - Zona horaria obligatoria (rechaza ``datetime`` *naive*).
    - Rechazo de horas locales inexistentes (salto de primavera) y respeto explícito
      de ``fold`` en horas ambiguas (cambio de otoño).
    - Horas en punto en UTC (sin redondeo silencioso).
    - ``start_at < end_at`` y ``start_at`` estrictamente posterior al reloj inyectado.

    Args:
        request: Petición recibida por el servicio de predicción.
        clock: Función sin argumentos que devuelve la fecha-hora actual con zona.
            Si es ``None``, utiliza ``datetime.now(timezone.utc)``.

    Returns:
        Petición validada con extremos y rejilla horaria en UTC.

    Raises:
        InvalidForecastRequestError: Si la petición incumple cualquiera de las reglas.
        ValueError: Si el reloj inyectado devuelve un ``datetime`` sin zona horaria.
    """
    if not isinstance(request, ForecastRequest):
        raise InvalidForecastRequestError("La petición debe ser una instancia de ForecastRequest.")

    if isinstance(request.sensor_id, bool) or not isinstance(request.sensor_id, int):
        raise InvalidForecastRequestError("sensor_id debe ser un entero.")

    start_utc = _validate_and_convert_to_utc(request.start_at, "start_at")
    end_utc = _validate_and_convert_to_utc(request.end_at, "end_at")

    active_clock = _default_utc_clock if clock is None else clock
    now = active_clock()
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("El reloj inyectado debe devolver un datetime con zona horaria.")
    now_utc = now.astimezone(timezone.utc)

    if start_utc >= end_utc:
        raise InvalidForecastRequestError(
            "start_at debe ser estrictamente anterior a end_at en el intervalo [start_at, end_at)."
        )

    if start_utc <= now_utc:
        raise InvalidForecastRequestError(
            "start_at debe ser estrictamente posterior al instante actual."
        )

    total_hours = int((end_utc - start_utc) // _ONE_HOUR)
    hours_utc = tuple(start_utc + timedelta(hours=offset) for offset in range(total_hours))

    return ValidatedForecastRequest(
        sensor_id=request.sensor_id,
        start_utc=start_utc,
        end_utc=end_utc,
        hours_utc=hours_utc,
        validated_at_utc=now_utc,
    )


class ForecastRequestValidator:
    """Validador reutilizable de ``ForecastRequest`` con reloj inyectable."""

    def __init__(self, clock: Clock | None = None) -> None:
        """Inicializa el validador con un reloj opcional.

        Args:
            clock: Proveedor de fecha-hora actual con zona horaria.
        """
        self._clock: Clock = _default_utc_clock if clock is None else clock

    def validate(self, request: ForecastRequest) -> ValidatedForecastRequest:
        """Valida ``request`` utilizando el reloj configurado.

        Args:
            request: Petición de predicción a validar.

        Returns:
            Instancia de ``ValidatedForecastRequest`` normalizada a UTC.

        Raises:
            InvalidForecastRequestError: Si la petición es inválida.
        """
        return validate_forecast_request(request, clock=self._clock)
