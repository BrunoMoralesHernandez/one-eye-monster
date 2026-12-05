"""Interfaz interactiva de consola (TUI) en Textual y Rich para O.N.E. E.Y.E. M.O.N.S.T.E.R."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import ClassVar

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Select, Static

from one_eye_monster.models.contracts import (
    ForecastPoint,
    ForecastRequest,
    ForecastResult,
    PredictionService,
    TrafficState,
    WeatherSummary,
)
from one_eye_monster.models.errors import InvalidForecastRequestError, PredictionError
from one_eye_monster.models.request_validation import MADRID_TZ

DEFAULT_SEGMENT_DISTANCE_KM: float = 5.0

TRAFFIC_STATE_LABELS: dict[TrafficState, str] = {
    TrafficState.FLUIDO: "Fluido",
    TrafficState.MODERADO: "Moderado",
    TrafficState.DENSO: "Denso",
    TrafficState.RETENCION: "Retención",
}

TRAFFIC_STATE_STYLES: dict[TrafficState, str] = {
    TrafficState.FLUIDO: "bold green",
    TrafficState.MODERADO: "bold yellow",
    TrafficState.DENSO: "bold dark_orange",
    TrafficState.RETENCION: "bold red",
}

WARNING_MESSAGES: dict[str, str] = {
    "weather_temperature_missing": (
        "Temperatura no publicada; se usó el valor imputado del modelo."
    ),
    "weather_precipitation_missing": (
        "Precipitación no publicada; se usó el valor imputado del modelo."
    ),
    "weather_rain_missing": "Lluvia no publicada; se usó el valor imputado del modelo.",
    "weather_visibility_missing": (
        "Visibilidad no publicada; se usó el valor imputado del modelo."
    ),
    "weather_wind_speed_missing": (
        "Viento no publicado; se usó el valor imputado del modelo."
    ),
    "weather_code_missing": (
        "Código meteorológico no publicado; se usó la categoría de ausente."
    ),
}


def parse_madrid_datetime(raw_value: str, field_label: str) -> datetime:
    """Interpreta una fecha-hora introducida por el usuario en ``Europe/Madrid``.

    Acepta ``YYYY-MM-DD HH:MM`` o ISO-8601 (con o sin desplazamiento explícito
    ``+01:00`` / ``+02:00`` / ``Z``). Si no incluye zona horaria, se interpreta en
    ``Europe/Madrid``.

    Args:
        raw_value: Texto introducido en el campo de formulario.
        field_label: Nombre legible del campo para mensajes de error.

    Returns:
        Instante ``datetime`` con zona horaria explícita.

    Raises:
        InvalidForecastRequestError: Si el texto está vacío o tiene formato inválido.
    """
    cleaned = raw_value.strip()
    if not cleaned:
        raise InvalidForecastRequestError(
            f"Debe indicar {field_label} con formato YYYY-MM-DD HH:MM (Europe/Madrid)."
        )

    normalized = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise InvalidForecastRequestError(
            f"Formato de fecha inválido en {field_label}: '{cleaned}'. "
            "Use YYYY-MM-DD HH:MM (opcionalmente con +01:00 o +02:00)."
        ) from exc

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=MADRID_TZ)
    return parsed


def parse_segment_distance_km(raw_value: str) -> float:
    """Interpreta la distancia del tramo en km introducida por el usuario.

    Args:
        raw_value: Texto numérico positivo (acepta punto o coma decimal).

    Returns:
        Distancia en kilómetros estrictamente mayor que ``0.0``.

    Raises:
        InvalidForecastRequestError: Si está vacío, no es numérico o es ``<= 0``.
    """
    cleaned = raw_value.strip().replace(",", ".")
    if not cleaned:
        raise InvalidForecastRequestError(
            "Debe indicar la distancia del tramo en km (mayor que 0)."
        )
    try:
        distance = float(cleaned)
    except ValueError as exc:
        raise InvalidForecastRequestError(
            f"Distancia inválida: '{raw_value.strip()}'. Introduzca un número positivo en km."
        ) from exc

    if not math.isfinite(distance) or distance <= 0.0:
        raise InvalidForecastRequestError(
            "La distancia del tramo en km debe ser un número finito mayor que 0."
        )
    return distance


def format_delay_minutes(delay_minutes_per_km: float, distance_km: float) -> str:
    """Formatea la demora estimada sobre un tramo de ``distance_km`` como ``+X.X min``."""
    total_minutes = max(0.0, delay_minutes_per_km * distance_km)
    return f"+{total_minutes:.1f} min"


def format_madrid_hour_with_offset(ts: datetime) -> str:
    """Formatea un instante en hora local ``Europe/Madrid`` mostrando el offset explícito."""
    local_dt = ts.astimezone(MADRID_TZ)
    offset = local_dt.strftime("%z")
    formatted_offset = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset
    return f"{local_dt.strftime('%Y-%m-%d %H:%M')} ({formatted_offset})"


def format_weather_summary(summary: WeatherSummary, has_warnings: bool) -> str:
    """Formatea un resumen meteorológico compacto para la tabla horaria."""
    temp_str = f"{summary.temperature_c:.1f} °C" if summary.temperature_c is not None else "N/D"
    precip_str = (
        f"{summary.precipitation_mm:.1f} mm" if summary.precipitation_mm is not None else "N/D"
    )
    vis_str = (
        f"vis. {summary.visibility_m:.0f} m" if summary.visibility_m is not None else "vis. N/D"
    )
    suffix = " [!]" if has_warnings else ""
    return f"{temp_str}, {precip_str}, {vis_str}{suffix}"


def format_warnings_block(points: tuple[ForecastPoint, ...]) -> str:
    """Genera las líneas de aviso legibles para todos los puntos con ``warnings``."""
    lines: list[str] = []
    for point in points:
        if not point.warnings:
            continue
        local_hour = point.timestamp.astimezone(MADRID_TZ).strftime("%H:%M")
        for code in point.warnings:
            message = WARNING_MESSAGES.get(code, f"Aviso de calidad: {code}.")
            lines.append(f"[!] {local_hour} — {message}")
    return "\n".join(lines)


class OneEyeMonsterApp(App[None]):
    """Aplicación TUI desacoplada que consume exclusivamente ``PredictionService``."""

    TITLE = "O.N.E. E.Y.E. M.O.N.S.T.E.R."
    SUB_TITLE = "Predicción de tráfico y demoras en la M-30 (Madrid)"

    CSS = """
    Screen {
        layout: vertical;
        padding: 0 1;
    }

    #form-box {
        height: auto;
        border: round $primary;
        padding: 0 1;
        margin-bottom: 0;
    }

    .form-row {
        height: 3;
        margin-bottom: 0;
    }

    .field-label {
        width: 28;
        content-align: left middle;
        padding-right: 1;
    }

    #sensor-select, #start-input, #end-input {
        width: 1fr;
    }

    #distance-input {
        width: 14;
        margin-right: 1;
    }

    #error-panel {
        color: $error;
        background: $error-darken-3;
        padding: 0 1;
        margin-bottom: 0;
        height: auto;
        display: none;
    }

    #error-panel.visible {
        display: block;
    }

    #result-header {
        text-style: bold;
        color: $accent;
        margin-bottom: 0;
        height: auto;
    }

    #forecast-table {
        height: 1fr;
        min-height: 4;
    }

    #warnings-panel {
        color: $warning;
        margin-top: 0;
        height: auto;
    }
    """

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("ctrl+q", "quit", "Salir"),
        ("ctrl+r", "run_query", "Consultar"),
    ]

    def __init__(
        self,
        *,
        service: PredictionService,
        supported_sensors: tuple[tuple[int, str], ...],
        default_start: str = "",
        default_end: str = "",
        default_distance_km: float = DEFAULT_SEGMENT_DISTANCE_KM,
    ) -> None:
        """Inicializa la TUI con el contrato de servicio y la lista inmutable de sensores.

        Args:
            service: Implementación de ``PredictionService`` (real o mock).
            supported_sensors: Tupla ``(sensor_id, sensor_name)`` de sensores disponibles.
            default_start: Valor inicial opcional para el campo de inicio.
            default_end: Valor inicial opcional para el campo de fin (excluido).
            default_distance_km: Distancia de tramo M-30 en km para mostrar ``+XX min``.
        """
        super().__init__()
        self._service: PredictionService = service
        self._supported_sensors: tuple[tuple[int, str], ...] = tuple(supported_sensors)
        self._default_start: str = default_start
        self._default_end: str = default_end
        self._default_distance_km: float = float(default_distance_km)
        self.last_result: ForecastResult | None = None
        self.last_distance_km: float = self._default_distance_km
        self.last_error: str | None = None

    def compose(self) -> ComposeResult:
        """Construye la jerarquía de widgets de la pantalla principal."""
        yield Header()

        options: list[tuple[str, int]] = [
            (f"{sensor_id} — {sensor_name}", sensor_id)
            for sensor_id, sensor_name in self._supported_sensors
        ]
        initial_sensor: int | object = (
            self._supported_sensors[0][0] if self._supported_sensors else Select.BLANK
        )

        with Vertical(id="form-box"):
            with Horizontal(classes="form-row"):
                yield Label("Sensor M-30:", classes="field-label")
                yield Select(
                    options,
                    value=initial_sensor,
                    allow_blank=not bool(options),
                    prompt="Seleccione un sensor M-30",
                    id="sensor-select",
                )
            with Horizontal(classes="form-row"):
                yield Label("Inicio [incluido, Madrid]:", classes="field-label")
                yield Input(
                    value=self._default_start,
                    placeholder="YYYY-MM-DD HH:MM (Europe/Madrid)",
                    id="start-input",
                )
            with Horizontal(classes="form-row"):
                yield Label("Fin [excluido, Madrid]:", classes="field-label")
                yield Input(
                    value=self._default_end,
                    placeholder="YYYY-MM-DD HH:MM (Europe/Madrid)",
                    id="end-input",
                )
            with Horizontal(classes="form-row"):
                yield Label("Distancia M-30 (km):", classes="field-label")
                yield Input(
                    value=f"{self._default_distance_km:g}",
                    placeholder="km (ej. 5)",
                    id="distance-input",
                )
                yield Button("Consultar predicción", id="predict-button", variant="primary")

        yield Static("", id="error-panel")
        yield Static(
            "Seleccione un sensor y una franja horaria futura para consultar.",
            id="result-header",
        )
        yield DataTable(id="forecast-table")
        yield Static("", id="warnings-panel")
        yield Footer()

    def on_mount(self) -> None:
        """Configura las columnas de la tabla horaria al montar la pantalla."""
        table = self.query_one("#forecast-table", DataTable)
        table.add_columns(
            "Hora local (Madrid)",
            "Estado",
            "Fluido",
            "Moderado",
            "Denso",
            "Retención",
            "Demora (+min)",
            "Clima / Avisos",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Ejecuta la consulta al pulsar el botón principal."""
        if event.button.id == "predict-button":
            self.action_run_query()

    def action_run_query(self) -> None:
        """Construye ``ForecastRequest``, llama al servicio y renderiza resultado o error."""
        sensor_select = self.query_one("#sensor-select", Select)
        start_input = self.query_one("#start-input", Input)
        end_input = self.query_one("#end-input", Input)
        distance_input = self.query_one("#distance-input", Input)

        try:
            selected_value = sensor_select.value
            if selected_value is Select.BLANK or not isinstance(selected_value, int):
                raise InvalidForecastRequestError("Debe seleccionar un sensor M-30 válido.")

            start_at = parse_madrid_datetime(start_input.value, "la fecha de inicio")
            end_at = parse_madrid_datetime(end_input.value, "la fecha de fin")
            distance_km = parse_segment_distance_km(distance_input.value)

            request = ForecastRequest(
                sensor_id=selected_value,
                start_at=start_at,
                end_at=end_at,
            )
            result = self._service.predict(request)
        except PredictionError as exc:
            self._show_error(str(exc))
            return

        self._render_result(result, distance_km)

    def _show_error(self, message: str) -> None:
        """Muestra el mensaje de error sin borrar ni alterar los campos del formulario."""
        self.last_error = message
        error_panel = self.query_one("#error-panel", Static)
        error_panel.update(f"Error: {message}")
        error_panel.add_class("visible")

    def _render_result(self, result: ForecastResult, distance_km: float) -> None:
        """Renderiza cabecera, tabla horaria y avisos de calidad de un ``ForecastResult``."""
        self.last_result = result
        self.last_distance_km = distance_km
        self.last_error = None

        error_panel = self.query_one("#error-panel", Static)
        error_panel.update("")
        error_panel.remove_class("visible")

        generated_utc = result.generated_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%MZ")
        header_text = (
            f"Sensor: {result.sensor_id} — {result.sensor_name} | "
            f"Tramo: {distance_km:g} km | "
            f"Modelo: {result.model_version} | Generado: {generated_utc}"
        )
        self.query_one("#result-header", Static).update(header_text)

        table = self.query_one("#forecast-table", DataTable)
        table.clear(columns=False)

        for point in result.points:
            state_label = Text(
                TRAFFIC_STATE_LABELS[point.traffic_state],
                style=TRAFFIC_STATE_STYLES[point.traffic_state],
            )
            probs = point.state_probabilities
            table.add_row(
                format_madrid_hour_with_offset(point.timestamp),
                state_label,
                f"{probs[TrafficState.FLUIDO] * 100:.0f}%",
                f"{probs[TrafficState.MODERADO] * 100:.0f}%",
                f"{probs[TrafficState.DENSO] * 100:.0f}%",
                f"{probs[TrafficState.RETENCION] * 100:.0f}%",
                format_delay_minutes(point.delay_minutes_per_km, distance_km),
                format_weather_summary(point.weather_summary, bool(point.warnings)),
            )

        warnings_text = format_warnings_block(result.points)
        self.query_one("#warnings-panel", Static).update(warnings_text)
