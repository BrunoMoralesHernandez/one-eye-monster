"""Tests de la TUI OneEyeMonsterApp (Textual) y composición en main.py (Spec 005 §8.4)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from textual.widgets import DataTable, Input, Static

from one_eye_monster.main import create_app
from one_eye_monster.models.errors import ModelUnavailableError
from one_eye_monster.models.request_validation import MADRID_TZ
from one_eye_monster.tui.app import OneEyeMonsterApp
from one_eye_monster.tui.mocks import MockPredictionService


def test_tui_query_renders_rows_probabilities_delay_warnings_and_preserves_form_on_error() -> None:
    """Test 4 (Spec 005 §8): consulta de 2h en Textual, avisos y panel de error sin borrar datos."""
    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)
    missing_vis_hour = datetime(2026, 7, 15, 10, 0, tzinfo=MADRID_TZ)  # 08:00Z
    unavailable_hour = datetime(2026, 7, 15, 15, 0, tzinfo=MADRID_TZ)  # 13:00Z

    mock_service = MockPredictionService(
        clock=lambda: fixed_now,
        missing_weather_fields={missing_vis_hour: ("visibility_m",)},
        unavailable_weather_hours=[unavailable_hour],
    )
    app = OneEyeMonsterApp(
        service=mock_service,
        supported_sensors=mock_service.supported_sensors,
        default_start="2026-07-15 09:00",
        default_end="2026-07-15 11:00",
    )

    async def _run_scenario() -> None:
        async with app.run_test(size=(120, 40)) as pilot:
            # 1) Consulta válida de 2 horas [09:00, 11:00).
            await pilot.click("#predict-button")
            await pilot.pause()

            assert app.last_error is None
            assert app.last_result is not None
            assert len(app.last_result.points) == 2

            table = app.query_one("#forecast-table", DataTable)
            assert table.row_count == 2

            row0 = table.get_row_at(0)
            row1 = table.get_row_at(1)
            assert "(+02:00)" in str(row0[0])
            assert "(+02:00)" in str(row1[0])
            expected_delay_0 = f"+{app.last_result.points[0].delay_minutes_per_km * 5.0:.1f} min"
            assert str(row0[6]) == expected_delay_0
            assert "[!]" in str(row1[7])
            assert "vis. N/D" in str(row1[7])

            # 1b) Cambiar distancia a 10 km escala la demora mostrada (+XX.X min) sin tocar ML.
            distance_input = app.query_one("#distance-input", Input)
            distance_input.value = "10"
            await pilot.pause(0.25)
            await pilot.click("#predict-button")
            await pilot.pause()

            assert app.last_error is None
            assert app.last_distance_km == 10.0
            expected_delay_10 = f"+{app.last_result.points[0].delay_minutes_per_km * 10.0:.1f} min"
            assert str(table.get_row_at(0)[6]) == expected_delay_10

            # 1c) Distancia inválida (<= 0) muestra error sin borrar el formulario.
            distance_input.value = "0"
            await pilot.pause(0.25)
            await pilot.click("#predict-button")
            await pilot.pause()
            assert app.last_error is not None
            assert distance_input.value == "0"
            distance_input.value = "5"

            warnings_text = str(app.query_one("#warnings-panel", Static).render())
            assert "Visibilidad no publicada" in warnings_text

            # 2) Error de rango inválido (fecha pasada): muestra aviso SIN borrar el formulario.
            start_input = app.query_one("#start-input", Input)
            end_input = app.query_one("#end-input", Input)
            start_input.value = "2026-07-15 07:00"  # 05:00Z < 06:00Z (pasada)
            end_input.value = "2026-07-15 09:00"
            await pilot.pause(0.25)
            await pilot.click("#predict-button")
            await pilot.pause()

            assert app.last_error is not None
            error_panel = app.query_one("#error-panel", Static)
            assert error_panel.has_class("visible")
            assert start_input.value == "2026-07-15 07:00"
            assert end_input.value == "2026-07-15 09:00"

            # 3) Error de clima no disponible (WeatherUnavailableError): sin romper ni borrar datos.
            start_input.value = "2026-07-15 14:00"
            end_input.value = "2026-07-15 16:00"
            await pilot.pause(0.25)
            await pilot.click("#predict-button")
            await pilot.pause()

            assert app.last_error is not None
            assert "meteorológica" in app.last_error.lower()
            assert start_input.value == "2026-07-15 14:00"
            assert end_input.value == "2026-07-15 16:00"

    asyncio.run(_run_scenario())


def test_main_create_app_demo_and_no_silent_fallback_to_mock(tmp_path: Path) -> None:
    """main.create_app soporta --demo y jamás cae silenciosamente al mock si falta el modelo."""
    demo_app = create_app(demo=True)
    assert isinstance(demo_app, OneEyeMonsterApp)

    # Sin artefacto real en un directorio vacío -> ModelUnavailableError (nunca fallback a mock).
    with pytest.raises(ModelUnavailableError):
        create_app(demo=False, base_dir=tmp_path)


def test_main_create_app_composes_real_service_offline(tmp_path: Path) -> None:
    """main.create_app carga ModelArtifact y catálogo una vez y ejecuta consulta offline."""
    from tests.models.test_service import _build_test_artifact_and_catalog

    artifact, _ = _build_test_artifact_and_catalog()
    models_root = tmp_path / "models"
    artifact.save(models_root)

    catalog_path = tmp_path / "data" / "raw" / "pmed_ubicacion.csv"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        "tipo_elem;id;cod_cent;nombre;utm_x;utm_y;longitud;latitud\n"
        'M30;1001;C1;M-30 PK 12.4;"441000,0";"4478000,0";"-3,70";"40,42"\n',
        encoding="utf-8",
    )

    fixed_now = datetime(2026, 7, 15, 6, 0, tzinfo=timezone.utc)

    def _stub_http(url: str) -> dict[str, Any]:
        del url
        return {
            "hourly": {
                "time": ["2026-07-15T07:00", "2026-07-15T08:00"],
                "temperature_2m": [21.0, 22.0],
                "precipitation": [0.0, 0.0],
                "rain": [0.0, 0.0],
                "visibility": [10000.0, 10000.0],
                "wind_speed_10m": [10.0, 11.0],
                "weather_code": [1, 1],
            }
        }

    app = create_app(
        demo=False,
        base_dir=tmp_path,
        http_get=_stub_http,
        clock=lambda: fixed_now,
    )

    async def _run_real() -> None:
        async with app.run_test() as pilot:
            app.query_one("#start-input", Input).value = "2026-07-15 09:00"
            app.query_one("#end-input", Input).value = "2026-07-15 11:00"
            await pilot.click("#predict-button")
            await pilot.pause()

            assert app.last_error is None
            assert app.last_result is not None
            assert app.last_result.model_version == "m30-test-v1"
            assert len(app.last_result.points) == 2

    asyncio.run(_run_real())
