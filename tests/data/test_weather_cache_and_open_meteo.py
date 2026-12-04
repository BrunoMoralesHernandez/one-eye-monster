"""Tests de caché en disco y cliente Open-Meteo sin llamadas reales a red (Spec 002 §7.8)."""

from __future__ import annotations

import os
import urllib.parse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from one_eye_monster.data.open_meteo import OpenMeteoClient, OpenMeteoClientError
from one_eye_monster.data.weather_cache import (
    FileWeatherCache,
    WeatherCacheError,
    WeatherCacheKey,
)


def _build_hourly_response(start_hour: datetime, end_hour: datetime, *, temp_offset: float = 0.0) -> dict[str, Any]:
    """Genera una respuesta JSON realista de Open-Meteo para [start_hour, end_hour]."""
    hours: list[datetime] = []
    cur = start_hour
    while cur <= end_hour:
        hours.append(cur)
        cur += timedelta(hours=1)

    return {
        "hourly": {
            "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
            "temperature_2m": [15.0 + h.hour + temp_offset for h in hours],
            "precipitation": [0.0 for _ in hours],
            "rain": [0.0 for _ in hours],
            "visibility": [10000.0 for _ in hours],
            "wind_speed_10m": [12.0 for _ in hours],
            "weather_code": [1 for _ in hours],
        }
    }


def _parse_requested_range(url: str) -> tuple[datetime, datetime]:
    """Extrae start_hour y end_hour UTC desde una URL construida por OpenMeteoClient."""
    parsed = urllib.parse.urlparse(url)
    params = urllib.parse.parse_qs(parsed.query)
    start_dt = datetime.fromisoformat(params["start_hour"][0]).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(params["end_hour"][0]).replace(tzinfo=timezone.utc)
    return start_dt, end_dt


def test_cache_hit_makes_zero_http_calls_and_overlapping_fetches_only_missing(
    tmp_path: Path,
) -> None:
    """Test 8 (parte 1): hit vigente hace 0 HTTP; solapamiento solo pide horas faltantes."""
    calls: list[tuple[datetime, datetime]] = []

    def _stub_http(url: str) -> dict[str, Any]:
        start_h, end_h = _parse_requested_range(url)
        calls.append((start_h, end_h))
        return _build_hourly_response(start_h, end_h)

    now = datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)
    cache = FileWeatherCache(tmp_path / "weather_cache")
    client = OpenMeteoClient(cache=cache, http_get=_stub_http, clock=lambda: now)

    h09 = datetime(2026, 7, 15, 9, 0, tzinfo=timezone.utc)
    h10 = datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc)
    h11 = datetime(2026, 7, 15, 11, 0, tzinfo=timezone.utc)

    # 1) Primera consulta [09:00, 11:00) -> 1 petición HTTP por 09:00..10:00.
    df1 = client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=[h09, h10])
    assert len(df1) == 2
    assert calls == [(h09, h10)]

    # 2) Segunda consulta idéntica dentro del TTL -> 0 peticiones HTTP nuevas.
    df2 = client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=[h09, h10])
    assert len(df2) == 2
    assert len(calls) == 1

    # 3) Tercera consulta solapada [10:00, 12:00) -> reutiliza 10:00 y solo pide 11:00.
    df3 = client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=[h10, h11])
    assert len(df3) == 2
    assert calls == [(h09, h10), (h11, h11)]

    # Un único fichero JSON para ese sensor, día y tipo forecast.
    forecast_files = list((tmp_path / "weather_cache" / "forecast").glob("*.json"))
    assert len(forecast_files) == 1


def test_archive_and_forecast_have_distinct_keys_and_ttl_rules(tmp_path: Path) -> None:
    """Test 8 (parte 2): archive y forecast usan claves distintas; archive no caduca, forecast sí."""
    current_time = [datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)]
    temp_offset = [0.0]
    http_calls: list[str] = []
    fail_network = [False]

    def _stub_http(url: str) -> dict[str, Any]:
        http_calls.append(url)
        if fail_network[0]:
            raise ConnectionError("Sin conexión a Internet")
        start_h, end_h = _parse_requested_range(url)
        return _build_hourly_response(start_h, end_h, temp_offset=temp_offset[0])

    cache = FileWeatherCache(tmp_path / "weather_cache")
    client = OpenMeteoClient(
        cache=cache,
        http_get=_stub_http,
        clock=lambda: current_time[0],
        forecast_ttl_minutes=15,
    )

    h09 = datetime(2026, 7, 15, 9, 0, tzinfo=timezone.utc)
    key_archive = WeatherCacheKey(
        request_type="archive", latitude=40.42, longitude=-3.70, utc_day=date(2026, 7, 15)
    )
    key_forecast = WeatherCacheKey(
        request_type="forecast", latitude=40.42, longitude=-3.70, utc_day=date(2026, 7, 15)
    )
    assert key_archive.digest() != key_forecast.digest()

    # Descargar archive y forecast a las 08:00.
    client.fetch_archive(latitude=40.42, longitude=-3.70, hours_utc=[h09])
    client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=[h09])
    assert len(http_calls) == 2

    # Avanzar 3 días: archive sigue vigente (0 llamadas HTTP), forecast caducó.
    current_time[0] = datetime(2026, 7, 18, 8, 0, tzinfo=timezone.utc)
    fail_network[0] = True

    archive_hit = client.fetch_archive(latitude=40.42, longitude=-3.70, hours_utc=[h09])
    assert len(archive_hit) == 1
    assert len(http_calls) == 2

    # Forecast caducado con red caída -> DEBE fallar, nunca devolver datos stale.
    with pytest.raises(OpenMeteoClientError):
        client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=[h09])

    # Con red restaurada, forecast renueva el bloque caducado con los valores nuevos.
    fail_network[0] = False
    temp_offset[0] = 5.0
    refreshed = client.fetch_forecast(latitude=40.42, longitude=-3.70, hours_utc=[h09])
    assert refreshed.loc[0, "temperature_c"] == pytest.approx(15.0 + 9 + 5.0)


def test_atomic_write_preserves_previous_file_on_mid_write_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 8 (parte 3): una escritura a medias nunca corrompe el archivo JSON anterior."""
    cache = FileWeatherCache(tmp_path / "weather_cache")
    key = WeatherCacheKey(
        request_type="forecast",
        latitude=40.42,
        longitude=-3.70,
        utc_day=date(2026, 7, 15),
    )
    t0 = datetime(2026, 7, 15, 8, 0, tzinfo=timezone.utc)
    h09 = datetime(2026, 7, 15, 9, 0, tzinfo=timezone.utc)
    h10 = datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc)

    cache.put_hours(
        key,
        {h09: {"temperature_2m": 21.0, "precipitation": 0.0, "rain": 0.0, "visibility": 10000.0, "wind_speed_10m": 9.0, "weather_code": 1}},
        fetched_at_utc=t0,
    )
    target = cache.path_for_key(key)
    original_bytes = target.read_bytes()

    def _failing_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("Fallo simulado a mitad de escritura atómica")

    monkeypatch.setattr(os, "replace", _failing_replace)

    with pytest.raises(OSError, match="Fallo simulado"):
        cache.put_hours(
            key,
            {h10: {"temperature_2m": 22.0}},
            fetched_at_utc=t0,
        )

    # El archivo original permanece intacto y no quedan temporales huérfanos.
    assert target.read_bytes() == original_bytes
    assert list(target.parent.glob("*.tmp")) == []

    recovered = cache.get_valid_hours(key, [h09], now_utc=t0 + timedelta(minutes=5))
    assert recovered[h09].values["temperature_2m"] == 21.0


def test_corrupted_cache_file_is_invalidated_and_raises_error(tmp_path: Path) -> None:
    """Un JSON corrupto en caché se invalida y lanza WeatherCacheError explícito."""
    cache = FileWeatherCache(tmp_path / "weather_cache")
    key = WeatherCacheKey(
        request_type="archive",
        latitude=40.42,
        longitude=-3.70,
        utc_day=date(2026, 7, 15),
    )
    path = cache.path_for_key(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{corrupto_json", encoding="utf-8")

    with pytest.raises(WeatherCacheError):
        cache.get_valid_hours(
            key,
            [datetime(2026, 7, 15, 9, 0, tzinfo=timezone.utc)],
            now_utc=datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc),
        )

    assert not path.exists()
