"""Excepciones de dominio para el servicio de predicción de tráfico."""

from __future__ import annotations


class PredictionError(Exception):
    """Error base del servicio de predicción."""


class InvalidForecastRequestError(PredictionError):
    """Fechas sin zona, no alineadas a hora, pasadas, invertidas o con cambio DST inválido."""


class UnknownSensorError(PredictionError):
    """El sensor_id no existe en el catálogo o no está soportado por el modelo cargado."""


class WeatherUnavailableError(PredictionError):
    """Falta previsión meteorológica vigente para alguna de las horas solicitadas."""


class ModelUnavailableError(PredictionError):
    """El artefacto del modelo no se puede cargar o es incompatible."""
