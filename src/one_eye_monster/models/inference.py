"""Motor de inferencia pura para estado de tráfico y demora por kilómetro (Spec 004)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from one_eye_monster.models.artifact import ModelArtifact
from one_eye_monster.models.contracts import TrafficState
from one_eye_monster.models.errors import PredictionError, UnknownSensorError

_ALL_TRAFFIC_STATES: tuple[TrafficState, ...] = (
    TrafficState.FLUIDO,
    TrafficState.MODERADO,
    TrafficState.DENSO,
    TrafficState.RETENCION,
)


@dataclass(frozen=True)
class RawPrediction:
    """Salida pura de ``TrafficPredictor`` para una fila de features.

    Attributes:
        traffic_state: Estado con mayor probabilidad (empate resuelto por menor código).
        state_probabilities: Diccionario independiente con las 4 clases de ``TrafficState``
            cuyos valores finitos en ``[0.0, 1.0]`` suman ``1.0``.
        delay_minutes_per_km: Demora estimada en ``min/km``, truncada a ``>= 0.0``.
    """

    traffic_state: TrafficState
    state_probabilities: dict[TrafficState, float]
    delay_minutes_per_km: float

    def to_dict(self) -> dict[str, Any]:
        """Devuelve la representación de diccionario descrita en el Spec 004 §6."""
        return {
            "traffic_state": self.traffic_state,
            "state_probabilities": dict(self.state_probabilities),
            "delay_minutes_per_km": self.delay_minutes_per_km,
        }


class TrafficPredictor:
    """Ejecuta inferencia pura sobre la matriz de features ya transformada.

    No realiza llamadas a red, no accede a disco ni a caché, no construye calendario
    y no tiene dependencias de la TUI.
    """

    def __init__(self, artifact: ModelArtifact) -> None:
        """Inicializa el predictor a partir de un ``ModelArtifact`` ya cargado.

        Args:
            artifact: Artefacto validado con clasificador, regresor y metadatos.
        """
        self._artifact: ModelArtifact = artifact
        self._feature_names: tuple[str, ...] = tuple(artifact.metadata.feature_names)
        self._supported_sensor_ids: frozenset[int] = frozenset(
            int(s) for s in artifact.metadata.supported_sensor_ids
        )
        self._classifier: Any = artifact.classifier
        self._regressor: Any = artifact.regressor

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Columnas exactas esperadas en la matriz de entrada."""
        return self._feature_names

    @property
    def supported_sensor_ids(self) -> frozenset[int]:
        """Conjunto de sensores M30 soportados por el artefacto."""
        return self._supported_sensor_ids

    @property
    def model_version(self) -> str:
        """Versión del modelo cargado."""
        return self._artifact.metadata.model_version

    def _validate_features(
        self,
        features_df: pd.DataFrame,
        sensor_ids: Sequence[int] | None,
    ) -> None:
        """Valida esquema exacto de columnas, finitud y sensores soportados."""
        if not isinstance(features_df, pd.DataFrame):
            raise PredictionError("TrafficPredictor requiere un pandas.DataFrame como entrada.")

        if list(features_df.columns) != list(self._feature_names):
            raise PredictionError(
                "Las columnas de entrada no coinciden en nombre u orden con feature_names del modelo."
            )

        if sensor_ids is not None:
            if len(sensor_ids) != len(features_df):
                raise PredictionError(
                    "La longitud de sensor_ids debe coincidir con el número de filas de features_df."
                )
            unsupported = sorted(
                {int(s) for s in sensor_ids} - self._supported_sensor_ids
            )
            if unsupported:
                raise UnknownSensorError(
                    f"Sensores no soportados por el modelo cargado: {unsupported}."
                )

        if not features_df.empty:
            arr = features_df.to_numpy(dtype=np.float64, copy=False)
            if not np.all(np.isfinite(arr)):
                raise PredictionError(
                    "La matriz de features contiene valores NaN o infinitos en inferencia."
                )

    def _extract_classifier_classes(self) -> list[int]:
        """Obtiene los códigos enteros ``classes_`` del clasificador cargado."""
        raw_classes = getattr(self._classifier, "classes_", None)
        if raw_classes is None:
            raise PredictionError("El clasificador del artefacto no expone el atributo 'classes_'.")
        return [int(c) for c in raw_classes]

    def predict_batch(
        self,
        features_df: pd.DataFrame,
        *,
        sensor_ids: Sequence[int] | None = None,
    ) -> list[RawPrediction]:
        """Predice estado, 4 probabilidades normalizadas y demora ``>= 0.0`` por fila.

        Args:
            features_df: Matriz de features con las columnas exactas ``feature_names``.
            sensor_ids: Secuencia opcional de ``sensor_id`` para verificar soporte.

        Returns:
            Lista de ``RawPrediction`` alineada posicionalmente con ``features_df``.

        Raises:
            PredictionError: Si las columnas no coinciden, hay ``NaN``/``inf`` en
                entrada o salida, o la suma de probabilidades no es positiva.
            UnknownSensorError: Si algún sensor en ``sensor_ids`` no está soportado.
        """
        self._validate_features(features_df, sensor_ids)
        if features_df.empty:
            return []

        proba_matrix = np.asarray(self._classifier.predict_proba(features_df), dtype=np.float64)
        delay_vector = np.asarray(self._regressor.predict(features_df), dtype=np.float64).ravel()

        if proba_matrix.ndim != 2 or proba_matrix.shape[0] != len(features_df):
            raise PredictionError("Salida de predict_proba con forma incompatible.")
        if delay_vector.shape[0] != len(features_df):
            raise PredictionError("Salida del regresor con longitud incompatible.")

        classifier_classes = self._extract_classifier_classes()
        if proba_matrix.shape[1] != len(classifier_classes):
            raise PredictionError(
                "Número de columnas de predict_proba distinto al de classes_ del clasificador."
            )

        predictions: list[RawPrediction] = []
        for row_idx in range(len(features_df)):
            raw_row = proba_matrix[row_idx]
            if not np.all(np.isfinite(raw_row)) or np.any(raw_row < 0.0):
                raise PredictionError(
                    "El clasificador produjo probabilidades no finitas o negativas."
                )

            # Rellena las 4 clases de TrafficState con 0.0 si faltó alguna en entrenamiento.
            full_probs: dict[TrafficState, float] = {state: 0.0 for state in _ALL_TRAFFIC_STATES}
            for col_idx, cls_code in enumerate(classifier_classes):
                try:
                    state = TrafficState(cls_code)
                except ValueError as exc:
                    raise PredictionError(
                        f"Código de clase desconocido en el clasificador: {cls_code}."
                    ) from exc
                full_probs[state] = float(raw_row[col_idx])

            row_sum = sum(full_probs.values())
            if not math.isfinite(row_sum) or row_sum <= 0.0:
                raise PredictionError(
                    "La suma de probabilidades devuelta por el clasificador no es positiva."
                )

            normalized_probs: dict[TrafficState, float] = {
                state: prob / row_sum for state, prob in full_probs.items()
            }

            max_prob = max(normalized_probs.values())
            best_state = min(
                state for state, prob in normalized_probs.items() if prob == max_prob
            )

            raw_delay = float(delay_vector[row_idx])
            if not math.isfinite(raw_delay):
                raise PredictionError("El regresor produjo una demora no finita (NaN/inf).")
            clipped_delay = max(0.0, raw_delay)

            predictions.append(
                RawPrediction(
                    traffic_state=best_state,
                    state_probabilities=normalized_probs,
                    delay_minutes_per_km=clipped_delay,
                )
            )

        return predictions

    def predict_one(
        self,
        row_df: pd.DataFrame,
        *,
        sensor_id: int | None = None,
    ) -> RawPrediction:
        """Atajo para predecir un DataFrame de una sola fila."""
        if len(row_df) != 1:
            raise PredictionError("predict_one requiere un DataFrame con exactamente 1 fila.")
        sensor_seq = None if sensor_id is None else [sensor_id]
        return self.predict_batch(row_df, sensor_ids=sensor_seq)[0]
