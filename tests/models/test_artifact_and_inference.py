"""Tests de contrato de TrafficPredictor y serialización round-trip de ModelArtifact."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor

from one_eye_monster.models.artifact import (
    CLASSIFIER_FILENAME,
    METADATA_FILENAME,
    EvaluationReport,
    ModelArtifact,
    ModelMetadata,
)
from one_eye_monster.models.contracts import TrafficState
from one_eye_monster.models.errors import (
    ModelUnavailableError,
    PredictionError,
    UnknownSensorError,
)
from one_eye_monster.models.inference import TrafficPredictor


def _sample_metadata(
    *,
    feature_names: list[str] | None = None,
    supported_sensor_ids: list[int] | None = None,
) -> ModelMetadata:
    """Construye un ModelMetadata válido de prueba."""
    return ModelMetadata(
        model_version="m30-test-v1",
        supported_sensor_ids=[1001, 1002] if supported_sensor_ids is None else supported_sensor_ids,
        training_time_range=("2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00+00:00"),
        validation_time_range=("2024-06-01T00:00:00+00:00", "2024-08-01T00:00:00+00:00"),
        test_time_range=("2024-08-01T00:00:00+00:00", "2024-10-01T00:00:00+00:00"),
        feature_names=["f1", "f2"] if feature_names is None else feature_names,
        dataset_fingerprint="abc123fingerprint",
        classification_metrics={"macro_f1": 0.81},
        regression_metrics={"mae_min_per_km": 1.4},
        free_flow_speeds_kmh={1001: 85.0, 1002: 78.0},
    )


def _sample_evaluation() -> EvaluationReport:
    """Construye un EvaluationReport mínimo válido."""
    return EvaluationReport(
        classification_baseline_validation={"macro_f1": 0.2},
        classification_candidates_validation={"dummy": {"macro_f1": 0.5}},
        selected_classifier_name="dummy",
        classification_test={"macro_f1": 0.81, "target_status": "cumple"},
        regression_baseline_validation={"mae_min_per_km": 3.0},
        regression_candidates_validation={"dummy": {"mae_min_per_km": 1.5}},
        selected_regressor_name="dummy",
        regression_test={"mae_min_per_km": 1.4, "target_status": "cumple"},
    )


class _FixedProbaClassifier:
    """Doble de clasificador con probabilidades configurables para probar invariantes."""

    def __init__(self, classes: list[int], proba: np.ndarray) -> None:
        self.classes_ = np.asarray(classes, dtype=np.int64)
        self._proba = np.asarray(proba, dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._proba[: len(X)]


class _FixedRegressor:
    """Doble de regresor con salidas configurables."""

    def __init__(self, values: list[float]) -> None:
        self._values = np.asarray(values, dtype=np.float64)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._values[: len(X)]


def test_traffic_predictor_contract_missing_class_tie_break_and_clipping() -> None:
    """Test 5 (Spec 004 §7): 4 clases sumando 1, argmax determinista, truncado >= 0 y errores."""
    # Clasificador que solo vio clases [1, 2] en entrenamiento (faltan 0 y 3 -> rellenar con 0.0).
    # Fila 0: empate exacto 0.5 vs 0.5 entre MODERADO (1) y DENSO (2) -> gana MODERADO (código menor).
    # Fila 1: regresor predice -1.75 -> debe truncarse a 0.0.
    clf = _FixedProbaClassifier(
        classes=[1, 2],
        proba=np.array([[0.5, 0.5], [0.2, 0.8]]),
    )
    reg = _FixedRegressor(values=[2.4, -1.75])
    artifact = ModelArtifact(
        metadata=_sample_metadata(),
        evaluation=_sample_evaluation(),
        classifier=clf,
        regressor=reg,
    )
    predictor = TrafficPredictor(artifact)

    features = pd.DataFrame({"f1": [1.0, 2.0], "f2": [3.0, 4.0]})
    preds = predictor.predict_batch(features, sensor_ids=[1001, 1002])

    assert len(preds) == 2
    assert preds[0].state_probabilities is not preds[1].state_probabilities

    # Fila 0: 4 claves presentes, 0 y 3 en 0.0, suma 1.0, desempate hacia MODERADO (1).
    assert set(preds[0].state_probabilities.keys()) == set(TrafficState)
    assert preds[0].state_probabilities[TrafficState.FLUIDO] == pytest.approx(0.0)
    assert preds[0].state_probabilities[TrafficState.RETENCION] == pytest.approx(0.0)
    assert sum(preds[0].state_probabilities.values()) == pytest.approx(1.0)
    assert preds[0].traffic_state == TrafficState.MODERADO
    assert preds[0].delay_minutes_per_km == pytest.approx(2.4)

    # Fila 1: DENSO y demora negativa truncada a 0.0.
    assert preds[1].traffic_state == TrafficState.DENSO
    assert preds[1].delay_minutes_per_km == pytest.approx(0.0)

    # Columnas en orden distinto o ausentes -> PredictionError.
    with pytest.raises(PredictionError, match="columnas"):
        predictor.predict_batch(pd.DataFrame({"f2": [3.0], "f1": [1.0]}))

    # Sensor fuera de supported_sensor_ids -> UnknownSensorError.
    with pytest.raises(UnknownSensorError):
        predictor.predict_batch(features.iloc[[0]], sensor_ids=[9999])

    # NaN en matriz de features -> PredictionError.
    with pytest.raises(PredictionError, match="NaN"):
        predictor.predict_batch(pd.DataFrame({"f1": [np.nan], "f2": [1.0]}))

    # Probabilidades con NaN -> PredictionError.
    bad_clf_artifact = ModelArtifact(
        metadata=_sample_metadata(),
        evaluation=_sample_evaluation(),
        classifier=_FixedProbaClassifier(classes=[0, 1], proba=np.array([[np.nan, 0.5]])),
        regressor=_FixedRegressor(values=[1.0]),
    )
    with pytest.raises(PredictionError, match="no finitas"):
        TrafficPredictor(bad_clf_artifact).predict_one(features.iloc[[0]])


def test_model_artifact_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    """Test 6 (Spec 004 §7): round-trip idéntico y ModelUnavailableError ante hash/campo alterado."""
    x_fit = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [0.1, 0.2, 0.3, 0.4]})
    y_cls = np.array([0, 1, 2, 3])
    y_reg = np.array([0.0, 0.5, 1.5, 3.0])

    clf = DummyClassifier(strategy="prior").fit(x_fit, y_cls)
    reg = DummyRegressor(strategy="median").fit(x_fit, y_reg)

    original = ModelArtifact(
        metadata=_sample_metadata(),
        evaluation=_sample_evaluation(),
        classifier=clf,
        regressor=reg,
    )
    saved_dir = original.save(tmp_path)

    reloaded = ModelArtifact.load(saved_dir)
    assert reloaded.metadata.model_version == original.metadata.model_version
    assert reloaded.metadata.feature_names == original.metadata.feature_names
    assert reloaded.metadata.free_flow_speeds_kmh == original.metadata.free_flow_speeds_kmh
    assert reloaded.evaluation == original.evaluation

    pred_before = TrafficPredictor(original).predict_batch(x_fit)
    pred_after = TrafficPredictor(reloaded).predict_batch(x_fit)
    assert pred_before == pred_after

    # 1) Alterar un byte del archivo classifier.joblib -> ModelUnavailableError por SHA-256.
    clf_bin = saved_dir / CLASSIFIER_FILENAME
    original_bytes = clf_bin.read_bytes()
    clf_bin.write_bytes(original_bytes + b"tampered")
    with pytest.raises(ModelUnavailableError, match="SHA-256"):
        ModelArtifact.load(saved_dir)
    clf_bin.write_bytes(original_bytes)

    # 2) Eliminar campo obligatorio de metadata.json -> ModelUnavailableError.
    meta_path = saved_dir / METADATA_FILENAME
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta_json["dataset_fingerprint"]
    meta_path.write_text(json.dumps(meta_json), encoding="utf-8")
    with pytest.raises(ModelUnavailableError, match="dataset_fingerprint"):
        ModelArtifact.load(saved_dir)
