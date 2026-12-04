"""Serialización, metadatos, informe de evaluación y validación de artefactos ML (Spec 004)."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from one_eye_monster.models.errors import ModelUnavailableError

ARTIFACT_SCHEMA_VERSION: str = "1"
CLASSIFIER_FILENAME: str = "classifier.joblib"
REGRESSOR_FILENAME: str = "regressor.joblib"
FEATURE_PIPELINE_FILENAME: str = "feature_pipeline.joblib"
METADATA_FILENAME: str = "metadata.json"
EVALUATION_FILENAME: str = "evaluation.json"

DEFAULT_CLASSIFICATION_THRESHOLDS: dict[str, str] = {
    "Fluido": "< 25",
    "Moderado": "25-49",
    "Denso": "50-74",
    "Retencion": ">= 75",
}

DEFAULT_WEATHER_SOURCES: list[str] = [
    "madrid_municipal",
    "open_meteo",
]

_REQUIRED_METADATA_FIELDS: tuple[str, ...] = (
    "schema_version",
    "model_version",
    "supported_sensor_ids",
    "training_time_range",
    "validation_time_range",
    "test_time_range",
    "timezone",
    "traffic_temporal_resolution",
    "source_temporal_resolution",
    "reference_length_km",
    "classification_thresholds",
    "feature_names",
    "dataset_fingerprint",
    "weather_sources",
    "dependency_versions",
    "classification_metrics",
    "regression_metrics",
    "free_flow_speeds_kmh",
    "artifact_hashes",
)


def compute_sha256(file_path: Path, *, chunk_bytes: int = 65_536) -> str:
    """Calcula la huella SHA-256 hexadecimal de un fichero local."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_dependency_versions() -> dict[str, str]:
    """Recoge las versiones activas del stack científico para trazabilidad del artefacto."""
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import xgboost

        versions["xgboost"] = xgboost.__version__
    except ImportError:
        versions["xgboost"] = "not_installed"
    return versions


@dataclass(frozen=True)
class ModelMetadata:
    """Metadatos obligatorios versionados de un artefacto de modelo (Spec 004 §4.4)."""

    model_version: str
    supported_sensor_ids: list[int]
    training_time_range: tuple[str, str]
    validation_time_range: tuple[str, str]
    test_time_range: tuple[str, str]
    feature_names: list[str]
    dataset_fingerprint: str
    classification_metrics: dict[str, float]
    regression_metrics: dict[str, float]
    free_flow_speeds_kmh: dict[int, float]
    artifact_hashes: dict[str, str] = field(default_factory=dict)
    dependency_versions: dict[str, str] = field(default_factory=collect_dependency_versions)
    weather_sources: list[str] = field(default_factory=lambda: list(DEFAULT_WEATHER_SOURCES))
    classification_thresholds: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_CLASSIFICATION_THRESHOLDS)
    )
    timezone: str = "Europe/Madrid"
    traffic_temporal_resolution: str = "1h"
    source_temporal_resolution: str = "15min"
    reference_length_km: float = 1.0
    schema_version: str = ARTIFACT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serializa los metadatos a un diccionario compatible con JSON."""
        return {
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "supported_sensor_ids": [int(s) for s in self.supported_sensor_ids],
            "training_time_range": list(self.training_time_range),
            "validation_time_range": list(self.validation_time_range),
            "test_time_range": list(self.test_time_range),
            "timezone": self.timezone,
            "traffic_temporal_resolution": self.traffic_temporal_resolution,
            "source_temporal_resolution": self.source_temporal_resolution,
            "reference_length_km": float(self.reference_length_km),
            "classification_thresholds": dict(self.classification_thresholds),
            "feature_names": list(self.feature_names),
            "dataset_fingerprint": self.dataset_fingerprint,
            "weather_sources": list(self.weather_sources),
            "dependency_versions": dict(self.dependency_versions),
            "classification_metrics": {
                str(k): float(v) for k, v in self.classification_metrics.items()
            },
            "regression_metrics": {str(k): float(v) for k, v in self.regression_metrics.items()},
            "free_flow_speeds_kmh": {
                str(int(k)): float(v) for k, v in self.free_flow_speeds_kmh.items()
            },
            "artifact_hashes": dict(self.artifact_hashes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelMetadata:
        """Valida y reconstruye ``ModelMetadata`` desde un JSON de artefacto.

        Raises:
            ModelUnavailableError: Si falta algún campo obligatorio o la versión de
                esquema es incompatible.
        """
        if not isinstance(payload, dict):
            raise ModelUnavailableError("metadata.json debe contener un objeto JSON válido.")

        missing = [field_name for field_name in _REQUIRED_METADATA_FIELDS if field_name not in payload]
        if missing:
            raise ModelUnavailableError(
                f"Faltan campos obligatorios en ModelMetadata: {missing}."
            )

        if payload["schema_version"] != ARTIFACT_SCHEMA_VERSION:
            raise ModelUnavailableError(
                f"Versión de esquema de artefacto incompatible: {payload['schema_version']!r} "
                f"(esperada {ARTIFACT_SCHEMA_VERSION!r})."
            )

        try:
            train_range = tuple(payload["training_time_range"])
            val_range = tuple(payload["validation_time_range"])
            test_range = tuple(payload["test_time_range"])
            if len(train_range) != 2 or len(val_range) != 2 or len(test_range) != 2:
                raise ValueError("Los rangos temporales deben tener exactamente 2 extremos.")

            supported_sensors = [int(s) for s in payload["supported_sensor_ids"]]
            feature_names = [str(f) for f in payload["feature_names"]]
            free_flow = {
                int(k): float(v) for k, v in dict(payload["free_flow_speeds_kmh"]).items()
            }
            ref_length = float(payload["reference_length_km"])
            if not supported_sensors or not feature_names or ref_length <= 0.0:
                raise ValueError("Sensores, features o reference_length_km inválidos.")

            return cls(
                schema_version=str(payload["schema_version"]),
                model_version=str(payload["model_version"]),
                supported_sensor_ids=supported_sensors,
                training_time_range=(str(train_range[0]), str(train_range[1])),
                validation_time_range=(str(val_range[0]), str(val_range[1])),
                test_time_range=(str(test_range[0]), str(test_range[1])),
                timezone=str(payload["timezone"]),
                traffic_temporal_resolution=str(payload["traffic_temporal_resolution"]),
                source_temporal_resolution=str(payload["source_temporal_resolution"]),
                reference_length_km=ref_length,
                classification_thresholds={
                    str(k): str(v) for k, v in dict(payload["classification_thresholds"]).items()
                },
                feature_names=feature_names,
                dataset_fingerprint=str(payload["dataset_fingerprint"]),
                weather_sources=[str(w) for w in payload["weather_sources"]],
                dependency_versions={
                    str(k): str(v) for k, v in dict(payload["dependency_versions"]).items()
                },
                classification_metrics={
                    str(k): float(v) for k, v in dict(payload["classification_metrics"]).items()
                },
                regression_metrics={
                    str(k): float(v) for k, v in dict(payload["regression_metrics"]).items()
                },
                free_flow_speeds_kmh=free_flow,
                artifact_hashes={
                    str(k): str(v) for k, v in dict(payload["artifact_hashes"]).items()
                },
            )
        except (TypeError, ValueError) as exc:
            raise ModelUnavailableError(f"Metadatos de artefacto inválidos: {exc}") from exc


@dataclass(frozen=True)
class EvaluationReport:
    """Informe completo de evaluación (baselines, candidatos en validation y test único)."""

    classification_baseline_validation: dict[str, Any]
    classification_candidates_validation: dict[str, dict[str, Any]]
    selected_classifier_name: str
    classification_test: dict[str, Any]
    regression_baseline_validation: dict[str, Any]
    regression_candidates_validation: dict[str, dict[str, Any]]
    selected_regressor_name: str
    regression_test: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serializa el informe de evaluación a diccionario JSON."""
        return {
            "classification": {
                "baseline_validation": self.classification_baseline_validation,
                "candidates_validation": self.classification_candidates_validation,
                "selected_model": self.selected_classifier_name,
                "test": self.classification_test,
            },
            "regression": {
                "baseline_validation": self.regression_baseline_validation,
                "candidates_validation": self.regression_candidates_validation,
                "selected_model": self.selected_regressor_name,
                "test": self.regression_test,
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvaluationReport:
        """Reconstruye ``EvaluationReport`` desde el JSON ``evaluation.json``."""
        try:
            cls_block = payload["classification"]
            reg_block = payload["regression"]
            return cls(
                classification_baseline_validation=dict(cls_block["baseline_validation"]),
                classification_candidates_validation=dict(cls_block["candidates_validation"]),
                selected_classifier_name=str(cls_block["selected_model"]),
                classification_test=dict(cls_block["test"]),
                regression_baseline_validation=dict(reg_block["baseline_validation"]),
                regression_candidates_validation=dict(reg_block["candidates_validation"]),
                selected_regressor_name=str(reg_block["selected_model"]),
                regression_test=dict(reg_block["test"]),
            )
        except (KeyError, TypeError) as exc:
            raise ModelUnavailableError(f"evaluation.json incompleto o corrupto: {exc}") from exc


@dataclass(frozen=True)
class ModelArtifact:
    """Artefacto versionado con modelos, pipeline de features opcional, metadatos e informe."""

    metadata: ModelMetadata
    evaluation: EvaluationReport
    classifier: Any
    regressor: Any
    feature_pipeline: Any | None = None

    def save(self, models_root: Path) -> Path:
        """Guarda el artefacto en ``models_root/<model_version>/`` con hashes SHA-256.

        Args:
            models_root: Directorio base (p. ej. ``Path("models")``).

        Returns:
            Ruta al directorio creado del artefacto versionado.
        """
        artifact_dir = Path(models_root) / self.metadata.model_version
        artifact_dir.mkdir(parents=True, exist_ok=True)

        classifier_path = artifact_dir / CLASSIFIER_FILENAME
        regressor_path = artifact_dir / REGRESSOR_FILENAME
        joblib.dump(self.classifier, classifier_path)
        joblib.dump(self.regressor, regressor_path)

        hashes: dict[str, str] = {
            CLASSIFIER_FILENAME: compute_sha256(classifier_path),
            REGRESSOR_FILENAME: compute_sha256(regressor_path),
        }

        if self.feature_pipeline is not None:
            pipeline_path = artifact_dir / FEATURE_PIPELINE_FILENAME
            joblib.dump(self.feature_pipeline, pipeline_path)
            hashes[FEATURE_PIPELINE_FILENAME] = compute_sha256(pipeline_path)

        meta_dict = self.metadata.to_dict()
        meta_dict["artifact_hashes"] = hashes

        (artifact_dir / METADATA_FILENAME).write_text(
            json.dumps(meta_dict, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (artifact_dir / EVALUATION_FILENAME).write_text(
            json.dumps(self.evaluation.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return artifact_dir

    @classmethod
    def load(cls, artifact_dir: Path) -> ModelArtifact:
        """Carga y verifica integridad SHA-256 de un artefacto local.

        Solo deben cargarse artefactos locales generados por el propio proyecto.

        Args:
            artifact_dir: Ruta al directorio ``models/<model_version>/``.

        Returns:
            Instancia validada de ``ModelArtifact``.

        Raises:
            ModelUnavailableError: Si falta algún archivo, el JSON es inválido, la versión
                de esquema es incompatible o el hash SHA-256 de un ``.joblib`` no coincide.
        """
        base = Path(artifact_dir)
        if not base.is_dir():
            raise ModelUnavailableError(f"No existe el directorio del artefacto: {base}")

        metadata_path = base / METADATA_FILENAME
        evaluation_path = base / EVALUATION_FILENAME
        if not metadata_path.is_file() or not evaluation_path.is_file():
            raise ModelUnavailableError(
                f"Artefacto incompleto en {base}: faltan {METADATA_FILENAME} o {EVALUATION_FILENAME}."
            )

        try:
            meta_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            eval_payload = json.loads(evaluation_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelUnavailableError(f"Error leyendo JSON del artefacto: {exc}") from exc

        metadata = ModelMetadata.from_dict(meta_payload)
        evaluation = EvaluationReport.from_dict(eval_payload)

        for required_bin in (CLASSIFIER_FILENAME, REGRESSOR_FILENAME):
            if required_bin not in metadata.artifact_hashes:
                raise ModelUnavailableError(
                    f"Falta el hash SHA-256 obligatorio para '{required_bin}' en metadata.json."
                )

        # Verificar SHA-256 de todos los archivos registrados ANTES de deserializar joblib.
        for filename, expected_hash in metadata.artifact_hashes.items():
            bin_path = base / filename
            if not bin_path.is_file():
                raise ModelUnavailableError(
                    f"Falta el archivo serializado '{filename}' en {base}."
                )
            actual_hash = compute_sha256(bin_path)
            if actual_hash != expected_hash.lower():
                raise ModelUnavailableError(
                    f"Hash SHA-256 inválido para '{filename}': "
                    f"esperado={expected_hash}, real={actual_hash}."
                )

        try:
            classifier = joblib.load(base / CLASSIFIER_FILENAME)
            regressor = joblib.load(base / REGRESSOR_FILENAME)
            feature_pipeline = (
                joblib.load(base / FEATURE_PIPELINE_FILENAME)
                if FEATURE_PIPELINE_FILENAME in metadata.artifact_hashes
                else None
            )
        except Exception as exc:
            raise ModelUnavailableError(f"No se pudo deserializar el artefacto: {exc}") from exc

        return cls(
            metadata=metadata,
            evaluation=evaluation,
            classifier=classifier,
            regressor=regressor,
            feature_pipeline=feature_pipeline,
        )
