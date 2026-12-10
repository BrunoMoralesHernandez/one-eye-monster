"""Reproducible CLI and pipeline for training M30 traffic models (Spec 004)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBRegressor

from one_eye_monster.data.dataset_builder import load_partitioned_parquet
from one_eye_monster.features.pipeline import TrafficFeaturePipeline
from one_eye_monster.features.targets import (
    ChronologicalSplitConfig,
    DelayLabeler,
    TrafficStateLabeler,
    split_chronologically,
)
from one_eye_monster.models.artifact import (
    EvaluationReport,
    ModelArtifact,
    ModelMetadata,
    compute_sha256,
)
from one_eye_monster.models.training import (
    CongestionTrainer,
    DelayTrainer,
    _ContiguousClassXGBClassifier,
    compute_supported_sensor_ids,
)

DEFAULT_DATASET_DIR: Path = Path("data/processed/integrated_hourly")
DEFAULT_MODELS_DIR: Path = Path("models")
DEFAULT_MODEL_VERSION: str = "m30-2024-v1"
DEFAULT_T0: str = "2024-07-01T00:00:00+00:00"
DEFAULT_T1: str = "2024-11-01T00:00:00+00:00"
DEFAULT_T2: str = "2024-12-01T00:00:00+00:00"
DEFAULT_T3: str = "2025-01-01T00:00:00+00:00"
DEFAULT_MIN_TRAIN_SPEED_SAMPLES: int = 24
DEFAULT_RANDOM_STATE: int = 42
DEFAULT_N_JOBS: int = 4


def compute_dataset_fingerprint(dataset_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over all parquet files in ``dataset_dir``.

    Args:
        dataset_dir: Directory containing partitioned ``.parquet`` dataset files.

    Returns:
        Hexadecimal SHA-256 digest computed over sorted relative POSIX paths and
        individual file SHA-256 digests.

    Raises:
        FileNotFoundError: If ``dataset_dir`` does not exist or contains no ``.parquet`` files.
    """
    base_dir = Path(dataset_dir)
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {base_dir}")

    parquet_files = sorted(
        (path for path in base_dir.rglob("*.parquet") if path.is_file()),
        key=lambda path: path.relative_to(base_dir).as_posix(),
    )
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in dataset directory: {base_dir}")

    hasher = hashlib.sha256()
    for parquet_path in parquet_files:
        rel_path = parquet_path.relative_to(base_dir).as_posix()
        file_hash = compute_sha256(parquet_path)
        hasher.update(f"{rel_path}:{file_hash}\n".encode())
    return hasher.hexdigest()


def build_production_classification_candidates(
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = DEFAULT_N_JOBS,
) -> dict[str, Any]:
    """Build the approved Spec 004 §4.1 classification candidate estimators.

    Args:
        random_state: Deterministic random seed for candidate estimators.
        n_jobs: Number of parallel workers for tree/boosting estimators.

    Returns:
        Mapping from canonical candidate name to unfitted estimator instance.
    """
    return {
        "logistic_regression": LogisticRegression(max_iter=300, random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=60,
            max_depth=14,
            min_samples_leaf=30,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            random_state=random_state,
        ),
        "xgboost": _ContiguousClassXGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
    }


def build_production_regression_candidates(
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = DEFAULT_N_JOBS,
) -> dict[str, Any]:
    """Build the approved Spec 004 §4.1 regression candidate estimators.

    Args:
        random_state: Deterministic random seed for candidate estimators.
        n_jobs: Number of parallel workers for tree/boosting estimators.

    Returns:
        Mapping from canonical candidate name to unfitted estimator instance.
    """
    return {
        "ridge": Ridge(random_state=random_state),
        "random_forest": RandomForestRegressor(
            n_estimators=60,
            max_depth=14,
            min_samples_leaf=30,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=8,
            random_state=random_state,
        ),
        "xgboost": XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=n_jobs,
        ),
    }


def _parse_utc_boundary(value: str | datetime, name: str) -> datetime:
    """Parse an ISO-8601 boundary timestamp or pass through a ``datetime`` object."""
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 datetime for {name}: {value!r}") from exc


def _extract_numeric_metrics(metrics: dict[str, Any], keys: Sequence[str]) -> dict[str, float]:
    """Extract float-compatible scalar summary metrics for ``ModelMetadata``."""
    return {key: float(metrics[key]) for key in keys if key in metrics}


def run_training_pipeline(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    model_version: str = DEFAULT_MODEL_VERSION,
    t0: str | datetime = DEFAULT_T0,
    t1: str | datetime = DEFAULT_T1,
    t2: str | datetime = DEFAULT_T2,
    t3: str | datetime = DEFAULT_T3,
    min_train_speed_samples: int = DEFAULT_MIN_TRAIN_SPEED_SAMPLES,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_jobs: int = DEFAULT_N_JOBS,
    include_coordinates: bool = False,
) -> Path:
    """Run the full leak-free chronological training pipeline and persist a model artifact.

    Args:
        dataset_dir: Directory containing the integrated hourly parquet dataset.
        models_dir: Root directory where ``<model_version>/`` will be saved.
        model_version: Version identifier for the output artifact directory.
        t0: Inclusive UTC start boundary for the training split.
        t1: Exclusive UTC end for training / inclusive start for validation.
        t2: Exclusive UTC end for validation / inclusive start for test.
        t3: Exclusive UTC end boundary for the test split.
        min_train_speed_samples: Minimum valid training speed samples per sensor for P90.
        random_state: Deterministic seed shared across estimators.
        n_jobs: Parallel worker count passed to supporting estimators.
        include_coordinates: Whether to include coordinate columns in ``TrafficFeaturePipeline``.

    Returns:
        Path to the saved and integrity-verified versioned model artifact directory.

    Raises:
        FileNotFoundError: If ``dataset_dir`` does not exist or has no parquet files.
        ValueError: If split boundaries, schemas, or partition contents are invalid.
    """
    dataset_path = Path(dataset_dir)
    models_root = Path(models_dir)

    dataset_fingerprint = compute_dataset_fingerprint(dataset_path)
    split_config = ChronologicalSplitConfig(
        t0=_parse_utc_boundary(t0, "t0"),
        t1=_parse_utc_boundary(t1, "t1"),
        t2=_parse_utc_boundary(t2, "t2"),
        t3=_parse_utc_boundary(t3, "t3"),
    )

    df = load_partitioned_parquet(dataset_path)
    splits = split_chronologically(df, split_config)
    del df
    gc.collect()

    state_labeler = TrafficStateLabeler()
    y_cls_train = state_labeler.transform(splits.train)
    y_cls_val = state_labeler.transform(splits.validation)
    y_cls_test = state_labeler.transform(splits.test)

    delay_labeler = DelayLabeler(min_train_speed_samples=min_train_speed_samples).fit(
        splits.train
    )
    y_del_train = delay_labeler.transform(splits.train)
    y_del_val = delay_labeler.transform(splits.validation)
    y_del_test = delay_labeler.transform(splits.test)

    supported_sensors = compute_supported_sensor_ids(splits.train, y_cls_train, y_del_train)
    free_flow_speeds = delay_labeler.free_flow_speeds

    feature_pipeline = TrafficFeaturePipeline(include_coordinates=include_coordinates).fit(
        splits.train
    )
    val_known_mask = splits.validation["sensor_id"].isin(feature_pipeline.supported_sensor_ids_)
    test_known_mask = splits.test["sensor_id"].isin(feature_pipeline.supported_sensor_ids_)
    val_filtered = splits.validation.loc[val_known_mask]
    test_filtered = splits.test.loc[test_known_mask]

    y_cls_val = y_cls_val.loc[val_known_mask]
    y_del_val = y_del_val.loc[val_known_mask]
    y_cls_test = y_cls_test.loc[test_known_mask]
    y_del_test = y_del_test.loc[test_known_mask]

    unseen_val_rows = int((~val_known_mask).sum())
    unseen_test_rows = int((~test_known_mask).sum())
    print(
        f"[train] Splits -> train={len(splits.train)}, val={len(val_filtered)} "
        f"(unseen_sensor_rows_excluded={unseen_val_rows}), test={len(test_filtered)} "
        f"(unseen_sensor_rows_excluded={unseen_test_rows}), "
        f"supported_sensors={len(supported_sensors)}.",
        file=sys.stderr,
        flush=True,
    )

    x_train = feature_pipeline.transform(splits.train)
    x_val = feature_pipeline.transform(val_filtered)
    feature_names = list(feature_pipeline.feature_names_)
    del splits, val_filtered
    gc.collect()
    print(
        f"[train] Feature matrix ready: {x_train.shape[0]}x{x_train.shape[1]}. "
        "Training classification models...",
        file=sys.stderr,
        flush=True,
    )

    cls_trainer = CongestionTrainer(
        random_state=random_state,
        candidates=build_production_classification_candidates(
            random_state=random_state,
            n_jobs=n_jobs,
        ),
    )
    cls_name, best_clf = cls_trainer.fit_and_select(x_train, y_cls_train, x_val, y_cls_val)
    x_test = feature_pipeline.transform(test_filtered)
    cls_test = cls_trainer.evaluate_test(x_test, y_cls_test)
    del x_test
    cls_baseline_val = dict(cls_trainer.baseline_validation_metrics_)
    cls_candidates_val = dict(cls_trainer.candidates_validation_metrics_)
    del cls_trainer
    gc.collect()
    print(
        f"[train] Classification done: selected={cls_name}, "
        f"test_macro_f1={cls_test['macro_f1']:.4f}. Training regression models...",
        file=sys.stderr,
        flush=True,
    )

    reg_trainer = DelayTrainer(
        random_state=random_state,
        candidates=build_production_regression_candidates(
            random_state=random_state,
            n_jobs=n_jobs,
        ),
    )
    reg_name, best_reg = reg_trainer.fit_and_select(x_train, y_del_train, x_val, y_del_val)
    del x_train, x_val
    gc.collect()
    x_test = feature_pipeline.transform(test_filtered)
    del test_filtered
    reg_test = reg_trainer.evaluate_test(x_test, y_del_test)
    del x_test
    reg_baseline_val = dict(reg_trainer.baseline_validation_metrics_)
    reg_candidates_val = dict(reg_trainer.candidates_validation_metrics_)
    del reg_trainer
    gc.collect()
    print(
        f"[train] Regression done: selected={reg_name}, "
        f"test_mae={reg_test['mae_min_per_km']:.4f} min/km. Saving artifact...",
        file=sys.stderr,
        flush=True,
    )

    metadata = ModelMetadata(
        model_version=model_version,
        supported_sensor_ids=supported_sensors,
        training_time_range=(split_config.t0.isoformat(), split_config.t1.isoformat()),
        validation_time_range=(split_config.t1.isoformat(), split_config.t2.isoformat()),
        test_time_range=(split_config.t2.isoformat(), split_config.t3.isoformat()),
        feature_names=feature_names,
        dataset_fingerprint=dataset_fingerprint,
        classification_metrics=_extract_numeric_metrics(
            cls_test,
            ("macro_f1", "retention_f1", "n_samples", "meets_target_macro_f1"),
        ),
        regression_metrics=_extract_numeric_metrics(
            reg_test,
            (
                "mae_min_per_km",
                "rmse_min_per_km",
                "median_abs_error_min_per_km",
                "n_samples",
                "meets_target_mae",
            ),
        ),
        free_flow_speeds_kmh=free_flow_speeds,
    )
    evaluation = EvaluationReport(
        classification_baseline_validation=cls_baseline_val,
        classification_candidates_validation=cls_candidates_val,
        selected_classifier_name=cls_name,
        classification_test=cls_test,
        regression_baseline_validation=reg_baseline_val,
        regression_candidates_validation=reg_candidates_val,
        selected_regressor_name=reg_name,
        regression_test=reg_test,
    )

    artifact = ModelArtifact(
        metadata=metadata,
        evaluation=evaluation,
        classifier=best_clf,
        regressor=best_reg,
        feature_pipeline=feature_pipeline,
    )
    artifact_dir = artifact.save(models_root)
    ModelArtifact.load(artifact_dir)

    summary = {
        "model_version": model_version,
        "artifact_dir": str(artifact_dir),
        "dataset_fingerprint": dataset_fingerprint,
        "supported_sensor_ids_count": len(supported_sensors),
        "classification": {
            "selected_model": cls_name,
            "validation_macro_f1": float(cls_candidates_val[cls_name]["macro_f1"]),
            "test_macro_f1": float(cls_test["macro_f1"]),
            "target_status": str(cls_test["target_status"]),
        },
        "regression": {
            "selected_model": reg_name,
            "validation_mae_min_per_km": float(reg_candidates_val[reg_name]["mae_min_per_km"]),
            "test_mae_min_per_km": float(reg_test["mae_min_per_km"]),
            "target_status": str(reg_test["target_status"]),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return artifact_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the reproducible training pipeline."""
    parser = argparse.ArgumentParser(
        prog="one-eye-monster-train",
        description="Reproducible chronological training pipeline for M30 congestion and delay.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to the integrated hourly partitioned parquet dataset.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Root directory where the versioned model artifact will be stored.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default=DEFAULT_MODEL_VERSION,
        help="Model artifact version identifier.",
    )
    parser.add_argument(
        "--t0",
        type=str,
        default=DEFAULT_T0,
        help="Inclusive UTC start ISO-8601 timestamp for training split.",
    )
    parser.add_argument(
        "--t1",
        type=str,
        default=DEFAULT_T1,
        help="Exclusive UTC end for train / inclusive start for validation.",
    )
    parser.add_argument(
        "--t2",
        type=str,
        default=DEFAULT_T2,
        help="Exclusive UTC end for validation / inclusive start for test.",
    )
    parser.add_argument(
        "--t3",
        type=str,
        default=DEFAULT_T3,
        help="Exclusive UTC end ISO-8601 timestamp for test split.",
    )
    parser.add_argument(
        "--min-train-speed-samples",
        type=int,
        default=DEFAULT_MIN_TRAIN_SPEED_SAMPLES,
        help="Minimum valid speed samples in train required per sensor for P90.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Deterministic random seed for all candidate estimators.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=DEFAULT_N_JOBS,
        help="Number of parallel workers for multi-core estimators.",
    )
    parser.add_argument(
        "--include-coordinates",
        action="store_true",
        default=False,
        help="Include sensor coordinate columns in the feature pipeline.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Path:
    """Parse CLI arguments and run the reproducible training pipeline.

    Args:
        argv: Optional list of CLI argument strings (defaults to ``sys.argv[1:]``).

    Returns:
        Path to the saved and verified model artifact directory.
    """
    args = _build_arg_parser().parse_args(argv)
    return run_training_pipeline(
        dataset_dir=args.dataset_dir,
        models_dir=args.models_dir,
        model_version=args.model_version,
        t0=args.t0,
        t1=args.t1,
        t2=args.t2,
        t3=args.t3,
        min_train_speed_samples=args.min_train_speed_samples,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        include_coordinates=bool(args.include_coordinates),
    )


if __name__ == "__main__":
    main()
