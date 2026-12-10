"""Unit and CLI integration tests for the reproducible training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBRegressor

from one_eye_monster.data.dataset_builder import export_partitioned_parquet
from one_eye_monster.models import train_pipeline
from one_eye_monster.models.artifact import (
    CLASSIFIER_FILENAME,
    EVALUATION_FILENAME,
    FEATURE_PIPELINE_FILENAME,
    METADATA_FILENAME,
    REGRESSOR_FILENAME,
    ModelArtifact,
)
from one_eye_monster.models.training import _ContiguousClassXGBClassifier


def _build_synthetic_integrated_df() -> pd.DataFrame:
    """Build a small integrated hourly dataset spanning 2024-01 through 2024-03 for 2 sensors."""
    hours = pd.date_range(
        start="2024-01-01T00:00:00+00:00",
        end="2024-03-31T23:00:00+00:00",
        freq="1h",
        tz="UTC",
    )
    rows: list[dict[str, object]] = []
    road_load_cycle = [10.0, 35.0, 60.0, 85.0]
    speed_cycle = [88.0, 68.0, 48.0, 26.0]
    weather_codes = [0, 2, 61, 3]

    for sensor_idx, sensor_id in enumerate((1001, 1002)):
        for hour_idx, hour_utc in enumerate(hours):
            bucket = (hour_idx + sensor_idx) % 4
            road_load = road_load_cycle[bucket]
            avg_speed = speed_cycle[bucket] - (2.0 * sensor_idx)
            rows.append(
                {
                    "sensor_id": np.int32(sensor_id),
                    "hour_utc": hour_utc,
                    "local_datetime": hour_utc.tz_convert("Europe/Madrid"),
                    "intensity_vph": np.float32(300.0 + 150.0 * bucket),
                    "occupancy_pct": np.float32(5.0 + 10.0 * bucket),
                    "road_load": np.float32(road_load),
                    "avg_speed_kmh": np.float32(avg_speed),
                    "valid_15min_observations": np.int8(4),
                    "temperature_c": np.float32(12.0 + 5.0 * np.sin(hour_idx / 24.0)),
                    "precipitation_mm": np.float32(0.0 if bucket < 2 else 1.5),
                    "rain_mm": np.float32(0.0 if bucket < 2 else 1.5),
                    "visibility_m": np.float32(10000.0 - 1500.0 * bucket),
                    "wind_speed_kmh": np.float32(8.0 + 2.0 * bucket),
                    "weather_code": np.int16(weather_codes[bucket]),
                    "weather_source": "madrid_municipal" if bucket % 2 == 0 else "open_meteo",
                    "source_location_id": f"LOC_{sensor_id}",
                    "weather_match_distance_minutes": np.int16(0),
                    "station_distance_km": np.float32(1.2 + 0.3 * sensor_idx),
                    "municipal_fields_count": np.int8(4),
                }
            )

    df = pd.DataFrame(rows)
    df["valid_15min_observations"] = df["valid_15min_observations"].astype("Int8")
    df["weather_code"] = df["weather_code"].astype("Int16")
    df["weather_source"] = pd.Categorical(
        df["weather_source"],
        categories=["madrid_municipal", "open_meteo"],
    )
    df["source_location_id"] = df["source_location_id"].astype("string")
    df["weather_match_distance_minutes"] = df["weather_match_distance_minutes"].astype("Int16")
    df["municipal_fields_count"] = df["municipal_fields_count"].astype("Int8")
    return df


def test_compute_dataset_fingerprint_errors_and_determinism(tmp_path: Path) -> None:
    """Fingerprint fails on missing/empty directories and is deterministic for parquet files."""
    missing_dir = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        train_pipeline.compute_dataset_fingerprint(missing_dir)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        train_pipeline.compute_dataset_fingerprint(empty_dir)

    processed_dir = tmp_path / "processed"
    export_partitioned_parquet(_build_synthetic_integrated_df(), processed_dir)
    fp1 = train_pipeline.compute_dataset_fingerprint(processed_dir)
    fp2 = train_pipeline.compute_dataset_fingerprint(processed_dir)
    assert len(fp1) == 64
    assert fp1 == fp2


def test_production_candidate_factories_match_spec_004() -> None:
    """Production candidate builders expose all approved Spec 004 §4.1 estimators."""
    clf_candidates = train_pipeline.build_production_classification_candidates(
        random_state=7,
        n_jobs=2,
    )
    assert list(clf_candidates.keys()) == [
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
    ]
    assert isinstance(clf_candidates["logistic_regression"], LogisticRegression)
    assert clf_candidates["logistic_regression"].max_iter == 300
    assert isinstance(clf_candidates["random_forest"], RandomForestClassifier)
    assert clf_candidates["random_forest"].n_estimators == 60
    assert clf_candidates["random_forest"].max_depth == 14
    assert clf_candidates["random_forest"].min_samples_leaf == 30
    assert isinstance(clf_candidates["hist_gradient_boosting"], HistGradientBoostingClassifier)
    assert clf_candidates["hist_gradient_boosting"].max_iter == 150
    assert clf_candidates["hist_gradient_boosting"].max_depth == 8
    assert isinstance(clf_candidates["xgboost"], _ContiguousClassXGBClassifier)
    assert clf_candidates["xgboost"].n_estimators == 200

    reg_candidates = train_pipeline.build_production_regression_candidates(
        random_state=7,
        n_jobs=2,
    )
    assert list(reg_candidates.keys()) == [
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
        "xgboost",
    ]
    assert isinstance(reg_candidates["ridge"], Ridge)
    assert isinstance(reg_candidates["random_forest"], RandomForestRegressor)
    assert reg_candidates["random_forest"].n_estimators == 60
    assert reg_candidates["random_forest"].max_depth == 14
    assert reg_candidates["random_forest"].min_samples_leaf == 30
    assert isinstance(reg_candidates["hist_gradient_boosting"], HistGradientBoostingRegressor)
    assert reg_candidates["hist_gradient_boosting"].max_iter == 150
    assert reg_candidates["hist_gradient_boosting"].max_depth == 8
    assert isinstance(reg_candidates["xgboost"], XGBRegressor)
    assert reg_candidates["xgboost"].n_estimators == 200


def test_train_pipeline_cli_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI runs end-to-end on synthetic partitioned parquet and saves a valid ModelArtifact."""
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    export_partitioned_parquet(_build_synthetic_integrated_df(), processed_dir)

    monkeypatch.setattr(
        train_pipeline,
        "build_production_classification_candidates",
        lambda random_state=42, n_jobs=-1: {
            "logistic_regression": LogisticRegression(max_iter=100, random_state=random_state),
            "dummy_fast": DummyClassifier(strategy="most_frequent"),
        },
    )
    monkeypatch.setattr(
        train_pipeline,
        "build_production_regression_candidates",
        lambda random_state=42, n_jobs=-1: {
            "ridge": Ridge(random_state=random_state),
            "dummy_fast": DummyRegressor(strategy="median"),
        },
    )

    artifact_dir = train_pipeline.main(
        [
            "--dataset-dir",
            str(processed_dir),
            "--models-dir",
            str(models_dir),
            "--model-version",
            "m30-test-cli-v1",
            "--t0",
            "2024-01-01T00:00:00+00:00",
            "--t1",
            "2024-02-01T00:00:00+00:00",
            "--t2",
            "2024-03-01T00:00:00+00:00",
            "--t3",
            "2024-04-01T00:00:00+00:00",
            "--min-train-speed-samples",
            "24",
            "--random-state",
            "42",
            "--n-jobs",
            "1",
        ]
    )

    expected_dir = models_dir / "m30-test-cli-v1"
    assert artifact_dir == expected_dir
    assert expected_dir.is_dir()

    for filename in (
        CLASSIFIER_FILENAME,
        REGRESSOR_FILENAME,
        FEATURE_PIPELINE_FILENAME,
        METADATA_FILENAME,
        EVALUATION_FILENAME,
    ):
        assert (expected_dir / filename).is_file(), f"Missing artifact file: {filename}"

    loaded = ModelArtifact.load(expected_dir)
    assert loaded.metadata.model_version == "m30-test-cli-v1"
    assert loaded.metadata.supported_sensor_ids == [1001, 1002]
    assert loaded.metadata.dataset_fingerprint == train_pipeline.compute_dataset_fingerprint(
        processed_dir
    )
    assert loaded.feature_pipeline is not None
    assert loaded.metadata.feature_names == list(loaded.feature_pipeline.feature_names_)
    assert set(loaded.metadata.free_flow_speeds_kmh.keys()) == {1001, 1002}

    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["model_version"] == "m30-test-cli-v1"
    assert summary["artifact_dir"] == str(expected_dir)
    assert summary["supported_sensor_ids_count"] == 2
    assert summary["classification"]["selected_model"] in ("logistic_regression", "dummy_fast")
    assert "validation_macro_f1" in summary["classification"]
    assert "test_macro_f1" in summary["classification"]
    assert summary["classification"]["target_status"] in ("cumple", "no_cumple")
    assert summary["regression"]["selected_model"] in ("ridge", "dummy_fast")
    assert "validation_mae_min_per_km" in summary["regression"]
    assert "test_mae_min_per_km" in summary["regression"]
    assert summary["regression"]["target_status"] in ("cumple", "no_cumple")


def test_train_pipeline_excludes_unseen_sensors_in_val_and_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sensors introduced after train are excluded cleanly from val/test evaluation."""
    base_df = _build_synthetic_integrated_df()
    # Add an unseen sensor 9999 appearing only in validation (Feb) and test (Mar).
    extra = base_df.loc[(base_df["sensor_id"] == 1001) & (base_df["hour_utc"] >= "2024-02-01")].copy()
    extra["sensor_id"] = np.int32(9999)
    combined = pd.concat([base_df, extra], ignore_index=True)

    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    export_partitioned_parquet(combined, processed_dir)

    monkeypatch.setattr(
        train_pipeline,
        "build_production_classification_candidates",
        lambda random_state=42, n_jobs=-1: {
            "logistic_regression": LogisticRegression(max_iter=100, random_state=random_state),
        },
    )
    monkeypatch.setattr(
        train_pipeline,
        "build_production_regression_candidates",
        lambda random_state=42, n_jobs=-1: {
            "ridge": Ridge(random_state=random_state),
        },
    )

    artifact_dir = train_pipeline.main(
        [
            "--dataset-dir",
            str(processed_dir),
            "--models-dir",
            str(models_dir),
            "--model-version",
            "m30-unseen-test-v1",
            "--t0",
            "2024-01-01T00:00:00+00:00",
            "--t1",
            "2024-02-01T00:00:00+00:00",
            "--t2",
            "2024-03-01T00:00:00+00:00",
            "--t3",
            "2024-04-01T00:00:00+00:00",
            "--min-train-speed-samples",
            "24",
        ]
    )
    loaded = ModelArtifact.load(artifact_dir)
    assert loaded.metadata.supported_sensor_ids == [1001, 1002]


def test_train_pipeline_two_stage_execution_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two-stage classification + regression execution produces a valid ModelArtifact."""
    processed_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    export_partitioned_parquet(_build_synthetic_integrated_df(), processed_dir)

    monkeypatch.setattr(
        train_pipeline,
        "build_production_classification_candidates",
        lambda random_state=42, n_jobs=-1: {
            "logistic_regression": LogisticRegression(max_iter=100, random_state=random_state),
        },
    )
    monkeypatch.setattr(
        train_pipeline,
        "build_production_regression_candidates",
        lambda random_state=42, n_jobs=-1: {
            "ridge": Ridge(random_state=random_state),
        },
    )

    common_args = [
        "--dataset-dir",
        str(processed_dir),
        "--models-dir",
        str(models_dir),
        "--model-version",
        "m30-twostage-v1",
        "--t0",
        "2024-01-01T00:00:00+00:00",
        "--t1",
        "2024-02-01T00:00:00+00:00",
        "--t2",
        "2024-03-01T00:00:00+00:00",
        "--t3",
        "2024-04-01T00:00:00+00:00",
        "--min-train-speed-samples",
        "24",
    ]
    staging_dir = train_pipeline.main([*common_args, "--stage", "classification"])
    assert staging_dir.is_dir()

    artifact_dir = train_pipeline.main([*common_args, "--stage", "regression"])
    assert not staging_dir.exists()
    loaded = ModelArtifact.load(artifact_dir)
    assert loaded.metadata.model_version == "m30-twostage-v1"
    summary = json.loads(capsys.readouterr().out)
    assert summary["classification"]["selected_model"] == "logistic_regression"
    assert summary["regression"]["selected_model"] == "ridge"
