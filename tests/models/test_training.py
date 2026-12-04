"""Tests de entrenamiento, baselines, balanceo, antifuga y métricas (Spec 004 §7)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from one_eye_monster.models.training import (
    CongestionTrainer,
    DelayTrainer,
    compute_balanced_class_weights,
    compute_supported_sensor_ids,
    evaluate_classification,
    evaluate_regression,
)


def _make_synthetic_split_data(
    n_train: int = 80,
    n_val: int = 24,
    n_test: int = 24,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Genera particiones sintéticas deterministas con relación lineal + ruido pequeño."""
    rng = np.random.default_rng(42)

    def _build_split(n: int, start_idx: int) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        x1 = rng.uniform(0.0, 100.0, size=n)
        x2 = rng.normal(0.0, 1.0, size=n)
        idx = pd.RangeIndex(start=start_idx, stop=start_idx + n)
        x_df = pd.DataFrame({"f1": x1.astype(np.float32), "f2": x2.astype(np.float32)}, index=idx)

        # Clases desbalanceadas (Retención minoritaria: > 85)
        y_cls = np.zeros(n, dtype=np.int64)
        y_cls[(x1 >= 35.0) & (x1 < 65.0)] = 1
        y_cls[(x1 >= 65.0) & (x1 < 85.0)] = 2
        y_cls[x1 >= 85.0] = 3

        # Garantizar presencia de las 4 clases en el split
        if n >= 4:
            y_cls[0], y_cls[1], y_cls[2], y_cls[3] = 0, 1, 2, 3

        y_delay = np.maximum(0.0, (x1 / 25.0) + 0.1 * x2).astype(np.float32)
        return (
            x_df,
            pd.Series(y_cls, index=idx, dtype="Int8", name="traffic_state"),
            pd.Series(y_delay, index=idx, dtype="float32", name="delay_minutes_per_km"),
        )

    x_tr, yc_tr, yd_tr = _build_split(n_train, 0)
    x_va, yc_va, yd_va = _build_split(n_val, 1000)
    x_te, yc_te, yd_te = _build_split(n_test, 2000)
    return x_tr, yc_tr, yd_tr, x_va, yc_va, yd_va, x_te, yc_te, yd_te


def test_baselines_are_deterministic_and_never_evaluated_on_test() -> None:
    """Test 1 (Spec 004 §7): baselines deterministas en validation y evaluación única en test."""
    x_tr, yc_tr, yd_tr, x_va, yc_va, yd_va, x_te, yc_te, yd_te = _make_synthetic_split_data()

    cls_trainer = CongestionTrainer(random_state=42)
    cls_name, _ = cls_trainer.fit_and_select(x_tr, yc_tr, x_va, yc_va)
    assert cls_name in cls_trainer.candidates_validation_metrics_
    assert cls_trainer.baseline_model_ is not None
    assert cls_trainer.baseline_validation_metrics_["n_samples"] == len(x_va)
    assert cls_trainer.test_metrics_ is None

    cls_test_metrics = cls_trainer.evaluate_test(x_te, yc_te)
    assert cls_test_metrics["n_samples"] == len(x_te)
    assert cls_test_metrics["target_status"] in ("cumple", "no_cumple")

    # Prohibido reevaluar test una segunda vez.
    with pytest.raises(RuntimeError, match="ya fue evaluado"):
        cls_trainer.evaluate_test(x_te, yc_te)

    reg_trainer = DelayTrainer(random_state=42)
    reg_name, _ = reg_trainer.fit_and_select(x_tr, yd_tr, x_va, yd_va)
    assert reg_name in reg_trainer.candidates_validation_metrics_
    assert reg_trainer.baseline_model_ is not None
    assert float(reg_trainer.baseline_model_.constant_.item()) == pytest.approx(
        float(yd_tr.median())
    )
    assert reg_trainer.baseline_validation_metrics_["n_samples"] == len(x_va)
    assert reg_trainer.test_metrics_ is None

    reg_test_metrics = reg_trainer.evaluate_test(x_te, yd_te)
    assert reg_test_metrics["n_samples"] == len(x_te)
    assert reg_test_metrics["target_status"] in ("cumple", "no_cumple")

    with pytest.raises(RuntimeError, match="ya fue evaluado"):
        reg_trainer.evaluate_test(x_te, yd_te)


def test_class_balance_weights_follow_formula_using_only_train() -> None:
    """Test 2 (Spec 004 §7): pesos inversos exactos sobre train; validation/test intactos."""
    # N_train = 10, K_train = 4: n_0=5, n_1=2, n_2=2, n_3=1
    y_train = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, 3])
    weights = compute_balanced_class_weights(y_train)

    assert weights[0] == pytest.approx(10.0 / (4.0 * 5.0))
    assert weights[1] == pytest.approx(10.0 / (4.0 * 2.0))
    assert weights[2] == pytest.approx(10.0 / (4.0 * 2.0))
    assert weights[3] == pytest.approx(10.0 / (4.0 * 1.0))

    # Espía que captura el sample_weight pasado a fit() y verifica que coincide con train.
    captured_weights: list[np.ndarray] = []

    class _WeightSpyClassifier(BaseEstimator, ClassifierMixin):
        def fit(
            self,
            X: pd.DataFrame,
            y: np.ndarray,
            sample_weight: np.ndarray | None = None,
        ) -> _WeightSpyClassifier:
            del X
            assert sample_weight is not None
            captured_weights.append(sample_weight.copy())
            self.classes_ = np.unique(y)
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(X), dtype=np.int64)

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            probs = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
            probs[:, 0] = 1.0
            return probs

    x_tr = pd.DataFrame({"f1": np.arange(10, dtype=np.float32)})
    x_va = pd.DataFrame({"f1": np.arange(5, dtype=np.float32)})
    y_va = pd.Series([0, 0, 0, 3, 3], dtype="Int8")
    y_va_snapshot = y_va.copy()

    trainer = CongestionTrainer(candidates={"spy": _WeightSpyClassifier()})
    trainer.fit_and_select(x_tr, pd.Series(y_train, dtype="Int8"), x_va, y_va)

    assert len(captured_weights) == 1
    expected_sw = np.asarray([weights[int(c)] for c in y_train], dtype=np.float64)
    np.testing.assert_allclose(captured_weights[0], expected_sw)
    # validation no se modifica ni se rebalancea.
    pd.testing.assert_series_equal(y_va, y_va_snapshot)
    assert trainer.candidates_validation_metrics_["spy"]["per_class"]["3"]["support"] == 2


def test_anti_leakage_spies_confirm_fit_never_receives_val_or_test_rows() -> None:
    """Test 3 (Spec 004 §7): ningún fit recibe índices o filas de validation ni de test."""
    x_tr, yc_tr, yd_tr, x_va, yc_va, yd_va, x_te, yc_te, yd_te = _make_synthetic_split_data(
        n_train=40, n_val=12, n_test=12
    )
    train_indices = set(x_tr.index)
    val_test_indices = set(x_va.index) | set(x_te.index)
    assert train_indices.isdisjoint(val_test_indices)

    seen_cls_fit_indices: set[int] = set()
    seen_reg_fit_indices: set[int] = set()

    class _SpyClassifier(BaseEstimator, ClassifierMixin):
        def fit(
            self,
            X: pd.DataFrame,
            y: np.ndarray,
            sample_weight: Any = None,
        ) -> _SpyClassifier:
            del sample_weight
            seen_cls_fit_indices.update(int(i) for i in X.index)
            self.classes_ = np.unique(y)
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(X), dtype=np.int64)

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            probs = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
            probs[:, 0] = 1.0
            return probs

    class _SpyRegressor(BaseEstimator, RegressorMixin):
        def fit(self, X: pd.DataFrame, y: np.ndarray) -> _SpyRegressor:
            del y
            seen_reg_fit_indices.update(int(i) for i in X.index)
            return self

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return np.zeros(len(X), dtype=np.float64)

    cls_trainer = CongestionTrainer(candidates={"spy_cls": _SpyClassifier()})
    cls_trainer.fit_and_select(x_tr, yc_tr, x_va, yc_va)
    cls_trainer.evaluate_test(x_te, yc_te)

    reg_trainer = DelayTrainer(candidates={"spy_reg": _SpyRegressor()})
    reg_trainer.fit_and_select(x_tr, yd_tr, x_va, yd_va)
    reg_trainer.evaluate_test(x_te, yd_te)

    assert seen_cls_fit_indices == train_indices
    assert seen_cls_fit_indices.isdisjoint(val_test_indices)
    assert seen_reg_fit_indices == train_indices
    assert seen_reg_fit_indices.isdisjoint(val_test_indices)


def test_metrics_calculation_with_zero_support_class_and_regression_clipping() -> None:
    """Test 4 (Spec 004 §7): Macro F1, matriz 4x4, soporte 0 y MAE con truncado >= 0."""
    # Clase 2 tiene soporte 0 en y_true y tampoco se predice -> F1_2 = 0.0.
    # Clase 0: TP=2, FP=0, FN=0 -> F1=1.0
    # Clase 1: TP=1, FP=1, FN=0 -> P=0.5, R=1.0, F1=2/3
    # Clase 3: TP=0, FP=0, FN=1 -> F1=0.0
    y_true = [0, 0, 1, 3]
    y_pred = [0, 0, 1, 1]

    cls_report = evaluate_classification(y_true, y_pred)
    assert len(cls_report["confusion_matrix_4x4"]) == 4
    assert all(len(row) == 4 for row in cls_report["confusion_matrix_4x4"])
    assert cls_report["confusion_matrix_4x4"][0] == [2, 0, 0, 0]
    assert cls_report["confusion_matrix_4x4"][1] == [0, 1, 0, 0]
    assert cls_report["confusion_matrix_4x4"][2] == [0, 0, 0, 0]
    assert cls_report["confusion_matrix_4x4"][3] == [0, 1, 0, 0]

    assert cls_report["per_class"]["2"]["support"] == 0
    assert cls_report["per_class"]["2"]["f1"] == pytest.approx(0.0)
    expected_macro_f1 = (1.0 + (2.0 / 3.0) + 0.0 + 0.0) / 4.0
    assert cls_report["macro_f1"] == pytest.approx(expected_macro_f1)
    assert cls_report["meets_target_macro_f1"] is False
    assert cls_report["target_status"] == "no_cumple"

    # Regresión: predicción negativa (-2.0) debe truncarse a 0.0 antes de calcular MAE/RMSE.
    reg_report = evaluate_regression(y_true=[0.0, 2.0, 4.0], y_pred=[-2.0, 1.0, 6.0])
    # Errores tras truncado [0.0, 1.0, 6.0]: |0-0|=0, |2-1|=1, |4-6|=2 -> MAE = 1.0
    assert reg_report["mae_min_per_km"] == pytest.approx(1.0)
    assert reg_report["rmse_min_per_km"] == pytest.approx(np.sqrt((0.0 + 1.0 + 4.0) / 3.0))
    assert reg_report["median_abs_error_min_per_km"] == pytest.approx(1.0)
    assert reg_report["n_samples"] == 3
    assert reg_report["meets_target_mae"] is True
    assert reg_report["target_status"] == "cumple"


def test_compute_supported_sensor_ids_returns_intersection() -> None:
    """supported_sensor_ids es la intersección de sensores válidos en ambas tareas."""
    train_df = pd.DataFrame({"sensor_id": [1001, 1002, 1003]})
    y_cls = pd.Series([0, 1, pd.NA], dtype="Int8")
    y_del = pd.Series([0.5, np.nan, 1.0], dtype="float32")
    assert compute_supported_sensor_ids(train_df, y_cls, y_del) == [1001]
