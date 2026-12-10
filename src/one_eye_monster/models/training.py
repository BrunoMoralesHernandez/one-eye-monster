"""Entrenamiento, balanceo en train, selección en validation y evaluación única en test."""

from __future__ import annotations

import gc
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_fscore_support,
)
from xgboost import XGBClassifier, XGBRegressor

from one_eye_monster.models.contracts import TrafficState

TARGET_MACRO_F1: float = 0.75
TARGET_MAE_MIN_PER_KM: float = 5.0
CANONICAL_CLASS_LABELS: tuple[int, ...] = (0, 1, 2, 3)


def compute_balanced_class_weights(
    y_train: Sequence[int] | np.ndarray | pd.Series,
) -> dict[int, float]:
    """Calcula pesos inversos de clase exclusivamente a partir de ``train`` (Spec 004 §4.2).

    Fórmula: ``w_c = N_train / (K_train * n_c)``.

    Args:
        y_train: Etiquetas válidas de clasificación en ``train``.

    Returns:
        Diccionario ``{clase: peso}`` para cada clase presente en ``train``.

    Raises:
        ValueError: Si ``y_train`` está vacío.
    """
    arr = np.asarray(y_train, dtype=np.int64).ravel()
    if arr.size == 0:
        raise ValueError("No se pueden calcular pesos de balanceo sobre un y_train vacío.")

    unique_classes, counts = np.unique(arr, return_counts=True)
    n_total = float(arr.size)
    k_classes = float(len(unique_classes))
    return {
        int(cls): n_total / (k_classes * float(cnt))
        for cls, cnt in zip(unique_classes, counts, strict=True)
    }


def compute_sample_weights(
    y_train: Sequence[int] | np.ndarray | pd.Series,
    class_weights: Mapping[int, float] | None = None,
) -> np.ndarray:
    """Devuelve el vector ``sample_weight`` correspondiente a ``y_train``."""
    arr = np.asarray(y_train, dtype=np.int64).ravel()
    weights = compute_balanced_class_weights(arr) if class_weights is None else class_weights
    return np.asarray([float(weights[int(label)]) for label in arr], dtype=np.float64)


def compute_supported_sensor_ids(
    train_df: pd.DataFrame,
    y_class_train: pd.Series,
    y_delay_train: pd.Series,
) -> list[int]:
    """Calcula la intersección de sensores con etiquetas válidas para ambas tareas en ``train``.

    Args:
        train_df: Partición de entrenamiento con columna ``sensor_id``.
        y_class_train: Serie ``traffic_state`` alineada con ``train_df``.
        y_delay_train: Serie ``delay_minutes_per_km`` alineada con ``train_df``.

    Returns:
        Lista ordenada de ``sensor_id`` soportados simultáneamente por ambos modelos.
    """
    if "sensor_id" not in train_df.columns:
        raise ValueError("train_df debe incluir la columna 'sensor_id'.")
    class_sensors = set(
        train_df.loc[y_class_train.notna(), "sensor_id"].astype("int64").tolist()
    )
    delay_sensors = set(
        train_df.loc[y_delay_train.notna(), "sensor_id"].astype("int64").tolist()
    )
    return sorted(int(s) for s in (class_sensors & delay_sensors))


def evaluate_classification(
    y_true: Sequence[int] | np.ndarray | pd.Series,
    y_pred: Sequence[int] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Calcula Macro F1, métricas por clase y matriz de confusión 4x4 (Spec 004 §4.3)."""
    true_arr = np.asarray(y_true, dtype=np.int64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.int64).ravel()
    if true_arr.size == 0 or true_arr.size != pred_arr.size:
        raise ValueError("y_true e y_pred deben ser no vacíos y tener la misma longitud.")

    labels = list(CANONICAL_CLASS_LABELS)
    macro_f1 = float(
        f1_score(true_arr, pred_arr, labels=labels, average="macro", zero_division=0.0)
    )
    precision, recall, f1_per_cls, support = precision_recall_fscore_support(
        true_arr,
        pred_arr,
        labels=labels,
        zero_division=0.0,
    )
    cm = confusion_matrix(true_arr, pred_arr, labels=labels)

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls_code in enumerate(labels):
        per_class[str(cls_code)] = {
            "name": TrafficState(cls_code).name,
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1_per_cls[idx]),
            "support": int(support[idx]),
        }

    meets_target = bool(macro_f1 > TARGET_MACRO_F1)
    return {
        "macro_f1": macro_f1,
        "retention_f1": float(f1_per_cls[3]),
        "n_samples": int(true_arr.size),
        "per_class": per_class,
        "confusion_matrix_4x4": [[int(v) for v in row] for row in cm.tolist()],
        "meets_target_macro_f1": meets_target,
        "target_status": "cumple" if meets_target else "no_cumple",
    }


def evaluate_regression(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Calcula MAE, RMSE y mediana del error absoluto aplicando truncado ``max(0, y_pred)``."""
    true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()
    if true_arr.size == 0 or true_arr.size != pred_arr.size:
        raise ValueError("y_true e y_pred deben ser no vacíos y tener la misma longitud.")

    clipped_pred = np.maximum(0.0, pred_arr)
    mae = float(mean_absolute_error(true_arr, clipped_pred))
    rmse = float(np.sqrt(mean_squared_error(true_arr, clipped_pred)))
    med_ae = float(median_absolute_error(true_arr, clipped_pred))
    meets_target = bool(mae < TARGET_MAE_MIN_PER_KM)

    return {
        "mae_min_per_km": mae,
        "rmse_min_per_km": rmse,
        "median_abs_error_min_per_km": med_ae,
        "n_samples": int(true_arr.size),
        "meets_target_mae": meets_target,
        "target_status": "cumple" if meets_target else "no_cumple",
    }


def _filter_valid_classification_rows(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray | Sequence[Any],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Filtra filas con etiqueta de clasificación válida (no nula)."""
    y_series = pd.Series(y, index=X.index) if not isinstance(y, pd.Series) else y.reindex(X.index)
    mask = y_series.notna()
    if bool(mask.all()):
        return X, y_series.astype("int64").to_numpy()
    return X.loc[mask], y_series.loc[mask].astype("int64").to_numpy()


def _filter_valid_regression_rows(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray | Sequence[Any],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Filtra filas con etiqueta de demora válida (finita y no nula)."""
    y_series = pd.Series(y, index=X.index) if not isinstance(y, pd.Series) else y.reindex(X.index)
    numeric = pd.to_numeric(y_series, errors="coerce").to_numpy(dtype=np.float64)
    mask = np.isfinite(numeric)
    if bool(mask.all()):
        return X, numeric
    return X.iloc[np.flatnonzero(mask)], numeric[mask]


class _ContiguousClassXGBClassifier(BaseEstimator, ClassifierMixin):
    """Adaptador ``XGBClassifier(objective='multi:softprob')`` seguro ante subconjuntos de clases."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        self.n_estimators: int = n_estimators
        self.max_depth: int = max_depth
        self.learning_rate: float = learning_rate
        self.random_state: int = random_state
        self.n_jobs: int = n_jobs

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray | Sequence[int],
        sample_weight: np.ndarray | None = None,
    ) -> _ContiguousClassXGBClassifier:
        """Ajusta ``XGBClassifier`` remapeando etiquetas presentes a ``0..K-1``."""
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        unique_classes = np.unique(y_arr)
        self.classes_: np.ndarray = unique_classes
        class_to_idx = {int(c): idx for idx, c in enumerate(unique_classes)}
        y_mapped = np.asarray([class_to_idx[int(c)] for c in y_arr], dtype=np.int64)

        if len(unique_classes) == 1:
            self._single_class_: int | None = int(unique_classes[0])
            self._estimator_: XGBClassifier | None = None
            return self

        self._single_class_ = None
        if len(unique_classes) == 2:
            estimator = XGBClassifier(
                objective="binary:logistic",
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                eval_metric="logloss",
            )
        else:
            estimator = XGBClassifier(
                objective="multi:softprob",
                num_class=len(unique_classes),
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                eval_metric="mlogloss",
            )

        estimator.fit(X, y_mapped, sample_weight=sample_weight)
        self._estimator_ = estimator
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Devuelve probabilidades alineadas con ``self.classes_``."""
        if self._single_class_ is not None:
            return np.ones((len(X), 1), dtype=np.float64)
        assert self._estimator_ is not None
        return np.asarray(self._estimator_.predict_proba(X), dtype=np.float64)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predice códigos de clase originales resolviendo empates por menor código."""
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return self.classes_[indices]


def default_classification_candidates(*, random_state: int = 42) -> dict[str, Any]:
    """Construye el catálogo de clasificadores candidatos aprobados (Spec 004 §4.1)."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=random_state),
        "xgboost": _ContiguousClassXGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=1,
        ),
    }


def default_regression_candidates(*, random_state: int = 42) -> dict[str, Any]:
    """Construye el catálogo de regresores candidatos aprobados (Spec 004 §4.1)."""
    return {
        "ridge": Ridge(random_state=random_state),
        "random_forest": RandomForestRegressor(
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=random_state),
        "xgboost": XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_state,
            n_jobs=1,
        ),
    }


class CongestionTrainer:
    """Entrena baseline y clasificadores balanceados en ``train`` y selecciona en ``validation``."""

    def __init__(
        self,
        *,
        random_state: int = 42,
        candidates: Mapping[str, Any] | None = None,
    ) -> None:
        """Inicializa el entrenador de clasificación multiclase.

        Args:
            random_state: Semilla determinista para todos los candidatos.
            candidates: Mapa opcional ``{nombre: estimador}`` para sobrescribir el
                catálogo por defecto en experimentos o tests.
        """
        self._random_state: int = int(random_state)
        self._candidates: dict[str, Any] = (
            default_classification_candidates(random_state=self._random_state)
            if candidates is None
            else dict(candidates)
        )
        if not self._candidates:
            raise ValueError("Debe proporcionarse al menos un clasificador candidato.")

        self.class_weights_: dict[int, float] = {}
        self.baseline_model_: DummyClassifier | None = None
        self.baseline_validation_metrics_: dict[str, Any] = {}
        self.candidates_validation_metrics_: dict[str, dict[str, Any]] = {}
        self.selected_model_name_: str | None = None
        self.selected_model_: Any | None = None
        self.test_metrics_: dict[str, Any] | None = None
        self._test_evaluated: bool = False

    def fit_and_select(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame,
        y_val: pd.Series | np.ndarray,
    ) -> tuple[str, Any]:
        """Ajusta baseline y candidatos solo en ``train`` y elige el mejor en ``validation``.

        Aplica balanceo por pesos inversos calculados exclusivamente sobre ``train``.
        ``validation`` no se rebalancea ni se utiliza para ningún ``fit``.

        Args:
            X_train: Matriz de features de entrenamiento.
            y_train: Etiquetas ``traffic_state`` de entrenamiento.
            X_val: Matriz de features de validación.
            y_val: Etiquetas ``traffic_state`` de validación.

        Returns:
            Tupla ``(nombre_modelo_ganador, estimador_ajustado)``.
        """
        x_tr, y_tr = _filter_valid_classification_rows(X_train, y_train)
        x_va, y_va = _filter_valid_classification_rows(X_val, y_val)
        if x_tr.empty or x_va.empty:
            raise ValueError("train y validation deben contener filas con etiquetas válidas.")

        # 1. Baseline DummyClassifier(strategy="prior") evaluado solo en validation.
        baseline = DummyClassifier(strategy="prior")
        baseline.fit(x_tr, y_tr)
        self.baseline_model_ = baseline
        self.baseline_validation_metrics_ = evaluate_classification(y_va, baseline.predict(x_va))

        # 2. Pesos de balanceo calculados exclusivamente sobre train.
        self.class_weights_ = compute_balanced_class_weights(y_tr)
        train_sample_weights = compute_sample_weights(y_tr, self.class_weights_)

        # 3. Entrenamiento y selección sobre validation (Macro F1, desempate F1 Retención).
        self.candidates_validation_metrics_ = {}
        best_name: str | None = None
        best_model: Any | None = None
        best_key: tuple[float, float, str] | None = None

        for name, estimator in self._candidates.items():
            model = clone(estimator)
            model.fit(x_tr, y_tr, sample_weight=train_sample_weights)
            val_preds = model.predict(x_va)
            metrics = evaluate_classification(y_va, val_preds)
            self.candidates_validation_metrics_[name] = metrics
            score_key = (float(metrics["macro_f1"]), float(metrics["retention_f1"]), name)
            print(
                f"[CongestionTrainer] {name}: val_macro_f1={score_key[0]:.4f}, "
                f"retention_f1={score_key[1]:.4f}",
                file=sys.stderr,
                flush=True,
            )
            if best_key is None or score_key > best_key:
                old_best = best_model
                best_key = score_key
                best_name = name
                best_model = model
                if old_best is not None:
                    del old_best
                    gc.collect()
            else:
                del model
                gc.collect()

        assert best_name is not None and best_model is not None
        self.selected_model_name_ = best_name
        self.selected_model_ = best_model
        self.test_metrics_ = None
        self._test_evaluated = False
        return best_name, self.selected_model_

    def evaluate_test(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Ejecuta la evaluación única y final del modelo ganador sobre ``test``.

        Raises:
            RuntimeError: Si aún no se ha ejecutado ``fit_and_select`` o si ``test``
                ya fue evaluado anteriormente.
        """
        if self.selected_model_ is None:
            raise RuntimeError("Debe ejecutar fit_and_select() antes de evaluate_test().")
        if self._test_evaluated:
            raise RuntimeError(
                "test ya fue evaluado una vez; está prohibido reevaluar o reajustar contra test."
            )

        x_te, y_te = _filter_valid_classification_rows(X_test, y_test)
        if x_te.empty:
            raise ValueError("test no contiene filas con etiquetas de clasificación válidas.")

        metrics = evaluate_classification(y_te, self.selected_model_.predict(x_te))
        self.test_metrics_ = metrics
        self._test_evaluated = True
        return metrics


class DelayTrainer:
    """Entrena baseline y regresores independientes en ``train`` y selecciona en ``validation``."""

    def __init__(
        self,
        *,
        random_state: int = 42,
        candidates: Mapping[str, Any] | None = None,
    ) -> None:
        """Inicializa el entrenador de regresión de demora en ``min/km``.

        Args:
            random_state: Semilla determinista para todos los candidatos.
            candidates: Mapa opcional ``{nombre: estimador}``.
        """
        self._random_state: int = int(random_state)
        self._candidates: dict[str, Any] = (
            default_regression_candidates(random_state=self._random_state)
            if candidates is None
            else dict(candidates)
        )
        if not self._candidates:
            raise ValueError("Debe proporcionarse al menos un regresor candidato.")

        self.baseline_model_: DummyRegressor | None = None
        self.baseline_validation_metrics_: dict[str, Any] = {}
        self.candidates_validation_metrics_: dict[str, dict[str, Any]] = {}
        self.selected_model_name_: str | None = None
        self.selected_model_: Any | None = None
        self.test_metrics_: dict[str, Any] | None = None
        self._test_evaluated: bool = False

    def fit_and_select(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame,
        y_val: pd.Series | np.ndarray,
    ) -> tuple[str, Any]:
        """Ajusta baseline y regresores solo en ``train`` y elige el de menor MAE en ``validation``.

        Args:
            X_train: Matriz de features de entrenamiento.
            y_train: Etiquetas ``delay_minutes_per_km`` de entrenamiento.
            X_val: Matriz de features de validación.
            y_val: Etiquetas ``delay_minutes_per_km`` de validación.

        Returns:
            Tupla ``(nombre_modelo_ganador, estimador_ajustado)``.
        """
        x_tr, y_tr = _filter_valid_regression_rows(X_train, y_train)
        x_va, y_va = _filter_valid_regression_rows(X_val, y_val)
        if x_tr.empty or x_va.empty:
            raise ValueError("train y validation deben contener filas con demoras válidas.")

        # 1. Baseline DummyRegressor(strategy="median") evaluado solo en validation.
        baseline = DummyRegressor(strategy="median")
        baseline.fit(x_tr, y_tr)
        self.baseline_model_ = baseline
        self.baseline_validation_metrics_ = evaluate_regression(y_va, baseline.predict(x_va))

        # 2. Entrenamiento y selección sobre validation (menor MAE, desempate menor RMSE).
        self.candidates_validation_metrics_ = {}
        best_name: str | None = None
        best_model: Any | None = None
        best_key: tuple[float, float, str] | None = None

        for name, estimator in self._candidates.items():
            model = clone(estimator)
            model.fit(x_tr, y_tr)
            val_preds = model.predict(x_va)
            metrics = evaluate_regression(y_va, val_preds)
            self.candidates_validation_metrics_[name] = metrics
            score_key = (
                float(metrics["mae_min_per_km"]),
                float(metrics["rmse_min_per_km"]),
                name,
            )
            print(
                f"[DelayTrainer] {name}: val_mae={score_key[0]:.4f} min/km, "
                f"rmse={score_key[1]:.4f}",
                file=sys.stderr,
                flush=True,
            )
            if best_key is None or score_key < best_key:
                old_best = best_model
                best_key = score_key
                best_name = name
                best_model = model
                if old_best is not None:
                    del old_best
                    gc.collect()
            else:
                del model
                gc.collect()

        assert best_name is not None and best_model is not None
        self.selected_model_name_ = best_name
        self.selected_model_ = best_model
        self.test_metrics_ = None
        self._test_evaluated = False
        return best_name, self.selected_model_

    def evaluate_test(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Ejecuta la evaluación única y final del regresor ganador sobre ``test``.

        Raises:
            RuntimeError: Si aún no se ha ejecutado ``fit_and_select`` o si ``test``
                ya fue evaluado anteriormente.
        """
        if self.selected_model_ is None:
            raise RuntimeError("Debe ejecutar fit_and_select() antes de evaluate_test().")
        if self._test_evaluated:
            raise RuntimeError(
                "test ya fue evaluado una vez; está prohibido reevaluar o reajustar contra test."
            )

        x_te, y_te = _filter_valid_regression_rows(X_test, y_test)
        if x_te.empty:
            raise ValueError("test no contiene filas con etiquetas de demora válidas.")

        metrics = evaluate_regression(y_te, self.selected_model_.predict(x_te))
        self.test_metrics_ = metrics
        self._test_evaluated = True
        return metrics
