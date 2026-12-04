"""Tests estáticos de aislamiento de dependencias entre capas (Spec 001 §3.2)."""

from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = PROJECT_ROOT / "src" / "one_eye_monster"


def _extract_imported_modules(file_path: Path) -> set[str]:
    """Extrae los nombres de módulos importados por un fichero Python usando AST."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _internal_imports(file_path: Path) -> set[str]:
    """Devuelve solo los imports internos del paquete ``one_eye_monster``."""
    return {
        mod
        for mod in _extract_imported_modules(file_path)
        if mod == "one_eye_monster" or mod.startswith("one_eye_monster.")
    }


def test_contracts_has_no_internal_project_imports() -> None:
    """models/contracts.py no puede importar ningún otro módulo del proyecto."""
    assert _internal_imports(PKG_ROOT / "models" / "contracts.py") == set()


def test_errors_has_no_internal_project_imports() -> None:
    """models/errors.py no puede importar ningún otro módulo del proyecto."""
    assert _internal_imports(PKG_ROOT / "models" / "errors.py") == set()


def test_request_validation_only_imports_contracts_and_errors() -> None:
    """models/request_validation.py solo puede importar contracts y errors del proyecto."""
    allowed_internal = {
        "one_eye_monster.models.contracts",
        "one_eye_monster.models.errors",
    }
    actual = _internal_imports(PKG_ROOT / "models" / "request_validation.py")
    assert actual <= allowed_internal


def test_tui_layer_respects_dependency_boundaries() -> None:
    """tui/ solo puede importar contracts, errors, request_validation y módulos de tui."""
    allowed_internal_prefixes = (
        "one_eye_monster.models.contracts",
        "one_eye_monster.models.errors",
        "one_eye_monster.models.request_validation",
        "one_eye_monster.tui",
    )
    forbidden_external_roots = {
        "pandas",
        "numpy",
        "sklearn",
        "xgboost",
        "urllib",
        "http",
        "requests",
        "httpx",
        "joblib",
    }

    tui_files = sorted((PKG_ROOT / "tui").rglob("*.py"))
    assert tui_files, "Debe existir al menos un fichero en src/one_eye_monster/tui/."

    for py_file in tui_files:
        all_imports = _extract_imported_modules(py_file)
        for mod in all_imports:
            root = mod.split(".", maxsplit=1)[0]
            assert root not in forbidden_external_roots, (
                f"{py_file.name} importa una dependencia prohibida para TUI: {mod}"
            )
            if mod == "one_eye_monster" or mod.startswith("one_eye_monster."):
                assert mod.startswith(allowed_internal_prefixes), (
                    f"{py_file.name} viola el aislamiento de capas importando: {mod}"
                )


def test_data_layer_never_imports_models_or_tui() -> None:
    """data/ no puede importar de models/ ni de tui/ según Spec 001 §3.2."""
    data_files = sorted((PKG_ROOT / "data").rglob("*.py"))
    assert data_files, "Debe existir al menos un fichero en src/one_eye_monster/data/."

    for py_file in data_files:
        for mod in _internal_imports(py_file):
            assert not mod.startswith("one_eye_monster.models"), (
                f"{py_file.name} no puede importar de models/: {mod}"
            )
            assert not mod.startswith("one_eye_monster.tui"), (
                f"{py_file.name} no puede importar de tui/: {mod}"
            )


def test_features_layer_respects_dependency_boundaries() -> None:
    """features/ no puede importar de tui/, models/ ni librerías de red (Spec 001 §3.2)."""
    forbidden_external_roots = {"urllib", "http", "requests", "httpx", "rich", "textual"}
    feature_files = sorted((PKG_ROOT / "features").rglob("*.py"))
    assert feature_files, "Debe existir al menos un fichero en src/one_eye_monster/features/."

    for py_file in feature_files:
        for mod in _extract_imported_modules(py_file):
            root = mod.split(".", maxsplit=1)[0]
            assert root not in forbidden_external_roots, (
                f"{py_file.name} importa una dependencia prohibida para features/: {mod}"
            )
            assert not mod.startswith("one_eye_monster.models"), (
                f"{py_file.name} no puede importar de models/: {mod}"
            )
            assert not mod.startswith("one_eye_monster.tui"), (
                f"{py_file.name} no puede importar de tui/: {mod}"
            )


def test_inference_layer_respects_dependency_boundaries() -> None:
    """models/inference.py no puede importar red, caché, disco, calendario, data ni TUI."""
    inference_file = PKG_ROOT / "models" / "inference.py"
    forbidden_external_roots = {
        "urllib",
        "http",
        "requests",
        "httpx",
        "pathlib",
        "rich",
        "textual",
        "zoneinfo",
    }
    allowed_internal = {
        "one_eye_monster.models.contracts",
        "one_eye_monster.models.errors",
        "one_eye_monster.models.artifact",
    }

    for mod in _extract_imported_modules(inference_file):
        root = mod.split(".", maxsplit=1)[0]
        assert root not in forbidden_external_roots, (
            f"inference.py importa una dependencia prohibida: {mod}"
        )
        if mod == "one_eye_monster" or mod.startswith("one_eye_monster."):
            assert mod in allowed_internal, (
                f"inference.py viola el aislamiento de capas importando: {mod}"
            )


def test_service_layer_never_imports_tui_or_training() -> None:
    """models/service.py no puede importar tui/ (rich, textual) ni models.training."""
    service_file = PKG_ROOT / "models" / "service.py"
    forbidden_external_roots = {"rich", "textual"}
    for mod in _extract_imported_modules(service_file):
        root = mod.split(".", maxsplit=1)[0]
        assert root not in forbidden_external_roots, (
            f"service.py importa una dependencia visual prohibida: {mod}"
        )
        assert not mod.startswith("one_eye_monster.tui"), (
            f"service.py no puede importar de tui/: {mod}"
        )
        assert not mod.startswith("one_eye_monster.models.training"), (
            f"service.py no puede importar de models.training: {mod}"
        )




