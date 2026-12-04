"""Tests de humo para verificar la estructura base del paquete."""

from __future__ import annotations

import one_eye_monster
import one_eye_monster.data
import one_eye_monster.features
import one_eye_monster.main
import one_eye_monster.models
import one_eye_monster.tui


def test_package_imports() -> None:
    """Verifica que los paquetes principales se importan correctamente."""
    assert one_eye_monster is not None
    assert callable(one_eye_monster.main.main)
