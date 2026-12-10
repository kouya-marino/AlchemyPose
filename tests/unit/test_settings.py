"""What the user chose once is remembered (their own files, pointed at, never copied)."""

from __future__ import annotations

from pathlib import Path

import pytest

from alchemypose import settings


def test_a_path_is_remembered_and_forgotten(tmp_path: Path) -> None:
    urdf = tmp_path / "main_inspire.urdf"
    urdf.write_text("<robot/>")
    assert settings.remembered(settings.TRAINING_URDF) is None
    settings.remember(settings.TRAINING_URDF, urdf)
    assert settings.remembered(settings.TRAINING_URDF) == urdf.resolve()
    assert str(urdf.resolve()) in settings.settings_file().read_text(), "a path, not the file"
    settings.remember(settings.TRAINING_URDF, None)
    assert settings.remembered(settings.TRAINING_URDF) is None


def test_a_file_that_has_gone_is_not_returned(tmp_path: Path) -> None:
    urdf = tmp_path / "moved.urdf"
    urdf.write_text("<robot/>")
    settings.remember(settings.TRAINING_URDF, urdf)
    urdf.unlink()
    assert settings.remembered(settings.TRAINING_URDF) is None


def test_the_environment_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kept, named = tmp_path / "kept.urdf", tmp_path / "named.urdf"
    kept.write_text("<robot/>")
    named.write_text("<robot/>")
    settings.remember(settings.TRAINING_URDF, kept)
    monkeypatch.setenv("ALCHEMYPOSE_TRAINING_URDF", str(named))
    assert settings.remembered(settings.TRAINING_URDF) == named


def test_an_unreadable_file_is_empty_and_rewritten(tmp_path: Path) -> None:
    settings.settings_file().parent.mkdir(parents=True, exist_ok=True)
    settings.settings_file().write_text("{not json")
    assert settings.remembered(settings.TRAINING_URDF) is None
    urdf = tmp_path / "x.urdf"
    urdf.write_text("<robot/>")
    settings.remember(settings.TRAINING_URDF, urdf)
    assert settings.remembered(settings.TRAINING_URDF) == urdf.resolve()
