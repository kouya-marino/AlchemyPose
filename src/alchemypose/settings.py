"""What the user chose once and should not be asked again: a small JSON file in their config folder.

Three paths, so far: the URDF a BeyondMimic policy is trained on, the SMPL-X
model, and the folder of the user's GVHMR install.
All are the user's own, which this package must not ship — the
training URDF is the user's robot (a G1 with Inspire hands grafted on, its
masses theirs), the SMPL-X model MPI's to license — so they are pointed at,
never copied. The file is ``settings.json`` under the platform's per-user
config folder (``~/.config/alchemypose`` on Linux), or under
``ALCHEMYPOSE_CONFIG_DIR``. An environment variable for a path wins over the
file, so a script can pin one without touching it.

A file that cannot be read is treated as empty and rewritten on the next save:
losing a remembered path means one more dialog, never a crash.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from platformdirs import user_config_dir

_log = logging.getLogger(__name__)

TRAINING_URDF = "training_urdf"
SMPLX_MODEL = "smplx_model"
GVHMR = "gvhmr"
#: The environment variable that overrides each remembered path.
ENVIRONMENT = {
    TRAINING_URDF: "ALCHEMYPOSE_TRAINING_URDF", SMPLX_MODEL: "ALCHEMYPOSE_SMPLX_MODEL", GVHMR: "ALCHEMYPOSE_GVHMR",
}
#: Remembered folders rather than files.
FOLDERS = {GVHMR}


def settings_file() -> Path:
    override = os.environ.get("ALCHEMYPOSE_CONFIG_DIR")
    return Path(override or user_config_dir("alchemypose")) / "settings.json"


def _read() -> dict[str, str]:
    path = settings_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        _log.warning("ignoring unreadable settings %s (%s)", path, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}


def remembered(key: str) -> Path | None:
    """The path for ``key``: its environment variable, else what was remembered — if that file still exists."""
    named = os.environ.get(ENVIRONMENT.get(key, ""), "")
    for value in (named, _read().get(key, "")):
        if value:
            path = Path(value).expanduser()
            if path.is_dir() and key == SMPLX_MODEL:
                path = path / "SMPLX_NEUTRAL.npz"
            if path.is_dir() if key in FOLDERS else path.is_file():
                return path
    return None


def remember(key: str, path: Path | None) -> None:
    """Keep ``path`` for ``key`` (``None``: forget it)."""
    data = _read()
    if path is None:
        data.pop(key, None)
    else:
        data[key] = str(Path(path).expanduser().resolve())
    target = settings_file()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        _log.warning("could not save settings to %s (%s)", target, exc)
