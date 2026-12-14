import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui


@pytest.fixture
def reporter():  # type: ignore[no-untyped-def]
    """A Reporter that records instead of opening modals.

    Constructing a real modal while a worker thread is alive has segfaulted in
    sibling projects; tests must never do it.
    """
    from alchemypose.gui.reporting import SilentReporter

    return SilentReporter()


@pytest.fixture(autouse=True)
def _private_retarget_cache(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retargets kept on disk go to a folder of this test's own, never the user's cache."""
    from alchemypose.robot import cache

    folder = tmp_path_factory.mktemp("retargets")
    monkeypatch.setattr(cache, "retarget_cache_dir", lambda: folder)
