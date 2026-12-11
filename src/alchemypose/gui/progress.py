"""One progress bar for the window's long jobs, and the same progress in the log.

The jobs that take long enough to wonder about — the clip's analysis, the
G1's retarget, loading the G1 or a fitted body — each report here: a bar at
the right of the status bar (busy when the job cannot count), and a line of
status with what it is doing, how far, and roughly how long is left. With
``alchemypose --verbose`` the same goes to the terminal, at each tenth and at
the end, with the time it took.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from PySide6.QtWidgets import QProgressBar, QWidget

_log = logging.getLogger("alchemypose.gui")


def eta(elapsed: float, done: int, total: int) -> str:
    """Roughly how long is left, from the rate so far ('' until there is a rate to go by)."""
    if done <= 0 or total <= done or elapsed < 1.0:
        return ""
    left = elapsed * (total - done) / done
    return f"~{left:.0f} s left" if left < 90 else f"~{left / 60:.0f} min left"


class JobProgress:
    """A progress bar and a status line for one job at a time."""

    def __init__(self, parent: QWidget, status: Callable[[str], None]) -> None:
        self.bar = QProgressBar(parent)
        self.bar.setMaximumWidth(220)
        self.bar.setTextVisible(True)
        self.bar.hide()
        self._status = status
        self._label = ""
        self._started = 0.0
        self._tenth = -1

    @property
    def active(self) -> str:
        """The job under way ('' when none)."""
        return self._label

    def start(self, label: str, total: int = 0) -> None:
        """Begin ``label``; ``total`` steps, or 0 for a job that cannot count (the bar just moves)."""
        self._label, self._started, self._tenth = label, time.monotonic(), -1
        self.bar.setRange(0, max(total, 0))
        self.bar.setValue(0)
        self.bar.setFormat("%p%" if total > 0 else "")
        self.bar.show()
        self._status(f"{label} ...")
        _log.info("%s ...", label)

    def update(self, label: str, done: int, total: int) -> None:
        """``done`` of ``total`` steps (frames) of ``label``; starts the job if it is not the one under way."""
        if label != self._label:
            self.start(label, total)
        if self.bar.maximum() != total:
            self.bar.setRange(0, total)
            self.bar.setFormat("%p%")
        self.bar.setValue(min(done, total))
        elapsed = time.monotonic() - self._started
        percent = 100 * done // max(total, 1)
        left = eta(elapsed, done, total)
        self._status(f"{label} · {done}/{total} frames · {percent}%" + (f" · {left}" if left else ""))
        tenth = 10 * done // max(total, 1)
        if tenth != self._tenth:
            self._tenth = tenth
            _log.info("%s: %d/%d frames (%d%%), %.1f s", label, done, total, percent, elapsed)

    def stage(self, label: str, index: int, count: int, name: str) -> None:
        """Stage ``index`` of ``count`` (``name``) of a job that goes in stages rather than frames."""
        if label != self._label:
            self.start(label, count)
        self.bar.setRange(0, count)
        self.bar.setFormat("%v/%m")
        self.bar.setValue(max(index - 1, 0))
        elapsed = time.monotonic() - self._started
        self._status(f"{label} · {index}/{count} {name} · {elapsed:.0f} s")
        _log.info("%s: %d/%d %s, %.1f s", label, index, count, name, elapsed)

    def finish(self, message: str = "") -> None:
        """End the job under way; ``message`` (if any) goes to the log with the time it took."""
        if self._label:
            _log.info("%s: done in %.1f s%s", self._label, time.monotonic() - self._started,
                      f" · {message}" if message else "")
        self._label = ""
        self.bar.hide()
