"""The window's progress: one bar for the long jobs, a status line with time left, the same in the log."""

from __future__ import annotations

import logging

import pytest

from alchemypose.gui.progress import JobProgress, eta

pytestmark = pytest.mark.gui


def test_time_left_comes_from_the_rate_so_far() -> None:
    assert eta(10.0, 100, 400) == "~30 s left"
    assert eta(60.0, 100, 400) == "~3 min left"
    assert eta(0.5, 10, 400) == "" and eta(10.0, 0, 400) == "" and eta(10.0, 400, 400) == ""


def test_a_job_shows_a_bar_a_status_and_logs_each_tenth(qtbot, caplog) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtWidgets import QWidget

    host = QWidget()
    qtbot.addWidget(host)
    lines: list[str] = []
    progress = JobProgress(host, lines.append)
    with caplog.at_level(logging.INFO, logger="alchemypose.gui"):
        for done in range(0, 101, 5):
            progress.update("Analysing the clip", done, 100)
        assert not progress.bar.isHidden() and progress.bar.value() == 100 and progress.active == "Analysing the clip"
        assert "Analysing the clip · 50/100 frames · 50%" in "\n".join(lines)
        progress.finish("100 frames")
    assert progress.bar.isHidden() and progress.active == ""
    logged = [r.getMessage() for r in caplog.records]
    assert sum("frames (" in m for m in logged) == 11, "one line at each tenth, 0 to 100%"
    assert logged[-1].startswith("Analysing the clip: done in") and logged[-1].endswith("· 100 frames")


def test_a_job_that_cannot_count_shows_a_busy_bar(qtbot) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtWidgets import QWidget

    host = QWidget()
    qtbot.addWidget(host)
    progress = JobProgress(host, lambda _line: None)
    progress.start("Loading the Unitree G1")
    assert progress.bar.maximum() == 0 and not progress.bar.isHidden()


def test_a_job_in_stages_counts_stages_not_frames(qtbot) -> None:  # type: ignore[no-untyped-def]
    from PySide6.QtWidgets import QWidget

    host = QWidget()
    qtbot.addWidget(host)
    lines: list[str] = []
    progress = JobProgress(host, lines.append)
    progress.stage("Fitting the body (GVHMR)", 3, 7, "2d pose")
    assert progress.bar.maximum() == 7 and progress.bar.value() == 2, "stage 3 under way: two done"
    assert lines[-1].startswith("Fitting the body (GVHMR) · 3/7 2d pose · ") and "frames" not in lines[-1]
