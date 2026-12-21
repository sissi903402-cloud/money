import os
from unittest.mock import patch

from webui import task_actions


def test_windows_open_directory_uses_native_path(tmp_path):
    task_dir = tmp_path / "中文任务"
    task_dir.mkdir()

    with patch.object(os, "startfile") as startfile:
        task_actions.open_directory(task_dir, platform="win32")

    startfile.assert_called_once_with(str(task_dir.resolve()))


def test_windows_open_directory_reports_blocked_desktop_launch(tmp_path):
    task_dir = tmp_path / "blocked-task"
    task_dir.mkdir()

    with patch.object(
        os,
        "startfile",
        side_effect=PermissionError("desktop launch blocked"),
    ):
        opened = task_actions.open_directory(task_dir, platform="win32")

    assert opened is False
