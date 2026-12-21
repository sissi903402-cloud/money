from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import config
from app.services import storage_roots


@pytest.fixture(autouse=True)
def restore_storage_config():
    original = dict(config.app)
    try:
        yield
    finally:
        config.app.clear()
        config.app.update(original)


def configure(current: Path, historical=()):
    config.app["data_root"] = str(current)
    config.app["historical_data_roots"] = [str(path) for path in historical]


def test_new_root_becomes_current_without_moving_old_tasks(tmp_path):
    old = tmp_path / "old"
    new = tmp_path / "new"
    (old / "tasks" / "old-task").mkdir(parents=True)
    configure(old)

    with patch.object(config, "save_config"):
        changed = storage_roots.set_current_root(new, active_batch_count=0)

    assert changed.path == new.resolve()
    assert storage_roots.current_root() == new.resolve()
    assert storage_roots.resolve_task_dir("old-task") == old / "tasks" / "old-task"
    assert storage_roots.resolve_task_dir("new-task", create=True) == new / "tasks" / "new-task"
    assert str(old.resolve()) in config.app["historical_data_roots"]


def test_unavailable_historical_root_does_not_hide_available_roots(tmp_path):
    current = tmp_path / "current"
    available = tmp_path / "available"
    unavailable = tmp_path / "unavailable"
    (current / "tasks").mkdir(parents=True)
    (available / "tasks" / "available-task").mkdir(parents=True)
    configure(current, [available, unavailable])

    roots = storage_roots.configured_roots()

    assert [root.available for root in roots] == [True, True, False]
    assert storage_roots.resolve_task_dir("available-task") == (
        available / "tasks" / "available-task"
    )


def test_root_change_is_rejected_while_batch_is_active(tmp_path):
    configure(tmp_path / "old")

    with pytest.raises(storage_roots.StorageRootBusyError):
        storage_roots.set_current_root(tmp_path / "new", active_batch_count=1)


def test_validate_root_rejects_project_and_filesystem_roots(tmp_path):
    project = Path(storage_roots._project_root())
    assert storage_roots.validate_root(project).writable is False
    assert storage_roots.validate_root(project.anchor).writable is False


def test_utils_task_dir_reads_historical_and_creates_new_in_current(tmp_path):
    from app.utils import utils

    current = tmp_path / "current"
    historical = tmp_path / "historical"
    (historical / "tasks" / "existing").mkdir(parents=True)
    configure(current, [historical])

    assert Path(utils.task_dir("existing")) == historical / "tasks" / "existing"
    assert Path(utils.task_dir("new")) == current / "tasks" / "new"
    assert Path(utils.storage_dir("cache", create=True)) == current / "cache"

