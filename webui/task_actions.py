import os
import subprocess
import sys
from pathlib import Path


def open_directory(directory, *, platform=None):
    """用桌面系统的文件管理器打开目录。"""
    directory_path = str(Path(directory).resolve())
    current_platform = platform or sys.platform

    try:
        if current_platform == "darwin":
            subprocess.Popen(["open", directory_path])
        elif current_platform.startswith("win"):
            os.startfile(directory_path)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", directory_path])
    except OSError:
        return False
    return True
