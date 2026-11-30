"""Persistent last-directory settings."""

import os
from pathlib import Path


def last_directory_file() -> Path:
    """Resolve the XDG or default settings-file location.
    @return The XDG or fallback configuration path.
    @throws None
    """
    config_root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return config_root / "sound-analysis" / "last_directory"


def read_last_directory() -> tuple[Path, OSError | None]:
    """Load the last directory or fall back to the home directory.
    @return (directory, read error) using home for invalid saved paths.
    @throws None
    """
    home = Path.home()
    path = last_directory_file()
    try:
        saved = path.read_text(encoding="utf-8").strip()
        if saved and Path(saved).is_dir():
            return Path(saved), None
    except FileNotFoundError:
        return home, None
    except OSError as error:
        return home, error
    return home, None


def write_last_directory(directory: Path) -> OSError | None:
    """Persist the most recently opened WAV directory.
    @param directory: Directory to persist.
    @return Filesystem error, or None on success.
    @throws None
    """
    path = last_directory_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(directory), encoding="utf-8")
    except OSError as error:
        return error
    return None
