from __future__ import annotations

import unicodedata
from pathlib import Path, PurePosixPath


class LogicalPathError(ValueError):
    """A source path cannot be represented portably as a logical relative path."""


def normalize_source_path(source_path: str | Path) -> str:
    """Normalize a relative source path consistently across Windows and POSIX."""
    raw = unicodedata.normalize("NFC", str(source_path).replace("\\", "/"))
    parts = raw.split("/")
    invalid_windows_chars = set('<>:"|?*')
    reserved_windows_names = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                              *(f"LPT{i}" for i in range(1, 10))}
    if (not raw or PurePosixPath(raw).is_absolute()
            or any(part in {"", ".", ".."} for part in parts)
            or any(any(char in invalid_windows_chars or ord(char) < 32 for char in part) for part in parts)
            or any(part.endswith((".", " ")) or part.split(".")[0].upper() in reserved_windows_names
                   for part in parts)):
        raise LogicalPathError("Source path must be a portable relative path without traversal")
    return unicodedata.normalize("NFC", raw.lower())
