"""Shared path checks; no cluster connection or process execution."""
from pathlib import Path
import re
import stat

class SafetyError(RuntimeError):
    pass


def check_path(value, *, roots=None):
    """Reject forbidden text and symlink ancestors BEFORE following any link.

    Inspect mount-table metadata only; never probe a mounted target. Unknown
    mount aliases still require operator provenance review, not guessed access.
    """
    text = str(value)
    normalized = text.replace("\\", "/")
    if not text or text.strip() != text or not normalized.startswith("/"):
        raise SafetyError("an unpadded absolute local path is required")
    parts = normalized.split("/")
    if ".." in parts or any(p.lower() == "storage" for p in parts):
        raise SafetyError("forbidden storage/parent path")
    if "//" in normalized:
        raise SafetyError("network or ambiguous path is not accepted")
    path = Path(normalized)
    if roots and not any(path == root or root in path.parents for root in roots):
        raise SafetyError("path is outside explicitly approved roots")
    current = Path("/")
    for part in path.parts[1:]:
        current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            break
        if stat.S_ISLNK(info.st_mode):
            raise SafetyError(f"symlink path is not accepted: {current}")
    # Reading /proc metadata does not touch the filesystems it describes.
    mountinfo = Path("/proc/self/mountinfo")
    if mountinfo.exists():
        for line in mountinfo.read_text(encoding="utf-8").splitlines():
            left, right = line.split(" - ", 1)
            mount = Path(_unescape(left.split()[4]))
            if path != mount and mount not in path.parents:
                continue
            source = _unescape(right.split()[1])
            if re.search(r"(^|[/@:])storage([/:]|$)", source, re.I):
                raise SafetyError("path is backed by a forbidden storage mount")
    return path


def _unescape(text):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), text)
