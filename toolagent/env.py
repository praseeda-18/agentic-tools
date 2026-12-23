"""Loads KEY=value lines from .env in the project folder. Real environment variables win."""
import os
from pathlib import Path


def load_env(path: Path = Path(__file__).resolve().parent.parent / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():     # -sig: Notepad may add a BOM
        key, sep, value = line.strip().partition("=")
        value = value.strip().strip("\"'")
        if sep and value and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value)
