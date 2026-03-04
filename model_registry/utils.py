import re
import hashlib
from pathlib import Path
from typing import Any, Optional
from datetime import datetime, timezone
import yaml

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_pathlike(x: Any) -> bool:
    return isinstance(x, (str, Path))


def _as_path_if_exists(x: Any) -> Optional[Path]:
    if not _is_pathlike(x):
        return None
    p = Path(x)
    return p if p.exists() else None

_VERSION_RE = re.compile(r"^version_(\d+)$")

def _get_last_version_of_experiment(exp_dir: Path) -> int:
    """Return last numeric version in exp_dir/ (version_1, version_2, ...) or 0 if none."""
    versions: list[int] = []
    if not exp_dir.exists():
        return 0
    for p in exp_dir.iterdir():
        if not p.is_dir():
            continue
        m = _VERSION_RE.match(p.name)
        if m:
            versions.append(int(m.group(1)))
    return max(versions) if versions else 0


class YamlAccess:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def get(self) -> dict:
        """Safe read: returns {} if file doesn't exist or is empty."""
        if not self.path.exists():
            return {}
        with open(self.path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data or {}

    def save_all(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                data,
                f,
                allow_unicode=True,
                sort_keys=True,)

    def save_part(self, data: dict) -> None:
        past = self.get()
        merged = past | data
        self.save_all(merged)

