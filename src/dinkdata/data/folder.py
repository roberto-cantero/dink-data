"""A local folder laid out like the R2 bucket, used in place of R2.

`dink eval` reads one by default, so it works offline, and tests use one instead of R2. Paths
are the bucket's, such as `labels/gold-events/{video_id}/{labeller}/v{n}.json`. The ETag is
the MD5 of the file, as R2 gives for a single-part upload. `put_if` checks and writes in two
steps, so it guards against a writer in the same process, not one in another process.
"""

import hashlib
import shutil
from pathlib import Path, PurePosixPath


class FolderStore:
    """Files under `root`, with the same paths as in R2. Implements `r2.ListingStore`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def exists(self, path: str) -> bool:
        return self._path(path).is_file()

    def get(self, path: str, local: Path) -> None:
        shutil.copyfile(self._path(path), local)

    def put(self, local: Path, path: str, overwrite: bool = False) -> None:
        if self.exists(path) and not overwrite:
            raise FileExistsError(path)
        self._write(local, path)

    def get_versioned(self, path: str, local: Path) -> str | None:
        if not self.exists(path):
            return None
        self.get(path, local)
        return self._etag(path)

    def put_if(self, local: Path, path: str, etag: str | None) -> bool:
        current = self._etag(path) if self.exists(path) else None
        if current != etag:
            return False
        self._write(local, path)
        return True

    def files(self, folder: str) -> list[str]:
        """Every file under `folder`, relative to it, as `rclone lsf -R --files-only` lists."""
        base = self._path(folder)
        if not base.is_dir():
            return []
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())

    def _path(self, path: str) -> Path:
        parts = PurePosixPath(path)
        if parts.is_absolute() or ".." in parts.parts:
            raise ValueError(f"{path} must be a bucket path inside the folder")
        return self.root.joinpath(*parts.parts)

    def _etag(self, path: str) -> str:
        return hashlib.md5(self._path(path).read_bytes()).hexdigest()

    def _write(self, local: Path, path: str) -> None:
        target = self._path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)
