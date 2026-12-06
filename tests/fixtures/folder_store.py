"""The production folder store, with hooks that tests use to watch and race its writes."""

from collections.abc import Callable
from pathlib import Path

from dinkdata.data import folder


class FolderStore(folder.FolderStore):
    """A folder standing in for R2 that records every upload.

    `before_write`, when set, runs with the path just before any write that replaces a file.
    A test uses it to run a second writer between the first one's read and its write.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.puts: list[str] = []
        self.before_write: Callable[[str], None] | None = None

    def put(self, local: Path, path: str, overwrite: bool = False) -> None:
        if overwrite and self.before_write is not None:
            self.before_write(path)
        super().put(local, path, overwrite)

    def put_if(self, local: Path, path: str, etag: str | None) -> bool:
        if self.before_write is not None:
            self.before_write(path)
        return super().put_if(local, path, etag)

    def _write(self, local: Path, path: str) -> None:
        super()._write(local, path)
        self.puts.append(path)
