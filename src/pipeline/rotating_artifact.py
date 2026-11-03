from pathlib import Path


class RotatingArtifact:
    """Size-bounded UTF-8 diagnostic stream; keep complete JSONL records."""

    def __init__(self, path: Path, *, max_bytes: int, backups: int = 3):
        if max_bytes <= 0 or backups < 1:
            raise ValueError("Positive size and at least one backup are required")
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.backups = backups
        self._file = self.path.open("ab")
        self._size = self.path.stat().st_size

    def write(self, text: str) -> None:
        data = text.encode("utf-8")
        if self._size and self._size + len(data) > self.max_bytes:
            self._file.close()
            for index in range(self.backups, 0, -1):
                source = self.path if index == 1 else Path(f"{self.path}.{index - 1}")
                if source.exists():
                    source.replace(Path(f"{self.path}.{index}"))
            self._file = self.path.open("wb")
            self._size = 0
        self._file.write(data)
        self._size += len(data)

    def close(self) -> None:
        self._file.close()
