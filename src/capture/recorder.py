from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

TIMESTAMPS_FILE = "timestamps.csv"


class FrameRecorder:
    """Saves raw frames at a fixed interval into one folder per session, to build datasets for training."""

    def __init__(self, root: Path, interval_seconds: float) -> None:
        self._directory = root / time.strftime("session_%Y%m%d_%H%M%S")
        self._interval = interval_seconds
        self._last_saved = float("-inf")
        self._count = 0

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def count(self) -> int:
        return self._count

    def maybe_save(self, frame: np.ndarray, timestamp: float) -> Path | None:
        if timestamp - self._last_saved < self._interval:
            return None
        self._directory.mkdir(parents=True, exist_ok=True)
        self._count += 1
        path = self._directory / f"frame_{self._count:05d}.png"
        ok, encoded = cv2.imencode(".png", frame)
        if not ok:
            raise OSError(f"Falha ao codificar {path}")
        encoded.tofile(str(path))
        with (self._directory / TIMESTAMPS_FILE).open("a", encoding="utf-8") as log:
            log.write(f"{path.name},{timestamp:.3f}\n")
        self._last_saved = timestamp
        return path
