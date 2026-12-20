from __future__ import annotations

import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

TIMESTAMPS_FILE = "timestamps.csv"
PNG_COMPRESSION = 1


class FrameRecorder:
    """Saves raw frames at a fixed interval into one folder per session, to build datasets for training.

    Encoding a PNG takes tens of milliseconds, so frames are written by a single background thread (which
    keeps them in order) instead of slowing down the analysis loop.
    """

    def __init__(self, root: Path, interval_seconds: float) -> None:
        self._directory = root / time.strftime("session_%Y%m%d_%H%M%S")
        self._interval = interval_seconds
        self._last_saved = float("-inf")
        self._count = 0
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recorder")

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def count(self) -> int:
        return self._count

    def maybe_save(self, frame: np.ndarray, timestamp: float) -> Future | None:
        if timestamp - self._last_saved < self._interval:
            return None
        self._count += 1
        self._last_saved = timestamp
        path = self._directory / f"frame_{self._count:05d}.png"
        future = self._writer.submit(self._write, path, frame.copy(), timestamp)
        future.add_done_callback(self._report_failure)
        return future

    def _write(self, path: Path, frame: np.ndarray, timestamp: float) -> Path:
        self._directory.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
        if not ok:
            raise OSError(f"Falha ao codificar {path}")
        encoded.tofile(str(path))
        with (self._directory / TIMESTAMPS_FILE).open("a", encoding="utf-8") as log:
            log.write(f"{path.name},{timestamp:.3f}\n")
        return path

    @staticmethod
    def _report_failure(future: Future) -> None:
        if future.exception() is not None:
            logger.error("Falha ao gravar frame: %s", future.exception())

    def close(self) -> None:
        self._writer.shutdown(wait=True)
