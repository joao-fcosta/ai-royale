from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from src.vision.layout import ArenaGrid
from src.vision.state_extractor import Detection

logger = logging.getLogger(__name__)

CROP_SIZE = 48
UNLABELED_DIR = "_novos"


def troop_crop(frame: np.ndarray, detection: Detection, grid: ArenaGrid) -> np.ndarray | None:
    """Square crop around a detected unit, from just above its badge down to its feet, at a fixed size."""
    tile = grid.tile_width
    cx = detection.box.center[0]
    top = detection.box.y0 - 0.3 * tile
    x0, x1 = round(cx - tile), round(cx + tile)
    y0, y1 = round(top), round(top + 2 * tile)
    height, width = frame.shape[:2]
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None
    return cv2.resize(frame[y0:y1, x0:x1], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def _gradient_histogram(gray: np.ndarray, cells: int = 4, bins: int = 9) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle %= 180
    size = gray.shape[0] // cells
    histograms = []
    for row in range(cells):
        for col in range(cells):
            cell = (slice(row * size, (row + 1) * size), slice(col * size, (col + 1) * size))
            histograms.append(np.histogram(angle[cell], bins=bins, range=(0, 180), weights=magnitude[cell])[0])
    result = np.concatenate(histograms).astype(np.float32)
    return result / (np.linalg.norm(result) + 1e-6)


def troop_features(crop: np.ndarray) -> np.ndarray:
    """Color of the unit (grass and dirt path masked out, badge strip dropped) plus its silhouette's gradients."""
    body = crop[14:, 6:-6]
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (28, 70, 90), (52, 255, 255))
    path = cv2.inRange(hsv, (8, 40, 120), (22, 160, 230))
    keep = cv2.bitwise_not(grass | path)
    histogram = cv2.calcHist([hsv], [0, 1], keep, [18, 4], [0, 180, 0, 256]).flatten()
    histogram = np.sqrt(histogram / (histogram.sum() + 1e-6))
    gray = cv2.cvtColor(cv2.resize(body, (32, 32)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    coverage = float(keep.mean() / 255.0)
    features = np.concatenate([histogram, 0.5 * _gradient_histogram(gray), [coverage]]).astype(np.float32)
    return features / (np.linalg.norm(features) + 1e-6)


class TroopMatch(NamedTuple):
    name: str | None
    score: float


@dataclass(frozen=True)
class _Example:
    name: str
    features: np.ndarray


class TroopClassifier:
    """k-nearest-neighbour vote over a library of labeled crops: one folder per troop, named after it.

    A single crop is noisy (animation frame, overlap, effects), so callers should vote over a whole track.
    """

    def __init__(self, names: list[str], features: np.ndarray, k: int = 7) -> None:
        self._names = names
        self._features = features
        self._k = k

    @classmethod
    def load(cls, directory: Path, k: int = 7) -> TroopClassifier:
        names, features = [], []
        folders = sorted(p for p in directory.iterdir() if p.is_dir()) if directory.is_dir() else []
        for folder in folders:
            if folder.name.startswith("_"):
                continue
            for path in sorted(folder.glob("*.png")):
                image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    names.append(folder.name.lower())
                    features.append(troop_features(image))
        matrix = np.array(features, dtype=np.float32) if features else np.zeros((0, 1), np.float32)
        return cls(names, matrix, k)

    @property
    def troops(self) -> list[str]:
        return sorted(set(self._names))

    def __len__(self) -> int:
        return len(self._names)

    def classify(self, crop: np.ndarray) -> TroopMatch:
        return self.classify_features(troop_features(crop))

    def classify_features(self, features: np.ndarray) -> TroopMatch:
        if not self._names:
            return TroopMatch(None, 0.0)
        similarity = self._features @ features
        nearest = np.argsort(similarity)[::-1][: self._k]
        votes = Counter(self._names[i] for i in nearest)
        name, count = votes.most_common(1)[0]
        return TroopMatch(name, count / len(nearest))

    def classify_track(self, crops: list[np.ndarray], min_agreement: float = 0.5) -> TroopMatch:
        """Majority vote over every crop of a track; None when no troop wins at least min_agreement."""
        matches = [self.classify(crop) for crop in crops]
        votes = Counter(match.name for match in matches if match.name is not None)
        if not votes:
            return TroopMatch(None, 0.0)
        name, count = votes.most_common(1)[0]
        agreement = count / len(matches)
        return TroopMatch(name if agreement >= min_agreement else None, agreement)
