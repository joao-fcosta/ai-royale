from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

UNKNOWN_PREFIX = "carta_"


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Falha ao codificar {path}")
    encoded.tofile(str(path))


def _read_image(path: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


@dataclass(frozen=True)
class CardTemplate:
    name: str
    pattern: np.ndarray


class CardMatch(NamedTuple):
    name: str | None
    score: float
    margin: float


class CardClassifier:
    """Identifies card art by normalized correlation in grayscale, so colored and grayed-out cards both match.

    Histogram equalization undoes the extra fading applied to cards on cooldown. Besides the best score, the
    margin over the runner-up tells a confident match from an ambiguous one.

    Crops are resized to a canonical size (hand slots and the smaller "next" slot alike); the template is the
    inner part of the canonical crop and slides over the query to absorb small offsets such as a raised card.
    """

    CANONICAL_SIZE = (72, 88)
    SEARCH_MARGIN = 12
    CROP_INSET = 0.06

    def __init__(self, templates: list[CardTemplate] | None = None) -> None:
        self._templates = list(templates or [])

    @classmethod
    def load(cls, directory: Path) -> CardClassifier:
        templates = []
        for path in sorted(directory.glob("*.png")) if directory.is_dir() else []:
            image = _read_image(path)
            if image is None:
                logger.warning("Template ilegivel ignorado: %s", path)
                continue
            templates.append(CardTemplate(path.stem.lower(), cls._pattern(image)))
        return cls(templates)

    @property
    def names(self) -> list[str]:
        return [template.name for template in self._templates]

    def __len__(self) -> int:
        return len(self._templates)

    @classmethod
    def canonical(cls, crop: np.ndarray) -> np.ndarray:
        height, width = crop.shape[:2]
        dx, dy = int(width * cls.CROP_INSET), int(height * cls.CROP_INSET)
        inner = crop[dy : height - dy, dx : width - dx]
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if inner.ndim == 3 else inner
        return cv2.equalizeHist(cv2.resize(gray, cls.CANONICAL_SIZE, interpolation=cv2.INTER_AREA))

    @classmethod
    def _pattern(cls, crop: np.ndarray) -> np.ndarray:
        margin = cls.SEARCH_MARGIN
        return cls.canonical(crop)[margin:-margin, margin:-margin]

    def add(self, name: str, crop: np.ndarray) -> None:
        self._templates.append(CardTemplate(name, self._pattern(crop)))

    def classify(self, crop: np.ndarray) -> CardMatch:
        if crop.size == 0 or not self._templates:
            return CardMatch(None, 0.0, 0.0)
        query = self.canonical(crop)
        scored = sorted(
            ((float(cv2.matchTemplate(query, t.pattern, cv2.TM_CCOEFF_NORMED).max()), t.name) for t in self._templates),
            reverse=True,
        )
        best_score, best_name = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else -1.0
        return CardMatch(best_name, best_score, best_score - runner_up)


class CardCollector:
    """Saves one template per distinct card seen in hand, named carta_N.png for the user to rename.

    A slot is only sampled after it looked the same for a few consecutive offers, so cards caught mid-animation
    (sliding in, being swapped) are never saved.
    """

    STABLE_SCORE = 0.9
    STABLE_STREAK = 2

    def __init__(self, directory: Path, classifier: CardClassifier, min_score: float) -> None:
        self._directory = directory
        self._classifier = classifier
        self._min_score = min_score
        self._next_index = self._first_free_index()
        self._previous: dict[int, np.ndarray] = {}
        self._streak: dict[int, int] = {}

    def _first_free_index(self) -> int:
        pattern = re.compile(rf"{UNKNOWN_PREFIX}(\d+)$")
        used = [int(m.group(1)) for name in self._classifier.names if (m := pattern.match(name))]
        return max(used, default=0) + 1

    def _is_stable(self, slot: int, crop: np.ndarray) -> bool:
        current = CardClassifier.canonical(crop)
        previous = self._previous.get(slot)
        self._previous[slot] = current
        same = (
            previous is not None
            and cv2.matchTemplate(current, previous, cv2.TM_CCOEFF_NORMED)[0, 0] >= self.STABLE_SCORE
        )
        self._streak[slot] = self._streak.get(slot, 0) + 1 if same else 0
        return self._streak[slot] >= self.STABLE_STREAK

    def reset(self, slot: int) -> None:
        self._previous.pop(slot, None)
        self._streak.pop(slot, None)

    def offer(self, slot: int, crop: np.ndarray) -> Path | None:
        if not self._is_stable(slot, crop):
            return None
        name, score, _ = self._classifier.classify(crop)
        if name is not None and score >= self._min_score:
            return None
        new_name = f"{UNKNOWN_PREFIX}{self._next_index}"
        self._next_index += 1
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{new_name}.png"
        _write_png(path, crop)
        self._classifier.add(new_name, crop)
        return path
