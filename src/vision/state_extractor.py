from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.vision.layout import ArenaGrid, Layout, PixelRect, ResolvedLayout


class Side(StrEnum):
    ALLY = "ally"
    ENEMY = "enemy"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: PixelRect
    side: Side
    tile: tuple[int, int] | None = None


@dataclass(frozen=True)
class HandCard:
    index: int
    affordable: bool
    saturation: float
    name: str | None = None


@dataclass(frozen=True)
class GameState:
    timestamp: float
    layout: ResolvedLayout
    elixir: float | None
    hand: tuple[HandCard, ...]
    troops: tuple[Detection, ...]


@dataclass(frozen=True)
class ElixirSettings:
    hsv_lower: tuple[int, int, int] = (135, 90, 110)
    hsv_upper: tuple[int, int, int] = (170, 255, 255)
    column_fill_ratio: float = 0.35
    gap_tolerance: float = 0.03
    max_elixir: int = 10
    smoothing_window: int = 3

    @classmethod
    def from_dict(cls, data: dict) -> ElixirSettings:
        return cls(
            hsv_lower=tuple(data.get("hsv_lower", cls.hsv_lower)),
            hsv_upper=tuple(data.get("hsv_upper", cls.hsv_upper)),
            column_fill_ratio=float(data.get("column_fill_ratio", cls.column_fill_ratio)),
            gap_tolerance=float(data.get("gap_tolerance", cls.gap_tolerance)),
            max_elixir=int(data.get("max_elixir", cls.max_elixir)),
            smoothing_window=int(data.get("smoothing_window", cls.smoothing_window)),
        )


@dataclass(frozen=True)
class CardSettings:
    affordable_min_saturation: float = 70.0
    sample_inset: float = 0.15

    @classmethod
    def from_dict(cls, data: dict) -> CardSettings:
        return cls(
            affordable_min_saturation=float(data.get("affordable_min_saturation", cls.affordable_min_saturation)),
            sample_inset=float(data.get("sample_inset", cls.sample_inset)),
        )


class ElixirReader:
    """Estimates elixir from how much of the bar ROI is covered by the pink/purple fill color."""

    def __init__(self, settings: ElixirSettings) -> None:
        self._settings = settings
        self._lower = np.array(settings.hsv_lower, dtype=np.uint8)
        self._upper = np.array(settings.hsv_upper, dtype=np.uint8)

    def fill_fraction(self, roi: np.ndarray) -> float | None:
        if roi.size == 0:
            return None
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), self._lower, self._upper)
        filled = (mask.mean(axis=0) / 255.0 >= self._settings.column_fill_ratio).astype(np.uint8)
        gap = max(1, round(filled.size * self._settings.gap_tolerance))
        kernel = np.ones((1, 2 * gap + 1), dtype=np.uint8)
        closed = cv2.morphologyEx(filled[np.newaxis, :], cv2.MORPH_CLOSE, kernel)
        return float(closed.mean())

    def read(self, roi: np.ndarray) -> float | None:
        fraction = self.fill_fraction(roi)
        if fraction is None:
            return None
        return round(fraction * self._settings.max_elixir, 1)


class HandReader:
    """Cards the player cannot afford are rendered desaturated; saturation tells them apart."""

    def __init__(self, settings: CardSettings) -> None:
        self._settings = settings

    def saturation(self, frame: np.ndarray, slot: PixelRect) -> float:
        roi = slot.inset(self._settings.sample_inset).crop(frame)
        if roi.size == 0:
            return 0.0
        return float(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1].mean())

    def read(self, frame: np.ndarray, slots: Sequence[PixelRect]) -> tuple[HandCard, ...]:
        threshold = self._settings.affordable_min_saturation
        return tuple(
            HandCard(index=index, affordable=saturation >= threshold, saturation=saturation)
            for index, saturation in ((i, self.saturation(frame, slot)) for i, slot in enumerate(slots))
        )


class TroopDetector(Protocol):
    def detect(self, frame: np.ndarray, grid: ArenaGrid) -> list[Detection]: ...


def side_from_label(label: str) -> Side:
    tokens = set(re.split(r"[^a-z0-9]+", label.lower()))
    if tokens & {"enemy", "red", "opponent"}:
        return Side.ENEMY
    if tokens & {"ally", "friendly", "blue", "own"}:
        return Side.ALLY
    return Side.UNKNOWN


class MockTroopDetector:
    """Fake enemy walking down alternating lanes, used to exercise the pipeline without a model."""

    LANES_TILE_X = (3, 14)

    def __init__(self, cycle_seconds: float = 14.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._cycle = cycle_seconds
        self._clock = clock

    def detect(self, frame: np.ndarray, grid: ArenaGrid) -> list[Detection]:
        now = self._clock()
        lane = self.LANES_TILE_X[int(now // self._cycle) % len(self.LANES_TILE_X)]
        progress = (now % self._cycle) / self._cycle
        tile_y = 2 + progress * (grid.rows - 6)
        cx, cy = grid.tile_center(lane, tile_y)
        half_w, half_h = grid.tile_width * 0.8, grid.tile_height * 0.9
        box = PixelRect(round(cx - half_w), round(cy - half_h), round(cx + half_w), round(cy + half_h))
        return [Detection(label="mock_enemy", confidence=0.99, box=box, side=Side.ENEMY)]


class YoloTroopDetector:
    """Ultralytics YOLO (v8/v11) detector running on the arena crop."""

    def __init__(self, weights: Path, confidence: float = 0.4) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Detector YOLO requer 'pip install ultralytics'") from error
        if not weights.is_file():
            raise FileNotFoundError(f"Pesos YOLO nao encontrados: {weights}")
        self._model = YOLO(str(weights))
        self._confidence = confidence

    def detect(self, frame: np.ndarray, grid: ArenaGrid) -> list[Detection]:
        arena = grid.rect
        result = self._model.predict(arena.crop(frame), conf=self._confidence, verbose=False)[0]
        boxes = result.boxes
        detections = []
        for (x0, y0, x1, y1), confidence, class_id in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int), strict=True
        ):
            label = str(result.names[class_id])
            box = PixelRect(int(x0) + arena.x0, int(y0) + arena.y0, int(x1) + arena.x0, int(y1) + arena.y0)
            detections.append(Detection(label, float(confidence), box, side_from_label(label)))
        return detections


class StateExtractor:
    def __init__(
        self,
        layout: Layout,
        elixir_reader: ElixirReader,
        hand_reader: HandReader,
        detector: TroopDetector | None = None,
        smoothing_window: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._layout = layout
        self._elixir_reader = elixir_reader
        self._hand_reader = hand_reader
        self._detector = detector
        self._clock = clock
        self._elixir_history: deque[float] = deque(maxlen=max(1, smoothing_window))
        self._resolved: ResolvedLayout | None = None

    def extract(self, frame: np.ndarray) -> GameState:
        resolved = self.resolve(frame)
        return GameState(
            timestamp=self._clock(),
            layout=resolved,
            elixir=self.read_elixir(frame),
            hand=self._hand_reader.read(frame, resolved.cards),
            troops=tuple(self.detect_troops(frame)),
        )

    def resolve(self, frame: np.ndarray) -> ResolvedLayout:
        height, width = frame.shape[:2]
        if self._resolved is None or (self._resolved.width, self._resolved.height) != (width, height):
            self._resolved = self._layout.resolve(width, height)
        return self._resolved

    def read_elixir(self, frame: np.ndarray) -> float | None:
        reading = self._elixir_reader.read(self.resolve(frame).elixir_bar.crop(frame))
        if reading is None:
            self._elixir_history.clear()
            return None
        self._elixir_history.append(reading)
        return round(float(np.median(self._elixir_history)), 1)

    def detect_troops(self, frame: np.ndarray) -> list[Detection]:
        if self._detector is None:
            return []
        grid = self.resolve(frame).grid
        return [
            replace(detection, tile=grid.tile_at(*detection.box.center))
            for detection in self._detector.detect(frame, grid)
            if grid.contains(*detection.box.center)
        ]
