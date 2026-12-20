from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from src.vision.layout import ArenaGrid, Layout, PixelRect, ResolvedLayout
from src.vision.towers import TowerMonitor, TowerState

if TYPE_CHECKING:
    from src.vision.opponent import OpponentState, OpponentTracker
    from src.vision.tracker import TroopTracker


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
    track_id: int | None = None
    velocity: tuple[float, float] | None = None
    troop: str | None = None


@dataclass(frozen=True)
class HandCard:
    index: int
    present: bool
    affordable: bool
    saturation: float
    name: str | None = None


@dataclass(frozen=True)
class GameState:
    timestamp: float
    layout: ResolvedLayout
    in_battle: bool
    elixir: float | None
    hand: tuple[HandCard, ...]
    troops: tuple[Detection, ...]
    next_card: str | None = None
    towers: TowerState = TowerState()
    opponent: OpponentState | None = None


@dataclass(frozen=True)
class ElixirSettings:
    hsv_lower: tuple[int, int, int] = (135, 90, 110)
    hsv_upper: tuple[int, int, int] = (170, 255, 255)
    column_fill_ratio: float = 0.35
    gap_tolerance: float = 0.03
    max_elixir: int = 10
    smoothing_window: int = 3
    hidden_left_fraction: float = 0.0
    empty_hsv_lower: tuple[int, int, int] = (100, 150, 70)
    empty_hsv_upper: tuple[int, int, int] = (118, 255, 160)
    battle_min_coverage: float = 0.6

    @classmethod
    def from_dict(cls, data: dict) -> ElixirSettings:
        return cls(
            hsv_lower=tuple(data.get("hsv_lower", cls.hsv_lower)),
            hsv_upper=tuple(data.get("hsv_upper", cls.hsv_upper)),
            column_fill_ratio=float(data.get("column_fill_ratio", cls.column_fill_ratio)),
            gap_tolerance=float(data.get("gap_tolerance", cls.gap_tolerance)),
            max_elixir=int(data.get("max_elixir", cls.max_elixir)),
            smoothing_window=int(data.get("smoothing_window", cls.smoothing_window)),
            hidden_left_fraction=float(data.get("hidden_left_fraction", cls.hidden_left_fraction)),
            empty_hsv_lower=tuple(data.get("empty_hsv_lower", cls.empty_hsv_lower)),
            empty_hsv_upper=tuple(data.get("empty_hsv_upper", cls.empty_hsv_upper)),
            battle_min_coverage=float(data.get("battle_min_coverage", cls.battle_min_coverage)),
        )


@dataclass(frozen=True)
class CardSettings:
    affordable_min_saturation: float = 70.0
    sample_inset: float = 0.15
    empty_max_std: float = 15.0
    min_match_score: float = 0.5
    min_match_margin: float = 0.15

    @classmethod
    def from_dict(cls, data: dict) -> CardSettings:
        return cls(
            affordable_min_saturation=float(data.get("affordable_min_saturation", cls.affordable_min_saturation)),
            sample_inset=float(data.get("sample_inset", cls.sample_inset)),
            empty_max_std=float(data.get("empty_max_std", cls.empty_max_std)),
            min_match_score=float(data.get("min_match_score", cls.min_match_score)),
            min_match_margin=float(data.get("min_match_margin", cls.min_match_margin)),
        )


class ElixirReader:
    """Estimates elixir from how much of the bar ROI is covered by the pink/purple fill color.

    The bar only exists during a battle, so its colors (fill or empty segments) also tell whether one is running.
    The elixir drop icon covers the first segment: below one elixir the reading is 0.
    """

    def __init__(self, settings: ElixirSettings) -> None:
        self._settings = settings
        self._fill_range = (np.array(settings.hsv_lower, np.uint8), np.array(settings.hsv_upper, np.uint8))
        self._empty_range = (np.array(settings.empty_hsv_lower, np.uint8), np.array(settings.empty_hsv_upper, np.uint8))

    def bar_coverage(self, roi: np.ndarray) -> float:
        if roi.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        bar_colors = cv2.inRange(hsv, *self._fill_range) | cv2.inRange(hsv, *self._empty_range)
        return float(bar_colors.mean() / 255.0)

    def is_bar_visible(self, roi: np.ndarray) -> bool:
        return self.bar_coverage(roi) >= self._settings.battle_min_coverage

    def fill_fraction(self, roi: np.ndarray) -> float | None:
        if roi.size == 0:
            return None
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), *self._fill_range)
        filled = (mask.mean(axis=0) / 255.0 >= self._settings.column_fill_ratio).astype(np.uint8)
        gap = max(1, round(filled.size * self._settings.gap_tolerance))
        kernel = np.ones((1, 2 * gap + 1), dtype=np.uint8)
        closed = cv2.morphologyEx(filled[np.newaxis, :], cv2.MORPH_CLOSE, kernel)[0]
        hidden = self._settings.hidden_left_fraction
        visible = closed[round(closed.size * hidden) :]
        if visible.size == 0 or not visible.any():
            return 0.0
        return hidden + float(visible.mean()) * (1.0 - hidden)

    def read(self, roi: np.ndarray) -> float | None:
        fraction = self.fill_fraction(roi)
        if fraction is None:
            return None
        return round(fraction * self._settings.max_elixir, 1)


class CardNamer(Protocol):
    def classify(self, crop: np.ndarray) -> tuple[str | None, float, float]: ...


class HandReader:
    """Reads each hand slot: empty slots are flat, unaffordable cards are desaturated, art identifies the card."""

    def __init__(self, settings: CardSettings, namer: CardNamer | None = None) -> None:
        self._settings = settings
        self._namer = namer

    def read_slot(self, frame: np.ndarray, index: int, slot: PixelRect) -> HandCard:
        sample = slot.inset(self._settings.sample_inset).crop(frame)
        if sample.size == 0:
            return HandCard(index=index, present=False, affordable=False, saturation=0.0)
        saturation = float(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        present = float(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY).std()) > self._settings.empty_max_std
        return HandCard(
            index=index,
            present=present,
            affordable=present and saturation >= self._settings.affordable_min_saturation,
            saturation=saturation,
            name=self.name_of(frame, slot) if present else None,
        )

    def read(self, frame: np.ndarray, slots: Sequence[PixelRect]) -> tuple[HandCard, ...]:
        return tuple(self.read_slot(frame, index, slot) for index, slot in enumerate(slots))

    def name_of(self, frame: np.ndarray, slot: PixelRect) -> str | None:
        if self._namer is None:
            return None
        name, score, margin = self._namer.classify(slot.crop(frame))
        confident = score >= self._settings.min_match_score and margin >= self._settings.min_match_margin
        return name if confident else None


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
        battle_debounce_frames: int = 3,
        battle_exit_frames: int = 20,
        tracker: TroopTracker | None = None,
        tower_monitor: TowerMonitor | None = None,
        opponent_tracker: OpponentTracker | None = None,
    ) -> None:
        self._layout = layout
        self._elixir_reader = elixir_reader
        self._hand_reader = hand_reader
        self._detector = detector
        self._tracker = tracker
        self._tower_monitor = tower_monitor
        self._opponent_tracker = opponent_tracker
        self._clock = clock
        self._elixir_history: deque[float] = deque(maxlen=max(1, smoothing_window))
        self._resolved: ResolvedLayout | None = None
        self._battle_enter_frames = max(1, battle_debounce_frames)
        self._battle_exit_frames = max(1, battle_exit_frames)
        self._in_battle = False
        self._battle_disagreement = 0

    def extract(self, frame: np.ndarray) -> GameState:
        resolved = self.resolve(frame)
        now = self._clock()
        if not self.in_battle(frame):
            self._elixir_history.clear()
            if self._tracker is not None:
                self._tracker.reset()
            if self._tower_monitor is not None:
                self._tower_monitor.reset()
            if self._opponent_tracker is not None:
                self._opponent_tracker.reset()
            return GameState(timestamp=now, layout=resolved, in_battle=False, elixir=None, hand=(), troops=())
        next_slot = resolved.next_card
        troops = tuple(self.detect_troops(frame, now))
        opponent = (
            self._opponent_tracker.update(frame, list(troops), resolved.grid, now) if self._opponent_tracker else None
        )
        if opponent is not None and opponent.troops:
            names = dict(opponent.troops)
            troops = tuple(replace(t, troop=names.get(t.track_id, t.troop)) for t in troops)
        return GameState(
            timestamp=now,
            layout=resolved,
            in_battle=True,
            elixir=self.read_elixir(frame),
            hand=self._hand_reader.read(frame, resolved.cards),
            troops=troops,
            next_card=self._hand_reader.name_of(frame, next_slot) if next_slot else None,
            towers=self._tower_monitor.update(frame, resolved.grid, now) if self._tower_monitor else TowerState(),
            opponent=opponent,
        )

    def in_battle(self, frame: np.ndarray) -> bool:
        """Battle state only flips after disagreeing for several frames; leaving takes longer than entering,
        because the bar can be briefly hidden mid-match (animations, banners) but a menu never shows it."""
        observed = self._elixir_reader.is_bar_visible(self.resolve(frame).elixir_bar.crop(frame))
        if observed == self._in_battle:
            self._battle_disagreement = 0
        else:
            self._battle_disagreement += 1
            needed = self._battle_exit_frames if self._in_battle else self._battle_enter_frames
            if self._battle_disagreement >= needed:
                self._in_battle, self._battle_disagreement = observed, 0
        return self._in_battle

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

    def detect_troops(self, frame: np.ndarray, now: float | None = None) -> list[Detection]:
        if self._detector is None:
            return []
        grid = self.resolve(frame).grid
        detections = [d for d in self._detector.detect(frame, grid) if grid.contains(*d.box.center)]
        if self._tracker is not None:
            detections = self._tracker.update(detections, self._clock() if now is None else now, grid)
        return [replace(d, tile=grid.tile_at(*d.box.center)) for d in detections if grid.contains(*d.box.center)]
