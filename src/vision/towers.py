from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.vision.layout import ArenaGrid

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]
TileBox = tuple[float, float, float, float]

ENEMY_COLORS: tuple[HsvRange, ...] = (((0, 150, 90), (8, 255, 255)), ((170, 150, 90), (180, 255, 255)))
OWN_COLORS: tuple[HsvRange, ...] = (((100, 150, 90), (125, 255, 255)),)


def _default_footprints() -> dict[str, TileBox]:
    return {
        "enemy_left": (2, 5, 5, 8),
        "enemy_right": (13, 5, 16, 8),
        "own_left": (2, 24, 5, 27),
        "own_right": (13, 24, 16, 27),
    }


@dataclass(frozen=True)
class TowerSettings:
    footprints: dict[str, TileBox] = field(default_factory=_default_footprints)
    alive_min_fraction: float = 0.12
    destroyed_after_seconds: float = 2.0

    @classmethod
    def from_dict(cls, data: dict) -> TowerSettings:
        defaults = cls()
        footprints = data.get("footprints")
        return cls(
            footprints={name: tuple(map(float, box)) for name, box in footprints.items()}
            if footprints
            else defaults.footprints,
            alive_min_fraction=float(data.get("alive_min_fraction", defaults.alive_min_fraction)),
            destroyed_after_seconds=float(data.get("destroyed_after_seconds", defaults.destroyed_after_seconds)),
        )


@dataclass(frozen=True)
class TowerState:
    """Princess towers still standing; king towers are not tracked (losing one ends the battle)."""

    destroyed: frozenset[str] = frozenset()

    def alive(self, name: str) -> bool:
        return name not in self.destroyed

    def enemy_alive(self, lane: str) -> bool:
        return self.alive(f"enemy_{lane}")


class TowerMonitor:
    """A standing tower shows its team color (red roof for the enemy, blue for the player); rubble does not.

    A tower is declared destroyed once its color stays missing for destroyed_after_seconds, and it never comes
    back within a battle, so troops or the deploy-zone tint passing over the rubble cannot revive it.
    """

    def __init__(self, settings: TowerSettings | None = None) -> None:
        self._settings = settings or TowerSettings()
        self._missing_since: dict[str, float] = {}
        self._destroyed: set[str] = set()

    def reset(self) -> None:
        self._missing_since.clear()
        self._destroyed.clear()

    def update(self, frame: np.ndarray, grid: ArenaGrid, now: float) -> TowerState:
        hsv = None
        for name, box in self._settings.footprints.items():
            if name in self._destroyed:
                continue
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if hsv is None else hsv
            if self.team_fraction(hsv, grid, name, box) >= self._settings.alive_min_fraction:
                self._missing_since.pop(name, None)
                continue
            since = self._missing_since.setdefault(name, now)
            if now - since >= self._settings.destroyed_after_seconds:
                self._destroyed.add(name)
        return TowerState(frozenset(self._destroyed))

    @staticmethod
    def team_fraction(hsv: np.ndarray, grid: ArenaGrid, name: str, box: TileBox) -> float:
        x0, y0, x1, y1 = box
        left = int(grid.rect.x0 + x0 * grid.tile_width)
        top = int(grid.rect.y0 + y0 * grid.tile_height)
        right = int(grid.rect.x0 + x1 * grid.tile_width)
        bottom = int(grid.rect.y0 + y1 * grid.tile_height)
        roi = hsv[top:bottom, left:right]
        if roi.size == 0:
            return 0.0
        colors = ENEMY_COLORS if name.startswith("enemy") else OWN_COLORS
        mask = np.zeros(roi.shape[:2], np.uint8)
        for lower, upper in colors:
            mask |= cv2.inRange(roi, np.array(lower, np.uint8), np.array(upper, np.uint8))
        return float(mask.mean() / 255.0)
