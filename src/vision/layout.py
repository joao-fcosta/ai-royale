from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class PixelRect:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y0 : self.y1, self.x0 : self.x1]

    def inset(self, fraction: float) -> PixelRect:
        dx = int(self.width * fraction)
        dy = int(self.height * fraction)
        return PixelRect(self.x0 + dx, self.y0 + dy, self.x1 - dx, self.y1 - dy)


@dataclass(frozen=True)
class NormRect:
    """Rectangle in coordinates relative to the game area (0.0 to 1.0)."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        inside = 0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0
        fits = self.x + self.w <= 1.0001 and self.y + self.h <= 1.0001
        if not (inside and fits and self.w > 0 and self.h > 0):
            raise ValueError(f"ROI fora do intervalo 0..1: {self}")

    @classmethod
    def from_dict(cls, data: dict) -> NormRect:
        return cls(float(data["x"]), float(data["y"]), float(data["w"]), float(data["h"]))

    def to_pixels(self, width: int, height: int) -> PixelRect:
        x0 = min(max(round(self.x * width), 0), width)
        y0 = min(max(round(self.y * height), 0), height)
        x1 = min(max(round((self.x + self.w) * width), x0), width)
        y1 = min(max(round((self.y + self.h) * height), y0), height)
        return PixelRect(x0, y0, x1, y1)


@dataclass(frozen=True)
class ArenaGrid:
    """Tile grid over the arena. tile_x grows left->right, tile_y grows top (enemy) -> bottom (player)."""

    rect: PixelRect
    cols: int
    rows: int

    @property
    def tile_width(self) -> float:
        return self.rect.width / self.cols

    @property
    def tile_height(self) -> float:
        return self.rect.height / self.rows

    def tile_center(self, tile_x: float, tile_y: float) -> tuple[float, float]:
        return (
            self.rect.x0 + (tile_x + 0.5) * self.tile_width,
            self.rect.y0 + (tile_y + 0.5) * self.tile_height,
        )

    def tile_at(self, px: float, py: float) -> tuple[int, int]:
        tile_x = int((px - self.rect.x0) // self.tile_width)
        tile_y = int((py - self.rect.y0) // self.tile_height)
        return min(max(tile_x, 0), self.cols - 1), min(max(tile_y, 0), self.rows - 1)

    def contains(self, px: float, py: float) -> bool:
        return self.rect.x0 <= px < self.rect.x1 and self.rect.y0 <= py < self.rect.y1


@dataclass(frozen=True)
class ResolvedLayout:
    width: int
    height: int
    arena: PixelRect
    elixir_bar: PixelRect
    cards: tuple[PixelRect, ...]
    next_card: PixelRect | None
    grid: ArenaGrid


@dataclass(frozen=True)
class Layout:
    HAND_SIZE: ClassVar[int] = 4

    arena: NormRect
    elixir_bar: NormRect
    cards: tuple[NormRect, ...]
    next_card: NormRect | None = None
    grid_cols: int = 18
    grid_rows: int = 32

    @classmethod
    def from_dict(cls, data: dict) -> Layout:
        cards = tuple(NormRect.from_dict(card) for card in data["cards"])
        if len(cards) != cls.HAND_SIZE:
            raise ValueError(f"Esperado {cls.HAND_SIZE} ROIs de cartas, recebido {len(cards)}")
        grid = data.get("grid", {})
        next_card = data.get("next_card")
        return cls(
            arena=NormRect.from_dict(data["arena"]),
            elixir_bar=NormRect.from_dict(data["elixir_bar"]),
            cards=cards,
            next_card=NormRect.from_dict(next_card) if next_card else None,
            grid_cols=int(grid.get("cols", cls.grid_cols)),
            grid_rows=int(grid.get("rows", cls.grid_rows)),
        )

    def resolve(self, width: int, height: int) -> ResolvedLayout:
        arena = self.arena.to_pixels(width, height)
        return ResolvedLayout(
            width=width,
            height=height,
            arena=arena,
            elixir_bar=self.elixir_bar.to_pixels(width, height),
            cards=tuple(card.to_pixels(width, height) for card in self.cards),
            next_card=self.next_card.to_pixels(width, height) if self.next_card else None,
            grid=ArenaGrid(arena, self.grid_cols, self.grid_rows),
        )
