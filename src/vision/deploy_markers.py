from __future__ import annotations

import cv2
import numpy as np

from src.vision.layout import ArenaGrid
from src.vision.state_extractor import ElixirSettings

MIN_WIDTH, MAX_WIDTH = 0.5, 1.2
MIN_HEIGHT, MAX_HEIGHT = 0.6, 1.6
MIN_FILL = 0.45


def find_deploy_markers(frame: np.ndarray, grid: ArenaGrid, elixir: ElixirSettings) -> list[tuple[float, float]]:
    """Centers (in pixels) of the elixir-cost drops ("-3") the game shows where the player just deployed a card.

    The drop has the elixir bar color and is about one tile big; sizes are fractions of the tile width.
    """
    arena = grid.rect
    hsv = cv2.cvtColor(arena.crop(frame), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(elixir.hsv_lower, np.uint8), np.array(elixir.hsv_upper, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    tile = grid.tile_width
    markers = []
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centroids[1:], strict=True):
        sized = MIN_WIDTH * tile <= w <= MAX_WIDTH * tile and MIN_HEIGHT * tile <= h <= MAX_HEIGHT * tile
        if sized and area / (w * h) >= MIN_FILL:
            markers.append((arena.x0 + float(cx), arena.y0 + float(cy)))
    return markers
