from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.vision.layout import ArenaGrid, PixelRect
from src.vision.state_extractor import Detection, Side

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]


def _ranges(data: list) -> tuple[HsvRange, ...]:
    return tuple((tuple(lower), tuple(upper)) for lower, upper in data)


def _default_digits() -> tuple[HsvRange, ...]:
    return (((0, 0, 200), (180, 70, 255)), ((18, 170, 210), (32, 255, 255)))


def _default_badges() -> dict[Side, tuple[HsvRange, ...]]:
    return {
        Side.ENEMY: (((166, 140, 60), (180, 255, 240)), ((0, 140, 60), (4, 255, 240))),
        Side.ALLY: (((97, 110, 50), (112, 255, 235)),),
    }


def _default_excluded_tiles() -> tuple[tuple[float, float, float, float], ...]:
    kings = ((6.5, -1.0, 11.5, 4.5), (6.5, 27.0, 11.5, 33.0))
    princesses = ((2.0, 4.5, 5.0, 8.0), (13.0, 4.5, 16.0, 8.0), (2.0, 24.0, 5.0, 27.5), (13.0, 24.0, 16.0, 27.5))
    return kings + princesses


@dataclass(frozen=True)
class BadgeSettings:
    """Sizes are fractions of the tile width so they follow the window size.

    excluded_tiles are tower footprints (x0, y0, x1, y1 in tiles): units never stand there, but tower HP labels
    look like badges.
    """

    digit_hsv: tuple[HsvRange, ...] = field(default_factory=_default_digits)
    badge_hsv: dict[Side, tuple[HsvRange, ...]] = field(default_factory=_default_badges)
    glyph_min_height: float = 0.18
    glyph_max_height: float = 0.45
    glyph_max_width: float = 0.4
    badge_max_width: float = 0.6
    glyph_gap_px: int = 3
    ring_px: int = 2
    ring_min_score: float = 0.5
    body_width: float = 1.2
    body_height: float = 1.4
    excluded_tiles: tuple[tuple[float, float, float, float], ...] = field(default_factory=_default_excluded_tiles)

    @classmethod
    def from_dict(cls, data: dict) -> BadgeSettings:
        defaults = cls()
        badges = data.get("badge_hsv")
        return cls(
            digit_hsv=_ranges(data["digit_hsv"]) if "digit_hsv" in data else defaults.digit_hsv,
            badge_hsv={Side(side): _ranges(r) for side, r in badges.items()} if badges else defaults.badge_hsv,
            glyph_min_height=float(data.get("glyph_min_height", defaults.glyph_min_height)),
            glyph_max_height=float(data.get("glyph_max_height", defaults.glyph_max_height)),
            glyph_max_width=float(data.get("glyph_max_width", defaults.glyph_max_width)),
            badge_max_width=float(data.get("badge_max_width", defaults.badge_max_width)),
            glyph_gap_px=int(data.get("glyph_gap_px", defaults.glyph_gap_px)),
            ring_px=int(data.get("ring_px", defaults.ring_px)),
            ring_min_score=float(data.get("ring_min_score", defaults.ring_min_score)),
            body_width=float(data.get("body_width", defaults.body_width)),
            body_height=float(data.get("body_height", defaults.body_height)),
            excluded_tiles=tuple(tuple(map(float, zone)) for zone in data["excluded_tiles"])
            if "excluded_tiles" in data
            else defaults.excluded_tiles,
        )


def _mask(hsv: np.ndarray, ranges: tuple[HsvRange, ...]) -> np.ndarray:
    result = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        result |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    return result


def _group_glyphs(boxes: list[tuple[int, int, int, int]], gap: int) -> list[PixelRect]:
    groups: list[list[int]] = []
    for x, y, w, h in sorted(boxes):
        for group in groups:
            same_line = abs((y + h / 2) - (group[1] + group[3]) / 2) <= 3
            if x - group[2] <= gap and same_line:
                group[:] = [min(group[0], x), min(group[1], y), max(group[2], x + w), max(group[3], y + h)]
                break
        else:
            groups.append([x, y, x + w, y + h])
    return [PixelRect(*group) for group in groups]


class BadgeTroopDetector:
    """Finds troops through the level badge drawn above every unit.

    The badge is a small plate with the level digits (white or yellow); its color gives the team:
    crimson for the opponent, blue for the player. Digits are found first, then the ring of pixels around
    them must be badge-colored, which rejects text banners, tower labels and unit bodies of similar color.
    The unit is assumed to stand right below its badge.
    """

    def __init__(self, settings: BadgeSettings | None = None) -> None:
        self._settings = settings or BadgeSettings()

    def detect(self, frame: np.ndarray, grid: ArenaGrid) -> list[Detection]:
        settings = self._settings
        tile = grid.tile_width
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        digits = _mask(hsv, settings.digit_hsv)
        badges = {side: _mask(hsv, ranges) for side, ranges in settings.badge_hsv.items()}

        detections = []
        for badge in self._badge_candidates(digits, tile):
            scored = self._ring_scores(badge, badges, frame.shape)
            side, score = max(scored.items(), key=lambda item: item[1])
            if score < settings.ring_min_score:
                continue
            body = self._body_box(badge, tile)
            if not grid.contains(*body.center) or self._is_excluded(grid, body):
                continue
            detections.append(Detection(label=f"{side}_troop", confidence=score, box=body, side=side))
        return detections

    def _badge_candidates(self, digits: np.ndarray, tile: float) -> list[PixelRect]:
        settings = self._settings
        _, _, stats, _ = cv2.connectedComponentsWithStats(digits)
        glyphs = [
            (x, y, w, h)
            for x, y, w, h, _ in stats[1:]
            if settings.glyph_min_height * tile <= h <= settings.glyph_max_height * tile
            and w <= settings.glyph_max_width * tile
        ]
        return [
            group
            for group in _group_glyphs(glyphs, settings.glyph_gap_px)
            if group.width <= settings.badge_max_width * tile
        ]

    def _ring_scores(
        self, badge: PixelRect, masks: dict[Side, np.ndarray], shape: tuple[int, ...]
    ) -> dict[Side, float]:
        pad = self._settings.ring_px
        outer = PixelRect(
            max(badge.x0 - pad, 0), max(badge.y0 - pad, 0), min(badge.x1 + pad, shape[1]), min(badge.y1 + pad, shape[0])
        )
        ring = np.ones((outer.height, outer.width), dtype=bool)
        ring[badge.y0 - outer.y0 : badge.y1 - outer.y0, badge.x0 - outer.x0 : badge.x1 - outer.x0] = False
        if not ring.any():
            return dict.fromkeys(masks, 0.0)
        return {side: float(outer.crop(mask).astype(bool)[ring].mean()) for side, mask in masks.items()}

    def _body_box(self, badge: PixelRect, tile: float) -> PixelRect:
        cx = badge.center[0]
        half_width = self._settings.body_width * tile / 2
        return PixelRect(
            round(cx - half_width),
            badge.y1,
            round(cx + half_width),
            round(badge.y1 + self._settings.body_height * tile),
        )

    def _is_excluded(self, grid: ArenaGrid, body: PixelRect) -> bool:
        px, py = body.center
        tile_x = (px - grid.rect.x0) / grid.tile_width
        tile_y = (py - grid.rect.y0) / grid.tile_height
        return any(x0 <= tile_x <= x1 and y0 <= tile_y <= y1 for x0, y0, x1, y1 in self._settings.excluded_tiles)
