from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

from src.vision.layout import ArenaGrid, PixelRect
from src.vision.state_extractor import Detection


@dataclass(frozen=True)
class TrackerSettings:
    min_hits: int = 2
    max_missing_seconds: float = 0.6
    gate_tiles: float = 1.5
    max_speed_tiles: float = 4.0
    position_smoothing: float = 0.6
    velocity_smoothing: float = 0.5
    velocity_window_seconds: float = 0.25

    @classmethod
    def from_dict(cls, data: dict) -> TrackerSettings:
        defaults = cls()
        return cls(
            **{name: type(getattr(defaults, name))(data.get(name, getattr(defaults, name))) for name in vars(defaults)}
        )


@dataclass
class _Track:
    track_id: int
    detection: Detection
    center: tuple[float, float]
    last_seen: float
    hits: int = 1
    velocity: tuple[float, float] = (0.0, 0.0)
    anchor: tuple[float, float] | None = None
    anchor_time: float = 0.0

    def predicted(self, now: float, grid: ArenaGrid) -> tuple[float, float]:
        dt = now - self.last_seen
        return (
            self.center[0] + self.velocity[0] * grid.tile_width * dt,
            self.center[1] + self.velocity[1] * grid.tile_height * dt,
        )


def _tile_distance(a: tuple[float, float], b: tuple[float, float], grid: ArenaGrid) -> float:
    return math.hypot((a[0] - b[0]) / grid.tile_width, (a[1] - b[1]) / grid.tile_height)


def _moved(box: PixelRect, center: tuple[float, float]) -> PixelRect:
    dx, dy = round(center[0] - box.center[0]), round(center[1] - box.center[1])
    return PixelRect(box.x0 + dx, box.y0 + dy, box.x1 + dx, box.y1 + dy)


class TroopTracker:
    """Links per-frame detections into tracks with stable ids, smoothed positions and velocity in tiles/s.

    Association is greedy nearest-neighbour per team inside a gate that grows with the time since the
    track was last seen. Tracks are reported once confirmed and kept alive at their predicted position
    for a short while when the detector misses them, which removes single-frame flicker.
    """

    def __init__(self, settings: TrackerSettings | None = None) -> None:
        self._settings = settings or TrackerSettings()
        self._tracks: list[_Track] = []
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self._tracks.clear()

    def update(self, detections: list[Detection], now: float, grid: ArenaGrid) -> list[Detection]:
        unmatched = self._associate(detections, now, grid)
        for detection in unmatched:
            center = detection.box.center
            self._tracks.append(_Track(next(self._ids), detection, center, now, anchor=center, anchor_time=now))
        limit = self._settings.max_missing_seconds
        self._tracks = [track for track in self._tracks if now - track.last_seen <= limit]
        return [self._report(track, now, grid) for track in self._tracks if track.hits >= self._settings.min_hits]

    def _associate(self, detections: list[Detection], now: float, grid: ArenaGrid) -> list[Detection]:
        settings = self._settings
        pairs = []
        for track_index, track in enumerate(self._tracks):
            expected = track.predicted(now, grid)
            gate = settings.gate_tiles + settings.max_speed_tiles * (now - track.last_seen)
            for detection_index, detection in enumerate(detections):
                if detection.side is not track.detection.side:
                    continue
                distance = _tile_distance(expected, detection.box.center, grid)
                if distance <= gate:
                    pairs.append((distance, track_index, detection_index))

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _, track_index, detection_index in sorted(pairs):
            if track_index in used_tracks or detection_index in used_detections:
                continue
            used_tracks.add(track_index)
            used_detections.add(detection_index)
            self._advance(self._tracks[track_index], detections[detection_index], now, grid)
        return [detection for index, detection in enumerate(detections) if index not in used_detections]

    def _advance(self, track: _Track, detection: Detection, now: float, grid: ArenaGrid) -> None:
        settings = self._settings
        measured = detection.box.center
        alpha = settings.position_smoothing
        center = (
            track.center[0] + alpha * (measured[0] - track.center[0]),
            track.center[1] + alpha * (measured[1] - track.center[1]),
        )
        track.center = center
        self._update_velocity(track, now, grid)
        track.detection = detection
        track.last_seen = now
        track.hits += 1

    def _update_velocity(self, track: _Track, now: float, grid: ArenaGrid) -> None:
        """Velocity is measured over a window of at least velocity_window_seconds: per-frame displacement at
        high FPS is mostly detector jitter."""
        settings = self._settings
        elapsed = now - track.anchor_time
        if track.anchor is None or elapsed < settings.velocity_window_seconds:
            return
        instant = (
            (track.center[0] - track.anchor[0]) / grid.tile_width / elapsed,
            (track.center[1] - track.anchor[1]) / grid.tile_height / elapsed,
        )
        beta = settings.velocity_smoothing
        velocity = tuple(float(old + beta * (new - old)) for old, new in zip(track.velocity, instant, strict=True))
        speed = math.hypot(*velocity)
        if speed > settings.max_speed_tiles:
            velocity = tuple(v * settings.max_speed_tiles / speed for v in velocity)
        track.velocity = velocity
        track.anchor, track.anchor_time = track.center, now

    def _report(self, track: _Track, now: float, grid: ArenaGrid) -> Detection:
        center = track.center if track.last_seen == now else track.predicted(now, grid)
        return replace(
            track.detection,
            box=_moved(track.detection.box, center),
            track_id=track.track_id,
            velocity=track.velocity,
        )
