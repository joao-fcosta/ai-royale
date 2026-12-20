import pytest

from src.config import DEFAULT_RULES_PATH
from src.decision.engine import DecisionEngine, EngineConfig, Mode
from src.vision.layout import ArenaGrid, PixelRect
from src.vision.state_extractor import Detection, GameState, HandCard, Side
from src.vision.tracker import TrackerSettings, TroopTracker
from tests.test_engine import LAYOUT

GRID = ArenaGrid(PixelRect(0, 0, 18 * 20, 32 * 20), 18, 32)


def at(tile_x: float, tile_y: float, side: Side = Side.ENEMY) -> Detection:
    cx, cy = GRID.tile_center(tile_x, tile_y)
    return Detection(
        f"{side}_troop", 0.9, PixelRect(round(cx) - 10, round(cy) - 10, round(cx) + 10, round(cy) + 10), side
    )


def test_track_is_confirmed_after_min_hits_and_keeps_id() -> None:
    tracker = TroopTracker(TrackerSettings(min_hits=2))
    assert tracker.update([at(3, 5)], 0.0, GRID) == []
    ids = {d.track_id for t in range(1, 6) for d in tracker.update([at(3, 5 + 0.1 * t)], 0.1 * t, GRID)}
    assert len(ids) == 1


def test_track_survives_brief_misses_at_predicted_position() -> None:
    tracker = TroopTracker(TrackerSettings(min_hits=2, max_missing_seconds=0.6))
    for t in range(5):
        tracker.update([at(3, 5 + t * 0.2)], t * 0.1, GRID)
    coasting = tracker.update([], 0.6, GRID)
    assert len(coasting) == 1 and GRID.tile_at(*coasting[0].box.center)[1] >= 6
    assert tracker.update([], 2.0, GRID) == []


def test_velocity_points_where_the_troop_walks() -> None:
    tracker = TroopTracker()
    for t in range(10):
        tracked = tracker.update([at(14, 10 + t * 0.1)], t * 0.1, GRID)
    vx, vy = tracked[0].velocity
    assert vy == pytest.approx(1.0, abs=0.35) and abs(vx) < 0.2


def test_velocity_ignores_high_fps_jitter() -> None:
    tracker = TroopTracker()
    for step in range(60):
        jitter = 0.08 if step % 2 else -0.08
        tracked = tracker.update([at(9 + jitter, 20 - jitter)], step * 0.05, GRID)
    assert max(abs(v) for v in tracked[0].velocity) < 0.3


def test_teams_are_never_merged_and_far_detections_start_new_tracks() -> None:
    tracker = TroopTracker(TrackerSettings(min_hits=1))
    tracker.update([at(3, 5), at(3, 6, Side.ALLY)], 0.0, GRID)
    tracked = tracker.update([at(3, 5), at(3, 6, Side.ALLY), at(14, 20)], 0.1, GRID)
    assert len({d.track_id for d in tracked}) == 3


def test_reset_forgets_tracks() -> None:
    tracker = TroopTracker(TrackerSettings(min_hits=1))
    first = tracker.update([at(3, 5)], 0.0, GRID)[0].track_id
    tracker.reset()
    assert tracker.update([at(3, 5)], 0.1, GRID)[0].track_id != first


def test_defense_leads_a_moving_troop() -> None:
    """At row 13 the troop is not a threat yet, but in 0.5s at 4 tiles/s it will be past the threat row."""
    moving = Detection("enemy_troop", 0.9, PixelRect(0, 0, 1, 1), Side.ENEMY, tile=(3, 13), velocity=(0.0, 4.0))
    still = Detection("enemy_troop", 0.9, PixelRect(0, 0, 1, 1), Side.ENEMY, tile=(3, 13), velocity=(0.0, 0.0))
    cards = tuple(HandCard(i, True, True, 100.0) for i in range(4))

    def decide(troop: Detection):
        state = GameState(timestamp=0.0, layout=LAYOUT, in_battle=True, elixir=5.0, hand=cards, troops=(troop,))
        return DecisionEngine(EngineConfig.load(DEFAULT_RULES_PATH)).decide(state)

    assert decide(still) is None
    suggestion = decide(moving)
    assert suggestion is not None and suggestion.mode is Mode.DEFEND and suggestion.tile == (5, 18)
