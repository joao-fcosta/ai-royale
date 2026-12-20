import numpy as np

from src.decision.engine import DecisionEngine, EngineConfig, Mode
from src.vision.layout import ArenaGrid, PixelRect
from src.vision.state_extractor import Detection, GameState, HandCard, Side
from src.vision.towers import TowerMonitor, TowerSettings, TowerState
from tests.test_engine import LAYOUT

GRID = ArenaGrid(PixelRect(0, 0, 18 * 20, 32 * 20), 18, 32)
RED_BGR = (30, 30, 220)
BLUE_BGR = (220, 120, 30)
GRASS_BGR = (60, 170, 120)


def arena(destroyed: set[str] = frozenset()) -> np.ndarray:
    frame = np.full((GRID.rect.height, GRID.rect.width, 3), GRASS_BGR, dtype=np.uint8)
    for name, (x0, y0, x1, y1) in TowerSettings().footprints.items():
        if name in destroyed:
            continue
        color = RED_BGR if name.startswith("enemy") else BLUE_BGR
        frame[int(y0 * 20) : int(y1 * 20), int(x0 * 20) : int(x1 * 20)] = color
    return frame


def test_tower_is_destroyed_only_after_missing_for_a_while() -> None:
    monitor = TowerMonitor(TowerSettings(destroyed_after_seconds=2.0))
    assert monitor.update(arena(), GRID, 0.0).destroyed == frozenset()
    assert monitor.update(arena({"enemy_right"}), GRID, 1.0).enemy_alive("right")
    assert monitor.update(arena({"enemy_right"}), GRID, 2.0).enemy_alive("right")
    assert not monitor.update(arena({"enemy_right"}), GRID, 3.1).enemy_alive("right")


def test_brief_occlusion_does_not_destroy_and_destroyed_never_revives() -> None:
    monitor = TowerMonitor(TowerSettings(destroyed_after_seconds=2.0))
    monitor.update(arena({"own_left"}), GRID, 0.0)
    assert monitor.update(arena(), GRID, 1.0).alive("own_left")
    for moment in (2.0, 4.5):
        state = monitor.update(arena({"own_left"}), GRID, moment)
    assert not state.alive("own_left")
    assert not monitor.update(arena(), GRID, 5.0).alive("own_left")
    monitor.reset()
    assert monitor.update(arena(), GRID, 6.0).alive("own_left")


CONFIG = EngineConfig.from_dict(
    {
        "card_roles": {"goblin_barrel": "win_condition", "princess": "defense", "goblin_gang": "defense"},
        "role_priority": {"defend": ["defense"], "push": ["win_condition"]},
        "mode_excluded_roles": {"defend": ["win_condition"]},
        "card_push_positions": {"goblin_barrel": {"left": [3, 6], "right": [14, 6], "king": [8, 3]}},
        "card_defense": {"princess": {"row": 27}, "goblin_gang": {"y_offset": 0}},
        "defense": {"threat_row": 15},
    }
)


def state(names, elixir=10.0, enemies=(), destroyed=frozenset()) -> GameState:
    hand = tuple(HandCard(i, True, True, 100.0, name) for i, name in enumerate(names))
    troops = tuple(Detection("enemy_troop", 0.9, PixelRect(0, 0, 1, 1), Side.ENEMY, tile) for tile in enemies)
    return GameState(
        timestamp=0.0,
        layout=LAYOUT,
        in_battle=True,
        elixir=elixir,
        hand=hand,
        troops=troops,
        towers=TowerState(frozenset(destroyed)),
    )


def test_tower_card_skips_destroyed_tower_then_goes_for_the_king() -> None:
    def target(destroyed):
        suggestion = DecisionEngine(CONFIG).decide(state(("goblin_barrel",), destroyed=destroyed))
        return suggestion.tile if suggestion else None

    assert target(set()) == (14, 6)
    assert target({"enemy_right"}) == (3, 6)
    assert target({"enemy_right", "enemy_left"}) == (8, 3)


def test_defense_placement_follows_the_card() -> None:
    princess = DecisionEngine(CONFIG).decide(state(("princess",), elixir=5.0, enemies=[(3, 18)]))
    gang = DecisionEngine(CONFIG).decide(state(("goblin_gang",), elixir=5.0, enemies=[(3, 18)]))
    assert princess.mode is Mode.DEFEND and princess.tile == (5, 27)
    assert gang.mode is Mode.DEFEND and gang.tile == (5, 18)


def test_win_condition_is_never_used_to_defend() -> None:
    assert DecisionEngine(CONFIG).decide(state(("goblin_barrel",), elixir=5.0, enemies=[(3, 18)])) is None
