import cv2
import numpy as np

from src.config import DEFAULT_ROIS_PATH, VisionConfig
from src.decision.engine import EngineConfig, Mode, Suggestion
from src.tools.evaluate import Frame, PlayDetector, _without_static_markers, analyze
from src.vision.deploy_markers import find_deploy_markers
from src.vision.state_extractor import Detection, GameState, HandCard, Side
from tests.test_engine import LAYOUT

CONFIG = EngineConfig.from_dict({"card_costs": {"knight": 3, "archers": 3}})


def state(hand: tuple[str | None, ...], elixir: float = 5.0, enemies=()) -> GameState:
    cards = tuple(HandCard(i, name != "", name != "", 100.0, name or None) for i, name in enumerate(hand))
    troops = tuple(Detection("enemy_troop", 0.9, LAYOUT.arena, Side.ENEMY, tile) for tile in enemies)
    return GameState(timestamp=0.0, layout=LAYOUT, in_battle=True, elixir=elixir, hand=cards, troops=troops)


def test_play_detected_when_known_card_leaves_its_slot() -> None:
    detector = PlayDetector(stable_frames=2)
    sequence = [
        ("knight", "archers"),
        ("knight", "archers"),
        ("knight", None),
        ("", "archers"),
        ("giant", "archers"),
    ]
    plays = [detector.feed(state(hand)) for hand in sequence]
    assert plays == [[], [], [], [(0, "knight")], []]


def test_unstable_reading_is_not_a_play() -> None:
    detector = PlayDetector(stable_frames=2)
    plays = [detector.feed(state(hand)) for hand in [("knight",), ("archers",), ("knight",)]]
    assert plays == [[], [], []]


def test_finds_elixir_drop_and_ignores_big_pink_shapes() -> None:
    vision = VisionConfig.load(DEFAULT_ROIS_PATH)
    grid = vision.layout.resolve(515, 915).grid
    frame = np.full((915, 515, 3), (60, 170, 120), dtype=np.uint8)
    drop_x, drop_y = (round(v) for v in grid.tile_center(5, 22))
    cv2.ellipse(frame, (drop_x, drop_y), (10, 12), 0, 0, 360, (208, 40, 200), -1)
    cv2.rectangle(frame, (300, 100), (345, 145), (208, 40, 200), -1)
    markers = find_deploy_markers(frame, grid, vision.elixir)
    assert [grid.tile_at(*m) for m in markers] == [(5, 22)]


def test_long_lived_markers_are_treated_as_ui() -> None:
    frames = [Frame(i * 0.5, state(("knight",)), None, ((16, 31),) if i != 4 else ()) for i in range(10)]
    frames[2] = Frame(1.0, frames[2].state, None, ((16, 31), (5, 22)))
    cleaned = _without_static_markers(frames)
    assert all((16, 31) not in frame.markers for frame in cleaned)
    assert cleaned[2].markers == ((5, 22),)


def test_analyze_links_play_position_and_previous_suggestion() -> None:
    suggestion = Suggestion(0, (5, 23), Mode.DEFEND, "Defender")
    hands = [("knight", "archers")] * 3 + [("", "archers"), ("giant", "archers")]
    elixirs = [5.0, 5.0, 5.0, 2.0, 2.2]
    frames = [
        Frame(
            i * 0.5, state(hand, elixir, enemies=[(4, 20)]), suggestion if i < 3 else None, ((5, 22),) if i == 3 else ()
        )
        for i, (hand, elixir) in enumerate(zip(hands, elixirs, strict=True))
    ]
    report = analyze(frames, CONFIG)
    assert len(report.plays) == 1
    play = report.plays[0]
    assert (play.card, play.tile, play.under_threat) == ("knight", (5, 22), True)
    assert play.suggested_card == "knight" and play.tile_error == 1.0
    assert play.elixir_before - play.elixir_after >= 3 - 1.5
    assert report.threats and report.threats[0].engine_reaction == 0.0
