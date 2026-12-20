import cv2
import numpy as np
import pytest

from src.decision.engine import DecisionEngine, EngineConfig, Mode
from src.vision.layout import ArenaGrid, PixelRect
from src.vision.opponent import OpponentSettings, OpponentState, OpponentTracker
from src.vision.state_extractor import Detection, GameState, HandCard, Side
from src.vision.troop_classifier import TroopClassifier, TroopMatch
from tests.test_engine import LAYOUT

GRID = ArenaGrid(PixelRect(0, 0, 18 * 20, 32 * 20), 18, 32)
COLORS = {"knight": (0, 0, 255), "night_witch": (255, 0, 0), "bats": (0, 255, 0), "giant": (0, 255, 255)}
COSTS = {"knight": 3, "night_witch": 4, "bats": 2, "giant": 5}


class ColorClassifier:
    def classify_track(self, crops, min_agreement=0.5) -> TroopMatch:
        color = crops[0][24, 24].astype(int)
        name = min(COLORS, key=lambda n: np.abs(np.array(COLORS[n]) - color).sum())
        return TroopMatch(name, 1.0)


def settings(**overrides) -> OpponentSettings:
    base = {
        "card_costs": COSTS,
        "spawns": {"night_witch": ["bats"]},
        "resolve_after_seconds": 0.5,
        "spawn_wait_seconds": 0.5,
    }
    return OpponentSettings.from_dict(base | overrides)


class Scene:
    """Draws troops as colored squares and feeds them to the tracker frame by frame."""

    def __init__(self, **overrides) -> None:
        self.tracker = OpponentTracker(settings(**overrides), ColorClassifier())
        self.now = 0.0

    def step(self, troops: dict[int, tuple[str, tuple[float, float]]], seconds: float = 0.1) -> OpponentState:
        frame = np.zeros((GRID.rect.height, GRID.rect.width, 3), np.uint8)
        detections = []
        for track_id, (name, (tx, ty)) in troops.items():
            cx, cy = (round(v) for v in GRID.tile_center(tx, ty))
            cv2.rectangle(frame, (cx - 22, cy - 30), (cx + 22, cy + 30), COLORS[name], -1)
            box = PixelRect(cx - 12, cy - 14, cx + 12, cy + 14)
            detections.append(Detection("enemy_troop", 0.9, box, Side.ENEMY, (int(tx), int(ty)), track_id))
        self.now += seconds
        return self.tracker.update(frame, detections, GRID, self.now)

    def run(self, troops, seconds: float, step: float = 0.1) -> OpponentState:
        state = None
        for _ in range(round(seconds / step)):
            state = self.step(troops, step)
        return state


def test_identified_play_costs_elixir_and_elixir_regenerates() -> None:
    scene = Scene()
    state = scene.run({1: ("knight", (4, 6))}, seconds=1.0)
    assert [p.card for p in state.plays] == ["knight"]
    assert state.elixir == pytest.approx(5 + 1.0 / 2.8 - 3, abs=0.15)
    later = scene.run({}, seconds=2.8)
    assert later.elixir == pytest.approx(state.elixir + 1, abs=0.15)


def test_reacquired_troop_is_not_a_new_play() -> None:
    scene = Scene()
    scene.run({1: ("giant", (4, 6))}, seconds=1.0)
    scene.run({}, seconds=0.5)
    state = scene.run({2: ("giant", (4, 7))}, seconds=1.0)
    assert [p.card for p in state.plays] == ["giant"]


def test_summons_around_their_spawner_are_not_plays() -> None:
    scene = Scene()
    scene.run({1: ("night_witch", (8, 4))}, seconds=1.0)
    state = scene.run({1: ("night_witch", (8, 5)), 2: ("bats", (10, 6)), 3: ("bats", (6, 6))}, seconds=2.0)
    assert [p.card for p in state.plays] == ["night_witch"]


def test_late_identified_spawner_refunds_its_summons() -> None:
    scene = Scene(min_crops=8)
    scene.run({2: ("bats", (10, 6))}, seconds=0.4)
    state = scene.run({2: ("bats", (10, 6)), 1: ("night_witch", (8, 4))}, seconds=2.0)
    assert [p.card for p in state.plays] == ["night_witch"]


def test_troop_first_seen_on_our_side_walked_in() -> None:
    state = Scene().run({1: ("knight", (4, 22))}, seconds=1.5)
    assert state.plays == ()


def test_hand_follows_the_card_cycle() -> None:
    tracker = OpponentTracker(settings(), ColorClassifier())
    cards = ["a", "b", "c", "d", "e", "f", "g", "h", "a"]
    tracker._state_sequence = cards
    plays = [type("P", (), {"status": "played", "card": c, "time": i, "tile": (0, 0)})() for i, c in enumerate(cards)]
    tracker._plays = plays
    state = tracker._state()
    assert state.deck == ("a", "b", "c", "d", "e", "f", "g", "h")
    assert set(state.hand) == {"b", "c", "d", "e"}
    assert state.next_card == "f"


def test_engine_punishes_an_opponent_out_of_elixir() -> None:
    config = EngineConfig.from_dict({"push": {"min_elixir": 9.0, "punish_min_elixir": 6.0, "opponent_low_elixir": 2.5}})
    hand = tuple(HandCard(i, True, True, 100.0) for i in range(4))

    def decide(opponent_elixir: float):
        state = GameState(
            timestamp=0.0,
            layout=LAYOUT,
            in_battle=True,
            elixir=7.0,
            hand=hand,
            troops=(),
            opponent=OpponentState(elixir=opponent_elixir),
        )
        return DecisionEngine(config).decide(state)

    assert decide(6.0) is None
    punish = decide(1.0)
    assert punish is not None and punish.mode is Mode.PUSH and "sem elixir" in punish.reason


def test_classifier_reads_library_folders_and_votes_over_a_track(tmp_path) -> None:
    for name, color in (("knight", (40, 40, 200)), ("bats", (200, 60, 160))):
        folder = tmp_path / name
        folder.mkdir()
        for index in range(4):
            crop = np.full((48, 48, 3), color, np.uint8)
            cv2.circle(crop, (24, 30), 6 + index, (255, 255, 255), -1)
            cv2.imwrite(str(folder / f"s_t1_{index}.png"), crop)
    (tmp_path / "_novos").mkdir()
    classifier = TroopClassifier.load(tmp_path, k=3)
    assert classifier.troops == ["bats", "knight"]
    crops = [np.full((48, 48, 3), (45, 40, 190), np.uint8) for _ in range(3)]
    assert classifier.classify_track(crops).name == "knight"
