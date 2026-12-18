import cv2
import numpy as np
import pytest

from src.config import DEFAULT_ROIS_PATH, VisionConfig
from src.vision.card_classifier import CardClassifier, CardCollector
from src.vision.layout import ArenaGrid, NormRect, PixelRect
from src.vision.state_extractor import (
    CardSettings,
    ElixirReader,
    ElixirSettings,
    HandReader,
    MockTroopDetector,
    Side,
    StateExtractor,
    side_from_label,
)

ELIXIR_PINK_BGR = (208, 40, 200)
EMPTY_BAR_BGR = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[108, 246, 118]]]), cv2.COLOR_HSV2BGR)[0, 0])


def elixir_bar(width: int, fraction: float, segments: int = 10, height: int = 14) -> np.ndarray:
    roi = np.full((height, width, 3), EMPTY_BAR_BGR, dtype=np.uint8)
    roi[:, : round(width * fraction)] = ELIXIR_PINK_BGR
    for i in range(1, segments):
        x = round(i * width / segments)
        roi[:, x : x + 2] = (10, 10, 10)
    return roi


def card_art(seed: int, size: tuple[int, int] = (110, 90)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (11, 9, 3), dtype=np.uint8)
    return cv2.resize(small, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)


def grayed_out(card: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    washed = np.clip(gray * 0.5 + 110, 0, 255).astype(np.uint8)
    return cv2.cvtColor(washed, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("fraction", [0.0, 0.3, 0.55, 1.0])
def test_elixir_reader_tolerates_segment_dividers(fraction: float) -> None:
    reading = ElixirReader(ElixirSettings()).read(elixir_bar(400, fraction))
    assert reading == pytest.approx(fraction * 10, abs=0.3)


def test_elixir_icon_over_first_segment_reads_zero() -> None:
    reader = ElixirReader(ElixirSettings(hidden_left_fraction=0.1))
    assert reader.read(elixir_bar(400, 0.1)) == 0.0
    assert reader.read(elixir_bar(400, 0.6)) == pytest.approx(6.0, abs=0.3)


def test_elixir_reader_handles_empty_roi() -> None:
    assert ElixirReader(ElixirSettings()).read(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_bar_visibility_tells_battle_from_menu() -> None:
    reader = ElixirReader(ElixirSettings())
    assert reader.is_bar_visible(elixir_bar(400, 0.0))
    assert reader.is_bar_visible(elixir_bar(400, 0.7))
    assert not reader.is_bar_visible(card_art(1, (14, 400)))


def test_hand_reader_detects_grayed_out_and_empty_slots() -> None:
    colored = card_art(1, (100, 100))
    frame = np.concatenate([colored, grayed_out(colored), np.full((100, 100, 3), (200, 120, 30), np.uint8)], axis=1)
    slots = [PixelRect(0, 0, 100, 100), PixelRect(100, 0, 200, 100), PixelRect(200, 0, 300, 100)]
    hand = HandReader(CardSettings()).read(frame, slots)
    assert [(card.present, card.affordable) for card in hand] == [(True, True), (True, False), (False, False)]


def test_card_classifier_matches_colored_grayed_and_scaled_art() -> None:
    classifier = CardClassifier()
    for seed, name in enumerate(["knight", "archers", "fireball", "giant"]):
        classifier.add(name, card_art(seed))
    archers = card_art(1)
    assert classifier.classify(archers)[0] == "archers"
    assert classifier.classify(grayed_out(archers))[0] == "archers"
    name, score, _ = classifier.classify(cv2.resize(archers, (45, 55), interpolation=cv2.INTER_AREA))
    assert name == "archers" and score > 0.6
    assert classifier.classify(card_art(99))[1] < 0.6


def offer_until_stable(collector: CardCollector, slot: int, crop: np.ndarray):
    return [collector.offer(slot, crop) for _ in range(CardCollector.STABLE_STREAK + 1)][-1]


def test_card_collector_saves_each_card_once(tmp_path) -> None:
    collector = CardCollector(tmp_path, CardClassifier(), min_score=0.6)
    assert offer_until_stable(collector, 0, card_art(1)) is not None
    assert offer_until_stable(collector, 1, card_art(1)) is None
    assert offer_until_stable(collector, 2, card_art(2)) is not None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["carta_1.png", "carta_2.png"]
    assert CardClassifier.load(tmp_path).classify(card_art(2))[0] == "carta_2"


def test_card_collector_ignores_cards_in_motion(tmp_path) -> None:
    collector = CardCollector(tmp_path, CardClassifier(), min_score=0.6)
    for seed in range(5):
        assert collector.offer(0, card_art(seed)) is None
    assert not any(tmp_path.iterdir())


def test_norm_rect_scales_with_window_size() -> None:
    rect = NormRect(0.25, 0.5, 0.5, 0.25)
    assert rect.to_pixels(720, 1280) == PixelRect(180, 640, 540, 960)
    assert rect.to_pixels(540, 960) == PixelRect(135, 480, 405, 720)


def test_norm_rect_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        NormRect(0.8, 0.1, 0.5, 0.1)


def test_grid_tile_round_trip() -> None:
    grid = ArenaGrid(PixelRect(20, 100, 20 + 18 * 30, 100 + 32 * 25), 18, 32)
    for tile in [(0, 0), (8, 16), (17, 31), (3, 25)]:
        assert grid.tile_at(*grid.tile_center(*tile)) == tile


def test_side_from_label() -> None:
    assert side_from_label("enemy_knight") is Side.ENEMY
    assert side_from_label("knight-ally") is Side.ALLY
    assert side_from_label("royal_giant") is Side.UNKNOWN


def make_extractor(vision: VisionConfig, debounce: int = 1) -> StateExtractor:
    return StateExtractor(
        vision.layout,
        ElixirReader(vision.elixir),
        HandReader(vision.cards),
        detector=MockTroopDetector(clock=lambda: 7.0),
        battle_debounce_frames=debounce,
        battle_exit_frames=debounce,
    )


def test_default_config_and_pipeline_on_synthetic_frame() -> None:
    vision = VisionConfig.load(DEFAULT_ROIS_PATH)
    frame = np.zeros((915, 515, 3), dtype=np.uint8)
    bar = vision.layout.resolve(515, 915).elixir_bar
    frame[bar.y0 : bar.y1, bar.x0 : bar.x1] = elixir_bar(bar.width, 0.5, height=bar.height)
    state = make_extractor(vision).extract(frame)
    assert state.in_battle
    assert state.elixir == pytest.approx(5.0, abs=0.3)
    assert len(state.hand) == 4
    assert len(state.troops) == 1 and state.troops[0].tile is not None


def test_pipeline_outside_battle_reports_nothing() -> None:
    vision = VisionConfig.load(DEFAULT_ROIS_PATH)
    state = make_extractor(vision).extract(np.zeros((915, 515, 3), dtype=np.uint8))
    assert not state.in_battle
    assert state.elixir is None and state.hand == () and state.troops == ()


def battle_frame() -> np.ndarray:
    vision = VisionConfig.load(DEFAULT_ROIS_PATH)
    frame = np.zeros((915, 515, 3), dtype=np.uint8)
    bar = vision.layout.resolve(515, 915).elixir_bar
    frame[bar.y0 : bar.y1, bar.x0 : bar.x1] = elixir_bar(bar.width, 0.5, height=bar.height)
    return frame


def test_leaving_battle_takes_longer_than_entering() -> None:
    vision = VisionConfig.load(DEFAULT_ROIS_PATH)
    extractor = StateExtractor(
        vision.layout,
        ElixirReader(vision.elixir),
        HandReader(vision.cards),
        battle_debounce_frames=2,
        battle_exit_frames=5,
    )
    menu, battle = np.zeros((915, 515, 3), dtype=np.uint8), battle_frame()
    assert [extractor.extract(battle).in_battle for _ in range(2)] == [False, True]
    assert [extractor.extract(menu).in_battle for _ in range(5)] == [True, True, True, True, False]


def test_card_match_requires_margin_over_runner_up() -> None:
    classifier = CardClassifier()
    classifier.add("archers", card_art(1))
    classifier.add("archers_copy", card_art(1))
    name, score, margin = classifier.classify(card_art(1))
    assert score > 0.9 and margin < 0.05
    reader = HandReader(CardSettings(), classifier)
    frame = card_art(1, (100, 100))
    assert reader.name_of(frame, PixelRect(0, 0, 100, 100)) is None


def test_battle_state_needs_consecutive_frames_to_flip() -> None:
    extractor = make_extractor(VisionConfig.load(DEFAULT_ROIS_PATH), debounce=3)
    menu, battle = np.zeros((915, 515, 3), dtype=np.uint8), battle_frame()
    assert [extractor.extract(battle).in_battle for _ in range(3)] == [False, False, True]
    assert extractor.extract(menu).in_battle
    assert extractor.extract(battle).in_battle
    assert [extractor.extract(menu).in_battle for _ in range(3)] == [True, True, False]
