import numpy as np
import pytest

from src.config import DEFAULT_ROIS_PATH, VisionConfig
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


def elixir_bar(width: int, fraction: float, segments: int = 10) -> np.ndarray:
    roi = np.full((14, width, 3), (40, 20, 30), dtype=np.uint8)
    roi[:, : round(width * fraction)] = ELIXIR_PINK_BGR
    for i in range(1, segments):
        x = round(i * width / segments)
        roi[:, x : x + 2] = (10, 10, 10)
    return roi


@pytest.mark.parametrize("fraction", [0.0, 0.3, 0.55, 1.0])
def test_elixir_reader_tolerates_segment_dividers(fraction: float) -> None:
    reading = ElixirReader(ElixirSettings()).read(elixir_bar(400, fraction))
    assert reading == pytest.approx(fraction * 10, abs=0.3)


def test_elixir_reader_handles_empty_roi() -> None:
    assert ElixirReader(ElixirSettings()).read(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_hand_reader_detects_grayed_out_cards() -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[:, :100] = (40, 160, 230)
    frame[:, 100:] = (128, 128, 128)
    hand = HandReader(CardSettings()).read(frame, [PixelRect(0, 0, 100, 100), PixelRect(100, 0, 200, 100)])
    assert [card.affordable for card in hand] == [True, False]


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


def test_default_config_and_pipeline_on_synthetic_frame() -> None:
    vision = VisionConfig.load(DEFAULT_ROIS_PATH)
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    bar = vision.layout.resolve(720, 1280).elixir_bar
    frame[bar.y0 : bar.y1, bar.x0 : bar.x0 + bar.width // 2] = ELIXIR_PINK_BGR
    extractor = StateExtractor(
        vision.layout,
        ElixirReader(vision.elixir),
        HandReader(vision.cards),
        detector=MockTroopDetector(clock=lambda: 7.0),
    )
    state = extractor.extract(frame)
    assert state.elixir == pytest.approx(5.0, abs=0.3)
    assert len(state.hand) == 4
    assert len(state.troops) == 1 and state.troops[0].tile is not None
