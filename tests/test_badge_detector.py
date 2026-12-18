import cv2
import numpy as np
import pytest

from src.config import DEFAULT_ROIS_PATH, VisionConfig
from src.tools.export_yolo import export
from src.vision.badge_detector import BadgeTroopDetector
from src.vision.layout import ArenaGrid, PixelRect
from src.vision.state_extractor import Side

GRASS_BGR = (60, 170, 120)
CRIMSON_BGR = (50, 20, 200)
BLUE_BGR = (200, 110, 20)
WHITE_BGR = (255, 255, 255)
YELLOW_BGR = (20, 220, 255)
TILE = 24.5
GRID = ArenaGrid(PixelRect(36, 57, 36 + round(18 * TILE), 57 + 32 * 20), 18, 32)


def arena_frame() -> np.ndarray:
    frame = np.zeros((915, 515, 3), dtype=np.uint8)
    frame[:] = GRASS_BGR
    return frame


def draw_glyphs(frame: np.ndarray, x: int, y: int, color) -> None:
    cv2.rectangle(frame, (x, y), (x + 1, y + 6), color, -1)
    cv2.rectangle(frame, (x + 4, y), (x + 7, y + 6), color, -1)


def draw_badge(frame: np.ndarray, x: int, y: int, plate, digits) -> None:
    cv2.rectangle(frame, (x, y), (x + 13, y + 11), plate, -1)
    draw_glyphs(frame, x + 3, y + 3, digits)


@pytest.mark.parametrize(
    ("plate", "digits", "side"),
    [(CRIMSON_BGR, WHITE_BGR, Side.ENEMY), (BLUE_BGR, YELLOW_BGR, Side.ALLY), (BLUE_BGR, WHITE_BGR, Side.ALLY)],
)
def test_detects_badge_and_side(plate, digits, side) -> None:
    frame = arena_frame()
    draw_badge(frame, 150, 300, plate, digits)
    detections = BadgeTroopDetector().detect(frame, GRID)
    assert [d.side for d in detections] == [side]
    assert detections[0].box.y0 >= 300


def test_ignores_digits_without_badge_plate() -> None:
    frame = arena_frame()
    draw_glyphs(frame, 150, 300, WHITE_BGR)
    assert BadgeTroopDetector().detect(frame, GRID) == []


def test_ignores_badges_inside_king_tower_zone() -> None:
    frame = arena_frame()
    x, y = GRID.tile_center(9, 1)
    draw_badge(frame, round(x) - 7, round(y) - 6, CRIMSON_BGR, WHITE_BGR)
    assert BadgeTroopDetector().detect(frame, GRID) == []


def test_export_writes_yolo_dataset(tmp_path) -> None:
    session = tmp_path / "session_test"
    session.mkdir()
    for index in range(5):
        frame = arena_frame()
        draw_badge(frame, 150 + 10 * index, 300, CRIMSON_BGR, WHITE_BGR)
        cv2.imwrite(str(session / f"frame_{index:05d}.png"), frame)
    out = tmp_path / "dataset"
    totals = export([session], out, VisionConfig.load(DEFAULT_ROIS_PATH), val_fraction=0.4)
    assert totals["train"] + totals["val"] == 5 and totals["boxes"] == 5
    labels = sorted((out / "labels").rglob("*.txt"))
    class_id, *coords = labels[0].read_text().split()
    assert class_id == "1" and all(0.0 < float(value) < 1.0 for value in coords)
    assert "enemy_troop" in (out / "data.yaml").read_text()
