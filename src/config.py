from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.capture.window_capture import CaptureConfig
from src.vision.badge_detector import BadgeSettings
from src.vision.layout import Layout
from src.vision.state_extractor import CardSettings, ElixirSettings
from src.vision.towers import TowerSettings
from src.vision.tracker import TrackerSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROIS_PATH = PROJECT_ROOT / "config" / "rois.json"
DEFAULT_RULES_PATH = PROJECT_ROOT / "config" / "rules.json"
CAPTURES_DIR = PROJECT_ROOT / "captures"
CARDS_DIR = PROJECT_ROOT / "config" / "cards"
TROOPS_DIR = PROJECT_ROOT / "config" / "troops"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@dataclass(frozen=True)
class VisionConfig:
    capture: CaptureConfig
    layout: Layout
    elixir: ElixirSettings
    cards: CardSettings
    troops: BadgeSettings
    tracking: TrackerSettings
    towers: TowerSettings

    @classmethod
    def load(cls, path: Path, title_patterns: tuple[str, ...] = ()) -> VisionConfig:
        data = load_json(path)
        capture = CaptureConfig.from_dict(data.get("window", {}))
        return cls(
            capture=capture.with_title_patterns(title_patterns),
            layout=Layout.from_dict(data["layout"]),
            elixir=ElixirSettings.from_dict(data.get("elixir", {})),
            cards=CardSettings.from_dict(data.get("cards", {})),
            troops=BadgeSettings.from_dict(data.get("troops", {})),
            tracking=TrackerSettings.from_dict(data.get("tracking", {})),
            towers=TowerSettings.from_dict(data.get("towers", {})),
        )
