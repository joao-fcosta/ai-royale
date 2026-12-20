from src.decision.engine import DecisionEngine, EngineConfig, Mode
from src.vision.layout import PixelRect
from src.vision.state_extractor import Detection, GameState, HandCard, Side
from tests.test_engine import LAYOUT

CONFIG = EngineConfig.from_dict(
    {
        "card_roles": {"rocket": "spell", "knight": "defense", "princess": "defense"},
        "role_priority": {"defend": ["defense"]},
        "excluded_roles": ["spell"],
        "counters": {"wizard": ["rocket", "knight"], "bats": ["princess"]},
        "defense": {"threat_row": 15, "y_offset": 3, "lead_seconds": 0.0},
    }
)


def state(names, enemy_troop=None, affordable=None) -> GameState:
    affordable = affordable or [True] * len(names)
    hand = tuple(HandCard(i, True, ok, 100.0, name) for i, (name, ok) in enumerate(zip(names, affordable, strict=True)))
    enemy = Detection("enemy_troop", 0.9, PixelRect(0, 0, 1, 1), Side.ENEMY, (4, 18), troop=enemy_troop)
    return GameState(timestamp=0.0, layout=LAYOUT, in_battle=True, elixir=6.0, hand=hand, troops=(enemy,))


def test_counter_spell_is_aimed_at_the_threat() -> None:
    suggestion = DecisionEngine(CONFIG).decide(state(("knight", "rocket"), "wizard"))
    assert suggestion.mode is Mode.DEFEND and suggestion.card_index == 1
    assert suggestion.tile == (4, 18) and "wizard" in suggestion.reason


def test_next_counter_when_the_first_is_not_affordable() -> None:
    suggestion = DecisionEngine(CONFIG).decide(state(("knight", "rocket"), "wizard", [True, False]))
    assert suggestion.card_index == 0 and suggestion.tile == (6, 21)


def test_unknown_troop_falls_back_to_roles_and_never_to_spells() -> None:
    suggestion = DecisionEngine(CONFIG).decide(state(("rocket", "princess"), None))
    assert suggestion.card_index == 1
    assert DecisionEngine(CONFIG).decide(state(("rocket",), None)) is None


def test_no_counter_in_hand_uses_role_choice() -> None:
    suggestion = DecisionEngine(CONFIG).decide(state(("knight", "rocket"), "bats"))
    assert suggestion.card_index == 0 and suggestion.reason.startswith("Defender")
