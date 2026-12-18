from src.config import DEFAULT_RULES_PATH
from src.decision.engine import DecisionEngine, EngineConfig, Mode
from src.vision.layout import Layout, NormRect, PixelRect
from src.vision.state_extractor import Detection, GameState, HandCard, Side

LAYOUT = Layout(
    arena=NormRect(0.0, 0.0, 1.0, 0.8),
    elixir_bar=NormRect(0.3, 0.95, 0.6, 0.02),
    cards=tuple(NormRect(0.2 + 0.19 * i, 0.82, 0.18, 0.12) for i in range(4)),
).resolve(720, 1280)


def hand(*affordable: bool, names: tuple[str | None, ...] = (None,) * 4) -> tuple[HandCard, ...]:
    return tuple(HandCard(i, True, ok, 100.0 if ok else 10.0, names[i]) for i, ok in enumerate(affordable))


def enemy(tile: tuple[int, int]) -> Detection:
    return Detection("enemy_knight", 0.9, PixelRect(0, 0, 1, 1), Side.ENEMY, tile)


def state(elixir: float | None, cards, troops=(), t: float = 0.0) -> GameState:
    return GameState(timestamp=t, layout=LAYOUT, in_battle=True, elixir=elixir, hand=cards, troops=tuple(troops))


def engine() -> DecisionEngine:
    return DecisionEngine(EngineConfig.load(DEFAULT_RULES_PATH))


def test_defends_against_enemy_on_our_side() -> None:
    suggestion = engine().decide(state(5.0, hand(False, True, True, False), [enemy((3, 20))]))
    assert suggestion is not None
    assert suggestion.mode is Mode.DEFEND
    assert suggestion.card_index == 1
    assert suggestion.tile == (5, 23)


def test_ignores_enemy_still_on_their_side() -> None:
    assert engine().decide(state(5.0, hand(True, True, True, True), [enemy((3, 5))])) is None


def test_pushes_at_full_elixir_on_lane_without_enemies() -> None:
    suggestion = engine().decide(state(10.0, hand(True, True, True, True), [enemy((14, 4))]))
    assert suggestion is not None
    assert suggestion.mode is Mode.PUSH
    assert suggestion.tile == (3, 30)


def test_no_suggestion_without_affordable_cards() -> None:
    assert engine().decide(state(10.0, hand(False, False, False, False))) is None


def test_prefers_card_role_when_names_are_known() -> None:
    config = EngineConfig.from_dict(
        {
            "card_roles": {"fireball": "spell", "giant": "tank", "hog_rider": "win_condition", "knight": "defense"},
            "role_priority": {"defend": ["defense"], "push": ["win_condition", "tank"]},
        }
    )
    cards = hand(True, True, True, True, names=("fireball", "giant", "hog_rider", "knight"))
    suggestion = DecisionEngine(config).decide(state(10.0, cards))
    assert suggestion is not None and suggestion.card_index == 2
    defense = DecisionEngine(config).decide(state(5.0, cards, [enemy((3, 20))]))
    assert defense is not None and defense.card_index == 3


def test_suggestion_held_briefly_then_released() -> None:
    advisor = engine()
    cards = hand(True, True, True, True)
    first = advisor.decide(state(10.0, cards, t=0.0))
    assert advisor.decide(state(4.0, cards, t=0.5)) == first
    assert advisor.decide(state(4.0, cards, t=2.0)) is None


def test_hysteresis_keeps_push_slightly_below_threshold() -> None:
    advisor = engine()
    cards = hand(True, True, True, True)
    assert advisor.decide(state(9.0, cards, t=0.0)) is not None
    assert advisor.decide(state(8.7, cards, t=5.0)) is not None
    assert advisor.decide(state(8.0, cards, t=10.0)) is None


DECK_CONFIG = EngineConfig.from_dict(
    {
        "card_roles": {"goblin_barrel": "win_condition", "knight": "tank", "rocket": "spell", "princess": "defense"},
        "role_priority": {"defend": ["defense", "tank"], "push": ["win_condition", "tank"]},
        "card_push_positions": {"goblin_barrel": {"left": [3, 6], "right": [14, 6]}},
    }
)


def test_never_suggests_spells() -> None:
    cards = hand(True, True, False, False, names=("rocket", None, None, None))
    suggestion = DecisionEngine(DECK_CONFIG).decide(state(10.0, cards))
    assert suggestion is not None and suggestion.card_index == 1
    only_spell = hand(True, False, False, False, names=("rocket", None, None, None))
    assert DecisionEngine(DECK_CONFIG).decide(state(10.0, only_spell)) is None


def test_card_specific_push_position() -> None:
    cards = hand(True, True, True, True, names=("princess", "goblin_barrel", "knight", "rocket"))
    suggestion = DecisionEngine(DECK_CONFIG).decide(state(10.0, cards))
    assert suggestion is not None and suggestion.card_index == 1 and suggestion.tile == (14, 6)


def test_switches_to_better_role_when_it_arrives() -> None:
    advisor = DecisionEngine(DECK_CONFIG)
    first = advisor.decide(state(10.0, hand(True, True, False, False, names=("princess", None, None, None)), t=0.0))
    assert first is not None and first.card_index == 0
    arrived = hand(True, True, True, False, names=("princess", None, "goblin_barrel", None))
    second = advisor.decide(state(10.0, arrived, t=0.5))
    assert second is not None and second.card_index == 2
