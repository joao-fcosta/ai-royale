from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from src.vision.state_extractor import Detection, GameState, HandCard, Side

LANE_LABELS = {"left": "esquerda", "right": "direita", "king": "torre do Rei"}
LANES = ("left", "right")


class Mode(StrEnum):
    DEFEND = "defend"
    PUSH = "push"


@dataclass(frozen=True)
class Suggestion:
    card_index: int
    tile: tuple[int, int]
    mode: Mode
    reason: str


@dataclass(frozen=True)
class DefenseRule:
    min_elixir: float = 3.0
    threat_row: int = 13
    y_offset: int = 3
    pull_to_center: int = 2
    lead_seconds: float = 0.5

    @classmethod
    def from_dict(cls, data: dict) -> DefenseRule:
        return cls(
            min_elixir=float(data.get("min_elixir", cls.min_elixir)),
            threat_row=int(data.get("threat_row", cls.threat_row)),
            y_offset=int(data.get("y_offset", cls.y_offset)),
            pull_to_center=int(data.get("pull_to_center", cls.pull_to_center)),
            lead_seconds=float(data.get("lead_seconds", cls.lead_seconds)),
        )


@dataclass(frozen=True)
class CardPlacement:
    """Per-card defensive placement: a fixed row (ranged units kept safe) or an offset from the threat."""

    row: int | None = None
    y_offset: int | None = None
    pull_to_center: int | None = None

    @classmethod
    def from_dict(cls, data: dict) -> CardPlacement:
        def optional(key: str) -> int | None:
            return int(data[key]) if key in data else None

        return cls(row=optional("row"), y_offset=optional("y_offset"), pull_to_center=optional("pull_to_center"))


def _default_push_positions() -> dict[str, tuple[int, int]]:
    return {"left": (3, 30), "right": (14, 30)}


@dataclass(frozen=True)
class PushRule:
    min_elixir: float = 9.0
    punish_min_elixir: float = 6.0
    opponent_low_elixir: float = 2.5
    default_lane: str = "right"
    positions: dict[str, tuple[int, int]] = field(default_factory=_default_push_positions)

    @classmethod
    def from_dict(cls, data: dict) -> PushRule:
        positions = data.get("positions")
        rule = cls(
            min_elixir=float(data.get("min_elixir", cls.min_elixir)),
            punish_min_elixir=float(data.get("punish_min_elixir", cls.punish_min_elixir)),
            opponent_low_elixir=float(data.get("opponent_low_elixir", cls.opponent_low_elixir)),
            default_lane=str(data.get("default_lane", cls.default_lane)),
            positions=(
                {lane: (int(x), int(y)) for lane, (x, y) in positions.items()}
                if positions
                else _default_push_positions()
            ),
        )
        missing = {"left", "right", rule.default_lane} - rule.positions.keys()
        if missing:
            raise ValueError(f"push.positions sem as lanes: {sorted(missing)}")
        return rule


@dataclass(frozen=True)
class EngineConfig:
    defense: DefenseRule = field(default_factory=DefenseRule)
    push: PushRule = field(default_factory=PushRule)
    card_preference: tuple[int, ...] = (0, 1, 2, 3)
    card_roles: dict[str, str] = field(default_factory=dict)
    role_priority: dict[Mode, tuple[str, ...]] = field(default_factory=dict)
    excluded_roles: tuple[str, ...] = ("spell",)
    mode_excluded_roles: dict[Mode, tuple[str, ...]] = field(default_factory=dict)
    card_push_positions: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)
    card_costs: dict[str, int] = field(default_factory=dict)
    card_defense: dict[str, CardPlacement] = field(default_factory=dict)
    counters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    hold_seconds: float = 1.0
    hysteresis_elixir: float = 0.5

    @classmethod
    def from_dict(cls, data: dict) -> EngineConfig:
        return cls(
            defense=DefenseRule.from_dict(data.get("defense", {})),
            push=PushRule.from_dict(data.get("push", {})),
            card_preference=tuple(int(i) for i in data.get("card_preference", cls.card_preference)),
            card_roles={str(k).lower(): str(v) for k, v in data.get("card_roles", {}).items()},
            role_priority={Mode(mode): tuple(roles) for mode, roles in data.get("role_priority", {}).items()},
            excluded_roles=tuple(data.get("excluded_roles", cls.excluded_roles)),
            mode_excluded_roles={
                Mode(mode): tuple(roles) for mode, roles in data.get("mode_excluded_roles", {}).items()
            },
            card_push_positions={
                str(name).lower(): {lane: (int(x), int(y)) for lane, (x, y) in lanes.items()}
                for name, lanes in data.get("card_push_positions", {}).items()
            },
            hold_seconds=float(data.get("hold_seconds", cls.hold_seconds)),
            hysteresis_elixir=float(data.get("hysteresis_elixir", cls.hysteresis_elixir)),
            card_costs={str(name).lower(): int(cost) for name, cost in data.get("card_costs", {}).items()},
            counters={
                str(troop).lower(): tuple(str(card).lower() for card in cards)
                for troop, cards in data.get("counters", {}).items()
            },
            card_defense={
                str(name).lower(): CardPlacement.from_dict(placement)
                for name, placement in data.get("card_defense", {}).items()
            },
        )

    @classmethod
    def load(cls, path: Path) -> EngineConfig:
        with path.open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))


class DecisionEngine:
    """Rule-based advisor: defend against the closest enemy on our side, otherwise spend elixir when full.

    Cards are ranked by how well their role fits the situation (role_priority), then by card_preference.
    Roles in excluded_roles (spells by default) are never suggested, since placing them needs a target.
    """

    def __init__(self, config: EngineConfig, grid_cols: int = 18, grid_rows: int = 32) -> None:
        self._config = config
        self._cols = grid_cols
        self._rows = grid_rows
        self._own_first_row = grid_rows // 2 + 1
        self._last: Suggestion | None = None
        self._last_time = -math.inf

    def decide(self, state: GameState) -> Suggestion | None:
        if state.elixir is None:
            self._last = None
            return None
        candidate = self._defend(state) or self._push(state)
        return self._stabilize(candidate, state)

    def _anticipated_tile(self, troop: Detection) -> tuple[int, int]:
        """Where a tracked troop will be after lead_seconds, so the defense lands in its path."""
        tile_x, tile_y = troop.tile
        if troop.velocity is None:
            return troop.tile
        lead = self._config.defense.lead_seconds
        x = min(max(round(tile_x + troop.velocity[0] * lead), 0), self._cols - 1)
        y = min(max(round(tile_y + troop.velocity[1] * lead), 0), self._rows - 1)
        return x, y

    def _defend(self, state: GameState) -> Suggestion | None:
        rule = self._config.defense
        threats = [
            (self._anticipated_tile(troop), troop)
            for troop in state.troops
            if troop.side is Side.ENEMY and troop.tile is not None
        ]
        threats = [(tile, troop) for tile, troop in threats if tile[1] >= rule.threat_row]
        if not threats or state.elixir < self._threshold(Mode.DEFEND, rule.min_elixir):
            return None
        tile, threat = max(threats, key=lambda item: item[0][1])
        counter = self._counter_card(state.hand, threat.troop)
        if counter is not None:
            target = tile if self._role(counter) in self._config.excluded_roles else self._defensive_tile(tile, counter)
            return Suggestion(counter.index, target, Mode.DEFEND, f"Counter: {threat.troop}")
        card = self._pick_card(state.hand, Mode.DEFEND)
        if card is None:
            return None
        name = threat.troop or threat.label
        return Suggestion(card.index, self._defensive_tile(tile, card), Mode.DEFEND, f"Defender {name}")

    def _counter_card(self, hand: Iterable[HandCard], troop: str | None) -> HandCard | None:
        """First affordable card of the threat's counter list. Spells qualify here, aimed at the threat itself,
        since an identified target is exactly what they were missing."""
        options = self._config.counters.get(troop, ()) if troop else ()
        available = {card.name.lower(): card for card in hand if card.affordable and card.name}
        last = self._last
        if last is not None and last.mode is Mode.DEFEND:
            previous = next((c for c in available.values() if c.index == last.card_index), None)
            if previous is not None and previous.name.lower() in options:
                return previous
        return next((available[name] for name in options if name in available), None)

    def _push(self, state: GameState) -> Suggestion | None:
        rule = self._config.push
        opponent = state.opponent
        punish = opponent is not None and opponent.elixir <= rule.opponent_low_elixir
        if state.elixir < self._threshold(Mode.PUSH, rule.punish_min_elixir if punish else rule.min_elixir):
            return None
        card = self._pick_card(state.hand, Mode.PUSH)
        if card is None:
            return None
        overrides = self._config.card_push_positions.get(card.name.lower(), {}) if card.name else {}
        lane = self._push_lane(state, overrides)
        if lane is None:
            return None
        tile = overrides.get(lane, rule.positions.get(lane))
        reason = "Oponente sem elixir" if punish else "Elixir cheio"
        return Suggestion(card.index, tile, Mode.PUSH, f"{reason}: {LANE_LABELS.get(lane, lane)}")

    def _push_lane(self, state: GameState, overrides: dict[str, tuple[int, int]]) -> str | None:
        """Cards aimed at a tower (an enemy-side push position) only go to lanes whose tower still stands, and
        to the king tower once both are down; other cards follow the lane with fewer enemies."""
        targets_tower = any(y < self._config.defense.threat_row for _, y in overrides.values())
        if not targets_tower:
            return self._weaker_lane(state.troops, LANES)
        standing = tuple(lane for lane in LANES if state.towers.enemy_alive(lane))
        if standing:
            return self._weaker_lane(state.troops, standing)
        return "king" if "king" in overrides else None

    def _threshold(self, mode: Mode, base: float) -> float:
        active = self._last is not None and self._last.mode is mode
        return base - self._config.hysteresis_elixir if active else base

    def _defensive_tile(self, troop_tile: tuple[int, int], card: HandCard) -> tuple[int, int]:
        rule = self._config.defense
        placement = self._config.card_defense.get(card.name.lower(), CardPlacement()) if card.name else CardPlacement()
        pull = rule.pull_to_center if placement.pull_to_center is None else placement.pull_to_center
        offset = rule.y_offset if placement.y_offset is None else placement.y_offset
        tile_x, tile_y = troop_tile
        center = (self._cols - 1) / 2
        shift = max(-pull, min(pull, center - tile_x))
        x = min(max(round(tile_x + shift), 0), self._cols - 1)
        y = placement.row if placement.row is not None else tile_y + offset
        return x, min(max(y, self._own_first_row), self._rows - 1)

    def _weaker_lane(self, troops: Iterable[Detection], lanes: tuple[str, ...]) -> str:
        if len(lanes) == 1:
            return lanes[0]
        enemy_x = [troop.tile[0] for troop in troops if troop.side is Side.ENEMY and troop.tile is not None]
        left = sum(1 for x in enemy_x if x < self._cols / 2)
        right = len(enemy_x) - left
        if left == right:
            return self._config.push.default_lane
        return "left" if left < right else "right"

    def _role(self, card: HandCard) -> str | None:
        return self._config.card_roles.get(card.name.lower()) if card.name else None

    def _rank(self, card: HandCard, mode: Mode) -> tuple[int, int]:
        priorities = self._config.role_priority.get(mode, ())
        role = self._role(card)
        role_rank = priorities.index(role) if role in priorities else len(priorities)
        preference = self._config.card_preference
        return role_rank, preference.index(card.index) if card.index in preference else len(preference)

    def _pick_card(self, hand: Iterable[HandCard], mode: Mode) -> HandCard | None:
        excluded = self._config.excluded_roles + self._config.mode_excluded_roles.get(mode, ())
        candidates = [card for card in hand if card.affordable and self._role(card) not in excluded]
        if not candidates:
            return None
        best = min(candidates, key=lambda card: self._rank(card, mode))
        last = self._last
        if last is not None and last.mode is mode:
            previous = next((card for card in candidates if card.index == last.card_index), None)
            if previous is not None and self._rank(previous, mode)[0] == self._rank(best, mode)[0]:
                return previous
        return best

    def _stabilize(self, candidate: Suggestion | None, state: GameState) -> Suggestion | None:
        if candidate is not None:
            self._last, self._last_time = candidate, state.timestamp
            return candidate
        last = self._last
        still_playable = last is not None and any(
            card.index == last.card_index and card.affordable for card in state.hand
        )
        if still_playable and state.timestamp - self._last_time < self._config.hold_seconds:
            return last
        self._last = None
        return None
