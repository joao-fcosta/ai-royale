from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from src.vision.layout import ArenaGrid
from src.vision.state_extractor import Detection, Side
from src.vision.troop_classifier import TroopClassifier, troop_crop


@dataclass(frozen=True)
class OpponentSettings:
    start_elixir: float = 5.0
    max_elixir: float = 10.0
    regen_seconds: float = 2.8
    double_elixir_after: float = 120.0
    deck_size: int = 8
    hand_size: int = 4
    group_seconds: float = 1.0
    group_tiles: float = 3.0
    reacquire_seconds: float = 2.0
    reacquire_tiles: float = 2.0
    duplicate_seconds: float = 6.0
    troop_speed_tiles: float = 1.5
    spawn_tiles: float = 4.5
    own_side_row: int = 17
    resolve_after_seconds: float = 1.0
    spawn_wait_seconds: float = 2.0
    unknown_after_seconds: float = 4.0
    min_crops: int = 3
    max_crops: int = 12
    min_agreement: float = 0.5
    card_costs: dict[str, int] = field(default_factory=dict)
    troop_cards: dict[str, str] = field(default_factory=dict)
    spawns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    deploy_anywhere: tuple[str, ...] = ("goblin_barrel", "miner", "goblin_drill", "graveyard")

    @classmethod
    def from_dict(cls, data: dict) -> OpponentSettings:
        defaults = cls()
        numbers = {
            name: type(getattr(defaults, name))(data[name])
            for name in vars(defaults)
            if name in data and isinstance(getattr(defaults, name), int | float)
        }
        return cls(
            **numbers,
            card_costs={str(k).lower(): int(v) for k, v in data.get("card_costs", {}).items()},
            troop_cards={str(k).lower(): str(v).lower() for k, v in data.get("troop_cards", {}).items()},
            spawns={str(k).lower(): tuple(str(s).lower() for s in v) for k, v in data.get("spawns", {}).items()},
            deploy_anywhere=tuple(str(c).lower() for c in data.get("deploy_anywhere", defaults.deploy_anywhere)),
        )

    def card_of(self, troop: str) -> str:
        return self.troop_cards.get(troop, troop)

    def spawners_of(self, card: str) -> set[str]:
        return {spawner for spawner, children in self.spawns.items() if card in children}


@dataclass(frozen=True)
class OpponentPlay:
    time: float
    card: str | None
    tile: tuple[int, int]
    cost: float


@dataclass(frozen=True)
class OpponentState:
    elixir: float
    plays: tuple[OpponentPlay, ...] = ()
    deck: tuple[str, ...] = ()
    hand: tuple[str | None, ...] = ()
    next_card: str | None = None
    troops: tuple[tuple[int, str], ...] = ()


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    position: tuple[float, float]
    birth_position: tuple[float, float]
    crops: list[np.ndarray] = field(default_factory=list)
    troop: str | None = None
    play: _Play | None = None


@dataclass
class _Play:
    time: float
    position: tuple[float, float]
    tracks: list[_Track] = field(default_factory=list)
    card: str | None = None
    status: str = "pending"

    @property
    def tile(self) -> tuple[int, int]:
        return int(self.position[0]), int(self.position[1])


class OpponentTracker:
    """Infers the opponent's plays, elixir and hand from the enemy troops seen on the arena.

    A play is a group of enemy tracks born together on the opponent's side. It is decided about a second
    later, once its troops are classified, and dropped when it is really a summon (bats around a Night Witch),
    the same troop re-acquired after the tracker lost it, or a unit that walked onto our side. Elixir follows
    the game's regeneration minus the cost of each play. Spells have no level badge and are not seen, so the
    estimate errs high after an enemy spell.
    """

    def __init__(self, settings: OpponentSettings, classifier: TroopClassifier) -> None:
        self._settings = settings
        self._classifier = classifier
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _Track] = {}
        self._lost: list[_Track] = []
        self._plays: list[_Play] = []
        self._start: float | None = None
        self._last_time: float | None = None
        self._elixir = self._settings.start_elixir

    def update(self, frame: np.ndarray, troops: list[Detection], grid: ArenaGrid, now: float) -> OpponentState:
        if self._start is None:
            self._start = now
        self._regenerate(now)
        seen_ids = set()
        for troop in troops:
            if troop.side is not Side.ENEMY or troop.track_id is None:
                continue
            seen_ids.add(troop.track_id)
            position = self._tile_position(troop, grid)
            track = self._tracks.get(troop.track_id)
            if track is None:
                track = self._register(position, now)
                self._tracks[troop.track_id] = track
            track.last_seen, track.position = now, position
            if len(track.crops) < self._settings.max_crops:
                crop = troop_crop(frame, troop, grid)
                if crop is not None:
                    track.crops.append(crop)
            self._classify(track)
        self._forget(seen_ids, now)
        self._resolve_plays(now)
        return self._state()

    @staticmethod
    def _tile_position(troop: Detection, grid: ArenaGrid) -> tuple[float, float]:
        cx, cy = troop.box.center
        return (cx - grid.rect.x0) / grid.tile_width, (cy - grid.rect.y0) / grid.tile_height

    def _register(self, position: tuple[float, float], now: float) -> _Track:
        settings = self._settings
        track = _Track(first_seen=now, last_seen=now, position=position, birth_position=position)
        for lost in self._lost:
            reach = settings.reacquire_tiles + settings.troop_speed_tiles * (now - lost.last_seen)
            if math.dist(lost.position, position) <= reach:
                self._lost.remove(lost)
                track.crops, track.troop, track.play = lost.crops, lost.troop, lost.play
                if track.play is not None:
                    track.play.tracks.append(track)
                return track
        play = next(
            (
                p
                for p in reversed(self._plays)
                if p.status == "pending"
                and now - p.time <= settings.group_seconds
                and math.dist(p.position, position) <= settings.group_tiles
            ),
            None,
        )
        if play is None:
            play = _Play(time=now, position=position)
            self._plays.append(play)
        play.tracks.append(track)
        track.play = play
        return track

    def _classify(self, track: _Track) -> None:
        if track.troop is None and len(track.crops) >= self._settings.min_crops:
            track.troop = self._classifier.classify_track(track.crops, self._settings.min_agreement).name
            if track.troop in self._settings.spawns:
                self._refund_summons(track)

    def _refund_summons(self, spawner: _Track) -> None:
        """A spawner identified late: plays of its summons born around it were not real plays."""
        settings = self._settings
        children = {settings.card_of(child) for child in settings.spawns[spawner.troop]}
        window = settings.resolve_after_seconds + settings.spawn_wait_seconds
        for play in self._plays:
            near = math.dist(play.position, spawner.birth_position) <= settings.spawn_tiles
            if (
                play.status == "played"
                and play.card in children
                and near
                and abs(play.time - spawner.first_seen) <= window
            ):
                play.status = "spawned"
                self._elixir = min(settings.max_elixir, self._elixir + self._cost(play.card))

    def _forget(self, seen_ids: set[int], now: float) -> None:
        for track_id in [i for i in self._tracks if i not in seen_ids]:
            self._lost.append(self._tracks.pop(track_id))
        self._lost = [t for t in self._lost if now - t.last_seen <= self._settings.duplicate_seconds]

    def _known_tracks(self) -> list[_Track]:
        return [*self._tracks.values(), *self._lost]

    def _resolve_plays(self, now: float) -> None:
        settings = self._settings
        for play in self._plays:
            if play.status != "pending" or now - play.time < settings.resolve_after_seconds:
                continue
            labels = Counter(settings.card_of(t.troop) for t in play.tracks if t.troop is not None)
            summons = {card for card in labels if settings.spawners_of(card) & labels.keys()}
            labels = Counter({card: n for card, n in labels.items() if card not in summons})
            if not labels and now - play.time < settings.unknown_after_seconds:
                continue
            play.card = labels.most_common(1)[0][0] if labels else None
            summonable = play.card is not None and settings.spawners_of(play.card)
            if summonable and now - play.time < settings.resolve_after_seconds + settings.spawn_wait_seconds:
                continue
            play.status = self._verdict(play, now)
            if play.status == "played":
                self._elixir = max(0.0, self._elixir - self._cost(play.card))

    def _verdict(self, play: _Play, now: float) -> str:
        settings = self._settings
        if play.position[1] >= settings.own_side_row and play.card not in settings.deploy_anywhere:
            return "walked_in"
        if play.card is None:
            return "played"
        others = [t for t in self._known_tracks() if t.play is not play]
        spawners = settings.spawners_of(play.card)
        if any(t.troop in spawners and self._near(t, play.position, settings.spawn_tiles) for t in others):
            return "spawned"
        for track in others:
            if track.play is None or track.play.status != "played" or track.play.card != play.card:
                continue
            reach = settings.reacquire_tiles + settings.troop_speed_tiles * max(0.0, play.time - track.last_seen)
            if (
                play.time - track.last_seen <= settings.duplicate_seconds
                and math.dist(track.position, play.position) <= reach
            ):
                return "reacquired"
        return "played"

    @staticmethod
    def _near(track: _Track, position: tuple[float, float], distance: float) -> bool:
        return min(math.dist(track.position, position), math.dist(track.birth_position, position)) <= distance

    def _cost(self, card: str | None) -> float:
        costs = self._settings.card_costs
        if card is not None and card in costs:
            return float(costs[card])
        return float(np.mean(list(costs.values()))) if costs else 0.0

    def _regenerate(self, now: float) -> None:
        if self._last_time is not None and now > self._last_time:
            elapsed = self._last_time - self._start
            rate = 2.0 if elapsed >= self._settings.double_elixir_after else 1.0
            gained = (now - self._last_time) * rate / self._settings.regen_seconds
            self._elixir = min(self._settings.max_elixir, self._elixir + gained)
        self._last_time = now

    def _state(self) -> OpponentState:
        played = [p for p in self._plays if p.status == "played"]
        plays = tuple(OpponentPlay(p.time, p.card, p.tile, self._cost(p.card)) for p in played)
        sequence = [p.card for p in played if p.card is not None]
        deck = tuple(dict.fromkeys(sequence))[: self._settings.deck_size]
        queue_size = self._settings.deck_size - self._settings.hand_size
        waiting = list(dict.fromkeys(reversed(sequence)))[:queue_size]
        known_hand = [card for card in deck if card not in waiting][: self._settings.hand_size]
        hand = tuple(known_hand) + (None,) * (self._settings.hand_size - len(known_hand))
        next_card = waiting[-1] if len(waiting) == queue_size else None
        troops = tuple((track_id, t.troop) for track_id, t in self._tracks.items() if t.troop is not None)
        return OpponentState(
            elixir=round(self._elixir, 1), plays=plays, deck=deck, hand=hand, next_card=next_card, troops=troops
        )
