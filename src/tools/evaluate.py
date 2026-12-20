"""Replays recorded battles through the vision pipeline and the decision engine, and compares the engine's
suggestions with the plays the player actually made.

    python -m src.tools.evaluate captures/session_XXXX [captures/session_YYYY ...] [--csv plays.csv]

A play is inferred when a hand slot that showed the same known card for a few frames turns empty or shows
another card. Its location is the elixir-cost drop ("-3") the game draws where the card was deployed.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from src.capture.recorder import TIMESTAMPS_FILE
from src.config import DEFAULT_ROIS_PATH, DEFAULT_RULES_PATH, VisionConfig
from src.decision.engine import DecisionEngine, EngineConfig, Mode, Suggestion
from src.main import build_extractor
from src.vision.badge_detector import BadgeTroopDetector
from src.vision.deploy_markers import find_deploy_markers
from src.vision.state_extractor import GameState, Side, StateExtractor

logger = logging.getLogger("evaluate")

EMPTY = "<vazio>"
FULL_ELIXIR = 9.95


@dataclass(frozen=True)
class Frame:
    time: float
    state: GameState
    suggestion: Suggestion | None
    markers: tuple[tuple[int, int], ...] = ()

    def card_name(self, slot: int) -> str | None:
        return next((card.name for card in self.state.hand if card.index == slot), None)


@dataclass
class Play:
    time: float
    slot: int
    card: str
    elixir_before: float | None
    elixir_after: float | None
    under_threat: bool
    threat_tile: tuple[int, int] | None = None
    suggestion: Suggestion | None = None
    suggested_card: str | None = None
    tile: tuple[int, int] | None = None

    @property
    def tile_error(self) -> float | None:
        if self.tile is None or self.suggestion is None or self.suggested_card != self.card:
            return None
        return math.dist(self.tile, self.suggestion.tile)


@dataclass
class ThreatEpisode:
    start: float
    end: float
    engine_reaction: float | None = None
    player_reaction: float | None = None


@dataclass
class Report:
    duration: float
    plays: list[Play]
    threats: list[ThreatEpisode]
    full_elixir_seconds: float
    ignored_suggestions: int
    suggestion_episodes: int
    card_costs: dict[str, int] = field(default_factory=dict)


class PlayDetector:
    """Detects cards leaving the hand: in Clash Royale the next card takes the slot of the one just played."""

    def __init__(self, stable_frames: int = 2) -> None:
        self._stable_frames = stable_frames
        self._slots: dict[int, tuple[str, int]] = {}

    def reset(self) -> None:
        self._slots.clear()

    def feed(self, state: GameState) -> list[tuple[int, str]]:
        plays = []
        for card in state.hand:
            current = card.name if card.present else EMPTY
            if current is None:
                continue
            previous, seen = self._slots.get(card.index, (None, 0))
            if current == previous:
                self._slots[card.index] = (previous, seen + 1)
                continue
            if previous not in (None, EMPTY) and seen >= self._stable_frames:
                plays.append((card.index, previous))
            self._slots[card.index] = (current, 1)
        return plays


def _enemy_rows(state: GameState) -> list[int]:
    return [troop.tile[1] for troop in state.troops if troop.side is Side.ENEMY and troop.tile is not None]


def _last_suggestion(frames: Sequence[Frame], until: int, window: float) -> tuple[Suggestion | None, str | None]:
    limit = frames[until].time - window
    for frame in reversed(frames[:until]):
        if frame.time < limit:
            break
        if frame.suggestion is not None:
            return frame.suggestion, frame.card_name(frame.suggestion.card_index)
    return None, None


def _locate_plays(frames: Sequence[Frame], plays: list[Play], before: float, after: float) -> None:
    """Gives each play the tile of the elixir-cost drop shown where it was deployed. A drop stays on screen for
    about a second, so markers close in time and space are the same deployment."""
    used: list[tuple[float, tuple[int, int]]] = []
    for play in plays:
        candidates = [
            (abs(frame.time - play.time), frame.time, tile)
            for frame in frames
            if play.time - before <= frame.time <= play.time + after
            for tile in frame.markers
        ]
        for _, moment, tile in sorted(candidates):
            if any(abs(moment - t) <= 1.5 and math.dist(tile, u) <= 1.5 for t, u in used):
                continue
            play.tile = tile
            used.append((moment, tile))
            break


def _threat_episodes(frames: Sequence[Frame], plays: Sequence[Play], threat_row: int) -> list[ThreatEpisode]:
    episodes: list[ThreatEpisode] = []
    current: ThreatEpisode | None = None
    for frame in frames:
        threatened = any(row >= threat_row for row in _enemy_rows(frame.state))
        if threatened and current is None:
            current = ThreatEpisode(frame.time, frame.time)
            episodes.append(current)
        if current is None:
            continue
        if threatened:
            current.end = frame.time
        else:
            current = None
            continue
        suggestion = frame.suggestion
        if current.engine_reaction is None and suggestion is not None and suggestion.mode is Mode.DEFEND:
            current.engine_reaction = frame.time - current.start
    for episode in episodes:
        reaction = next((p.time - episode.start for p in plays if episode.start <= p.time <= episode.end + 1.0), None)
        episode.player_reaction = reaction
    return episodes


def _suggestion_episodes(frames: Sequence[Frame], plays: Sequence[Play], grace: float) -> tuple[int, int]:
    episodes: list[tuple[float, float]] = []
    key, start, end = None, 0.0, 0.0
    for frame in frames:
        suggestion = frame.suggestion
        current = (suggestion.mode, frame.card_name(suggestion.card_index)) if suggestion else None
        if current != key:
            if key is not None:
                episodes.append((start, end))
            key, start = current, frame.time
        end = frame.time
    if key is not None:
        episodes.append((start, end))
    ignored = sum(1 for s, e in episodes if not any(s <= play.time <= e + grace for play in plays))
    return ignored, len(episodes)


def analyze(frames: Sequence[Frame], config: EngineConfig, suggestion_window: float = 1.5) -> Report:
    detector = PlayDetector()
    plays: list[Play] = []
    full_seconds = 0.0
    for index, frame in enumerate(frames):
        previous = frames[index - 1] if index else None
        if previous is not None and previous.state.elixir is not None and previous.state.elixir >= FULL_ELIXIR:
            full_seconds += frame.time - previous.time
        threat = any(row >= config.defense.threat_row for row in _enemy_rows(frame.state))
        enemies = [t.tile for t in frame.state.troops if t.side is Side.ENEMY and t.tile is not None]
        closest = max(enemies, key=lambda tile: tile[1]) if enemies else None
        for slot, card in detector.feed(frame.state):
            suggestion, suggested_card = _last_suggestion(frames, index, suggestion_window)
            after = [
                f.state.elixir for f in frames[index:] if f.time <= frame.time + 1.0 and f.state.elixir is not None
            ]
            plays.append(
                Play(
                    time=frame.time,
                    slot=slot,
                    card=card,
                    elixir_before=previous.state.elixir if previous else None,
                    elixir_after=min(after) if after else None,
                    under_threat=threat,
                    threat_tile=closest,
                    suggestion=suggestion,
                    suggested_card=suggested_card,
                )
            )
    _locate_plays(frames, plays, before=0.6, after=1.5)
    ignored, total = _suggestion_episodes(frames, plays, grace=1.0)
    return Report(
        duration=frames[-1].time - frames[0].time if frames else 0.0,
        plays=plays,
        threats=_threat_episodes(frames, plays, config.defense.threat_row),
        full_elixir_seconds=full_seconds,
        ignored_suggestions=ignored,
        suggestion_episodes=total,
        card_costs=config.card_costs,
    )


def _timestamps(session: Path, frames: list[Path], interval: float) -> list[float]:
    log = session / TIMESTAMPS_FILE
    if log.is_file():
        stamps = dict(line.split(",") for line in log.read_text(encoding="utf-8").splitlines() if line)
        if all(path.name in stamps for path in frames):
            first = float(stamps[frames[0].name])
            return [float(stamps[path.name]) - first for path in frames]
    return [index * interval for index in range(len(frames))]


def replay(
    session: Path,
    vision: VisionConfig,
    config: EngineConfig,
    interval: float,
    rules_path: Path = DEFAULT_RULES_PATH,
    max_gap: float = 5.0,
) -> list[Frame]:
    paths = sorted(session.glob("frame_*.png"))
    times = _timestamps(session, paths, interval)
    now = [0.0]

    def fresh_pipeline() -> tuple[StateExtractor, DecisionEngine]:
        extractor = build_extractor(
            vision,
            BadgeTroopDetector(vision.troops),
            rules_path,
            clock=lambda: now[0],
            battle_debounce_frames=1,
            smoothing_window=1,
        )
        return extractor, DecisionEngine(config, vision.layout.grid_cols, vision.layout.grid_rows)

    extractor, engine = fresh_pipeline()
    frames = []
    for path, moment in zip(paths, times, strict=True):
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Ignorando imagem ilegivel: %s", path)
            continue
        if moment - now[0] > max_gap:
            extractor, engine = fresh_pipeline()
        now[0] = moment
        state = extractor.extract(image)
        if state.in_battle:
            grid = state.layout.grid
            markers = tuple(grid.tile_at(*center) for center in find_deploy_markers(image, grid, vision.elixir))
            frames.append(Frame(moment, state, engine.decide(state), markers))
    return _without_static_markers(frames)


def _without_static_markers(frames: list[Frame], max_seconds: float = 2.5, max_gap_frames: int = 1) -> list[Frame]:
    """A deployment drop fades in about a second; a marker that stays on the same tile longer is a UI element
    (like the hero ability button showing its cost)."""
    static: dict[int, set[tuple[int, int]]] = {}
    runs: dict[tuple[int, int], tuple[int, int]] = {}
    for index, frame in enumerate(frames):
        current = set(frame.markers)
        for tile, (start, last) in list(runs.items()):
            if tile not in current and index - last > max_gap_frames:
                _mark_static_run(frames, start, last, tile, max_seconds, static)
                del runs[tile]
        for tile in current:
            runs[tile] = (runs.get(tile, (index, index))[0], index)
    for tile, (start, last) in runs.items():
        _mark_static_run(frames, start, last, tile, max_seconds, static)
    return [
        replace(frame, markers=tuple(t for t in frame.markers if t not in static.get(i, set())))
        for i, frame in enumerate(frames)
    ]


def _mark_static_run(
    frames: list[Frame], start: int, end: int, tile: tuple[int, int], max_seconds: float, static: dict
) -> None:
    if frames[end].time - frames[start].time > max_seconds:
        for index in range(start, end + 1):
            static.setdefault(index, set()).add(tile)


def _median(values: Iterable[float]) -> str:
    values = list(values)
    return f"{statistics.median(values):.1f}" if values else "-"


def _percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "0/0"


def format_report(name: str, report: Report) -> str:
    plays = report.plays
    with_suggestion = [p for p in plays if p.suggestion is not None]
    same_card = [p for p in with_suggestion if p.suggested_card == p.card]
    errors = [p.tile_error for p in plays if p.tile_error is not None]
    defenses = [t for t in report.threats if t.end > t.start]
    elixir_checked = [
        p for p in plays if p.card in report.card_costs and p.elixir_before is not None and p.elixir_after is not None
    ]
    elixir_ok = [p for p in elixir_checked if p.elixir_before - p.elixir_after >= report.card_costs[p.card] - 1.5]

    lines = [
        f"== {name}: {report.duration:.0f}s de batalha ==",
        f"Jogadas detectadas: {len(plays)} (elixir confere em {_percent(len(elixir_ok), len(elixir_checked))})",
        f"  sob ameaca: {sum(p.under_threat for p in plays)}"
        f"  |  com posicao inferida: {sum(p.tile is not None for p in plays)}",
        f"Motor tinha sugestao antes da jogada: {_percent(len(with_suggestion), len(plays))}",
        f"  mesma carta: {_percent(len(same_card), len(with_suggestion))}",
        f"  distancia mediana ao tile sugerido (mesma carta): {_median(errors)} tiles",
        f"Ameacas (inimigo no seu lado): {len(defenses)}",
        f"  reacao mediana do motor: {_median(t.engine_reaction for t in defenses if t.engine_reaction is not None)}s"
        f"  |  sua: {_median(t.player_reaction for t in defenses if t.player_reaction is not None)}s",
        f"  motor sem sugestao: {sum(t.engine_reaction is None for t in defenses)}"
        f"  |  voce sem jogar: {sum(t.player_reaction is None for t in defenses)}",
        f"Elixir cheio (desperdicado): {report.full_elixir_seconds:.1f}s",
        f"Sugestoes ignoradas: {_percent(report.ignored_suggestions, report.suggestion_episodes)}",
        "",
        "  tempo  carta                  elixir     posicao   sugestao do motor",
    ]
    for p in plays:
        elixir = f"{p.elixir_before or 0:4.1f}>{p.elixir_after or 0:4.1f}"
        suggested = f"{p.suggestion.mode.value} {p.suggested_card} {p.suggestion.tile}" if p.suggestion else "-"
        threat = "!" if p.under_threat else " "
        lines.append(f"{threat}{p.time:6.1f}s {p.card:22s} {elixir}  {p.tile!s:9s} {suggested}")
    return "\n".join(lines)


def format_opponent(frames: Sequence[Frame]) -> str:
    final = next((f.state.opponent for f in reversed(frames) if f.state.opponent is not None), None)
    if final is None:
        return "Oponente: sem dados"
    start = frames[0].time
    elixir_at: dict[float, float] = {}
    for frame in frames:
        opponent = frame.state.opponent
        if opponent is not None:
            for play in opponent.plays:
                elixir_at.setdefault(play.time, opponent.elixir)
    identified = sum(play.card is not None for play in final.plays)
    lines = [
        f"Oponente: {len(final.plays)} jogadas ({identified} identificadas)"
        f" | deck visto: {', '.join(final.deck) or '-'}",
        f"  mao prevista no fim: {', '.join(card or '?' for card in final.hand)} | proxima: {final.next_card or '?'}",
    ]
    for play in final.plays:
        lines.append(
            f"  {play.time - start:6.1f}s {play.card or '?':16s} tile={play.tile!s:9s} "
            f"custo={play.cost:.0f}  elixir dele ~{elixir_at.get(play.time, final.elixir):.1f}"
        )
    return "\n".join(lines)


def split_battles(frames: list[Frame], max_gap: float = 5.0) -> list[list[Frame]]:
    """A session folder can hold several battles; a long pause between frames starts a new one."""
    battles: list[list[Frame]] = []
    for frame in frames:
        if not battles or frame.time - battles[-1][-1].time > max_gap:
            battles.append([])
        battles[-1].append(frame)
    return [battle for battle in battles if len(battle) > 1]


def write_csv(path: Path, rows: Iterable[tuple[str, Play]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sessao", "tempo", "carta", "elixir_antes", "elixir_depois", "sob_ameaca",
                         "inimigo_mais_perto", "tile", "sugestao_modo", "sugestao_carta", "sugestao_tile",
                         "erro_tiles"])  # fmt: skip
        for session, p in rows:
            suggestion = p.suggestion
            writer.writerow([
                session, f"{p.time:.2f}", p.card, p.elixir_before, p.elixir_after, p.under_threat,
                p.threat_tile, p.tile, suggestion.mode.value if suggestion else "", p.suggested_card or "",
                suggestion.tile if suggestion else "", p.tile_error if p.tile_error is not None else "",
            ])  # fmt: skip


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--rois", type=Path, default=DEFAULT_ROIS_PATH)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--interval", type=float, default=0.5, help="segundos entre frames sem timestamps.csv")
    parser.add_argument("--csv", type=Path, help="salva as jogadas de todas as sessoes em CSV")
    args = parser.parse_args()

    vision = VisionConfig.load(args.rois)
    config = EngineConfig.load(args.rules)
    rows = []
    for session in args.sessions:
        if not session.is_dir():
            parser.error(f"pasta inexistente: {session}")
        frames = replay(session, vision, config, args.interval, args.rules)
        if not frames:
            print(f"== {session.name}: nenhum frame em batalha ==")
            continue
        for number, battle in enumerate(split_battles(frames), start=1):
            name = f"{session.name}#{number}"
            report = analyze(battle, config)
            print(format_report(name, report))
            print(format_opponent(battle), end="\n\n")
            rows += [(name, play) for play in report.plays]
    if args.csv:
        write_csv(args.csv, rows)
        print(f"CSV salvo em {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
