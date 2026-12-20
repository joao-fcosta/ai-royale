"""Builds the enemy troop library used by the troop classifier: one folder of crops per troop.

    python -m src.tools.troop_library collect captures/session_XXXX [...]   # group unknown troops
    python -m src.tools.troop_library check                                 # measure accuracy

collect tracks every enemy unit in the recorded battles, skips the ones the library already recognizes and
groups the rest by appearance into config/troops/_novos/grupo_NN/. Rename a group folder to the troop's
name (e.g. bats) and move it to config/troops/; groups of the same troop can be merged into one folder,
and a folder with mixed troops should be split or deleted. Each group has a _preview.jpg to look at.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.config import DEFAULT_ROIS_PATH, TROOPS_DIR, VisionConfig
from src.vision.badge_detector import BadgeTroopDetector
from src.vision.state_extractor import Side
from src.vision.tracker import TroopTracker
from src.vision.troop_classifier import UNLABELED_DIR, TroopClassifier, troop_crop, troop_features

logger = logging.getLogger("troop_library")

CROPS_PER_TRACK = 8
MIN_CROPS = 3
FILENAME = re.compile(r"(?P<session>.+)_t(?P<track>\d+)_(?P<index>\d+)\.png$")


@dataclass
class Track:
    session: str
    track_id: int
    crops: list[np.ndarray]

    @property
    def key(self) -> str:
        return f"{self.session}_t{self.track_id}"

    def sample(self, count: int = CROPS_PER_TRACK) -> list[np.ndarray]:
        indexes = np.linspace(0, len(self.crops) - 1, min(count, len(self.crops))).round().astype(int)
        return [self.crops[i] for i in sorted(set(indexes))]


def collect_tracks(session: Path, vision: VisionConfig, interval: float = 0.5) -> list[Track]:
    detector = BadgeTroopDetector(vision.troops)
    tracker = TroopTracker(vision.tracking)
    crops: dict[int, list[np.ndarray]] = defaultdict(list)
    for index, path in enumerate(sorted(session.glob("frame_*.png"))):
        frame = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        grid = vision.layout.resolve(frame.shape[1], frame.shape[0]).grid
        for detection in tracker.update(detector.detect(frame, grid), index * interval, grid):
            if detection.side is Side.ENEMY and detection.track_id is not None:
                crop = troop_crop(frame, detection, grid)
                if crop is not None:
                    crops[detection.track_id].append(crop)
    return [Track(session.name, track_id, items) for track_id, items in crops.items() if len(items) >= MIN_CROPS]


def cluster_tracks(tracks: list[Track], threshold: float) -> list[list[Track]]:
    """Average-linkage agglomerative clustering on each track's mean feature (cosine distance)."""
    if not tracks:
        return []
    means = np.array([np.mean([troop_features(c) for c in t.sample()], axis=0) for t in tracks])
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    distance = 1.0 - means @ means.T
    groups = [[i] for i in range(len(tracks))]
    while len(groups) > 1:
        best = min(
            (
                (float(distance[np.ix_(a, b)].mean()), i, j)
                for i, a in enumerate(groups)
                for j, b in enumerate(groups)
                if i < j
            ),
        )
        if best[0] > threshold:
            break
        _, i, j = best
        groups[i] += groups.pop(j)
    groups.sort(key=len, reverse=True)
    return [[tracks[i] for i in group] for group in groups]


def _preview(tracks: list[Track], columns: int = 8) -> np.ndarray:
    tiles = [track.crops[len(track.crops) // 2] for track in tracks[: columns * 4]]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    rows = [np.concatenate(tiles[i : i + columns], axis=1) for i in range(0, len(tiles), columns)]
    return cv2.resize(np.concatenate(rows, axis=0), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def _write(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Falha ao codificar {path}")
    encoded.tofile(str(path))


def write_groups(groups: list[list[Track]], library: Path) -> Path:
    out = library / UNLABELED_DIR
    if out.exists():
        shutil.rmtree(out)
    for number, group in enumerate(groups, start=1):
        folder = out / f"grupo_{number:02d}"
        folder.mkdir(parents=True)
        for track in group:
            for index, crop in enumerate(track.sample()):
                _write(folder / f"{track.key}_{index}.png", crop)
        _write(folder / "_preview.jpg", _preview(group))
    return out


def collect(sessions: list[Path], library: Path, vision: VisionConfig, threshold: float) -> None:
    classifier = TroopClassifier.load(library)
    unknown, known = [], defaultdict(int)
    for session in sessions:
        for track in collect_tracks(session, vision):
            match = classifier.classify_track(track.sample())
            if match.name is not None and match.score >= 0.6:
                known[match.name] += 1
            else:
                unknown.append(track)
    if known:
        print("Ja reconhecidas:", ", ".join(f"{name} ({count})" for name, count in sorted(known.items())))
    groups = cluster_tracks(unknown, threshold)
    out = write_groups(groups, library)
    print(f"{len(unknown)} trilhas novas em {len(groups)} grupos: {out}")
    print("Renomeie cada grupo_NN com o nome da tropa e mova para", library)


def check(library: Path) -> None:
    """Leave-one-session-out accuracy: each recorded session is classified using only the other sessions."""
    examples: dict[tuple[str, str], list[tuple[str, np.ndarray]]] = defaultdict(list)
    for folder in sorted(p for p in library.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for path in folder.glob("*.png"):
            match = FILENAME.match(path.name)
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if match and image is not None:
                examples[(match["session"], match["track"])].append((folder.name, troop_features(image)))
    sessions = sorted({session for session, _ in examples})
    if len(sessions) < 2:
        print("Preciso de exemplos de pelo menos 2 sessoes para medir a precisao.")
        return
    correct, confusion = defaultdict(lambda: [0, 0]), defaultdict(int)
    for held_out in sessions:
        train = [(name, f) for (session, _), items in examples.items() if session != held_out for name, f in items]
        classifier = TroopClassifier([name for name, _ in train], np.array([f for _, f in train]))
        for (session, _), items in examples.items():
            if session != held_out:
                continue
            truth = items[0][0]
            votes = defaultdict(int)
            for _, features in items:
                votes[classifier.classify_features(features).name] += 1
            predicted = max(votes, key=votes.get)
            correct[truth][0] += predicted == truth
            correct[truth][1] += 1
            if predicted != truth:
                confusion[(truth, predicted)] += 1
    hits = sum(c for c, _ in correct.values())
    total = sum(n for _, n in correct.values())
    print(f"Precisao por trilha (deixando uma sessao de fora): {hits}/{total} ({100 * hits / total:.0f}%)")
    for name, (c, n) in sorted(correct.items()):
        print(f"  {name:20s} {c}/{n}")
    for (truth, predicted), count in sorted(confusion.items(), key=lambda item: -item[1]):
        print(f"  confundiu {truth} com {predicted}: {count}x")


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect", help="agrupa tropas inimigas ainda desconhecidas")
    collect_parser.add_argument("sessions", nargs="+", type=Path)
    collect_parser.add_argument("--threshold", type=float, default=0.12, help="distancia maxima para juntar grupos")
    commands.add_parser("check", help="mede a precisao da biblioteca")
    parser.add_argument("--library", type=Path, default=TROOPS_DIR)
    parser.add_argument("--rois", type=Path, default=DEFAULT_ROIS_PATH)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.sessions, args.library, VisionConfig.load(args.rois), args.threshold)
    else:
        check(args.library)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
