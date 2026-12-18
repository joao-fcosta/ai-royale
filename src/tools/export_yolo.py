"""Exports recorded frames as a YOLO dataset of arena crops, pre-labeled by the badge detector.

    python -m src.tools.export_yolo captures/session_XXXX [captures/session_YYYY ...] --out datasets/cr

The labels are a starting point: review and fix them in a labeling tool (Label Studio, CVAT, Roboflow)
before training, especially to add per-troop classes.
"""

from __future__ import annotations

import argparse
import logging
import zlib
from pathlib import Path

import cv2
import numpy as np

from src.config import DEFAULT_ROIS_PATH, PROJECT_ROOT, VisionConfig
from src.vision.badge_detector import BadgeTroopDetector
from src.vision.layout import PixelRect
from src.vision.state_extractor import Detection, Side

logger = logging.getLogger("export_yolo")

CLASS_IDS = {Side.ALLY: 0, Side.ENEMY: 1}
CLASS_NAMES = {0: "ally_troop", 1: "enemy_troop"}


def is_validation(name: str, fraction: float) -> bool:
    return zlib.crc32(name.encode()) % 1000 < fraction * 1000


def yolo_line(detection: Detection, arena: PixelRect) -> str | None:
    class_id = CLASS_IDS.get(detection.side)
    if class_id is None:
        return None
    box = detection.box
    x0, y0 = max(box.x0, arena.x0), max(box.y0, arena.y0)
    x1, y1 = min(box.x1, arena.x1), min(box.y1, arena.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    cx = ((x0 + x1) / 2 - arena.x0) / arena.width
    cy = ((y0 + y1) / 2 - arena.y0) / arena.height
    return f"{class_id} {cx:.6f} {cy:.6f} {(x1 - x0) / arena.width:.6f} {(y1 - y0) / arena.height:.6f}"


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Falha ao codificar {path}")
    encoded.tofile(str(path))


def write_data_yaml(out: Path) -> None:
    names = "\n".join(f"  {class_id}: {name}" for class_id, name in CLASS_NAMES.items())
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n", encoding="utf-8"
    )


def export(sessions: list[Path], out: Path, vision: VisionConfig, val_fraction: float) -> dict[str, int]:
    detector = BadgeTroopDetector(vision.troops)
    totals = {"train": 0, "val": 0, "boxes": 0}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for session in sessions:
        for frame_path in sorted(session.glob("*.png")):
            frame = cv2.imdecode(np.fromfile(str(frame_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                logger.warning("Ignorando imagem ilegivel: %s", frame_path)
                continue
            grid = vision.layout.resolve(frame.shape[1], frame.shape[0]).grid
            lines = [line for d in detector.detect(frame, grid) if (line := yolo_line(d, grid.rect))]
            name = f"{session.name}_{frame_path.stem}"
            split = "val" if is_validation(name, val_fraction) else "train"
            write_image(out / "images" / split / f"{name}.png", grid.rect.crop(frame))
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            totals[split] += 1
            totals["boxes"] += len(lines)
    write_data_yaml(out)
    return totals


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", type=Path, help="pastas captures/session_*")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "datasets" / "cr_troops")
    parser.add_argument("--rois", type=Path, default=DEFAULT_ROIS_PATH)
    parser.add_argument("--val", type=float, default=0.2, help="fracao de validacao")
    args = parser.parse_args()
    missing = [session for session in args.sessions if not session.is_dir()]
    if missing:
        parser.error(f"pastas inexistentes: {', '.join(map(str, missing))}")
    totals = export(args.sessions, args.out, VisionConfig.load(args.rois), args.val)
    logger.info(
        "Dataset em %s: %d treino, %d validacao, %d caixas", args.out, totals["train"], totals["val"], totals["boxes"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
