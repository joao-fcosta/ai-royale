from __future__ import annotations

import ctypes
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.capture.window_capture import CaptureConfig, WindowCapture, exclude_from_capture
from src.config import VisionConfig
from src.vision.layout import PixelRect, ResolvedLayout
from src.vision.state_extractor import CardNamer, ElixirReader, HandCard, HandReader

logger = logging.getLogger(__name__)

GREEN = (90, 220, 90)
MAGENTA = (214, 64, 214)
YELLOW = (60, 210, 255)
CYAN = (255, 220, 60)
RED = (80, 80, 255)
WHITE = (245, 245, 245)
RIVER_TINT = (255, 160, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HELP_TEXT = "r: recapturar  l: ao vivo  s: salvar  q/Esc: sair  |  arraste: imprime ROI"
NO_WINDOW_SIZE = (540, 960)


class FrameSource(Protocol):
    def read(self) -> np.ndarray | None: ...
    def reconfigure(self, config: CaptureConfig) -> None: ...
    def close(self) -> None: ...


class WindowFrameSource:
    def __init__(self, config: CaptureConfig) -> None:
        self._capture = WindowCapture(config)

    def read(self) -> np.ndarray | None:
        captured = self._capture.read()
        return captured[1] if captured else None

    def reconfigure(self, config: CaptureConfig) -> None:
        self._capture.reconfigure(config)

    def close(self) -> None:
        self._capture.close()


class ImageFrameSource:
    def __init__(self, path: Path) -> None:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Nao foi possivel abrir a imagem: {path}")
        self._image = image

    def read(self) -> np.ndarray | None:
        return self._image.copy()

    def reconfigure(self, config: CaptureConfig) -> None:
        pass

    def close(self) -> None:
        pass


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Falha ao codificar {path}")
    encoded.tofile(str(path))


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], color=WHITE, scale: float = 0.45) -> None:
    cv2.putText(image, text, origin, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, FONT, scale, color, 1, cv2.LINE_AA)


def draw_rect(image: np.ndarray, rect: PixelRect, color, thickness: int = 1) -> None:
    cv2.rectangle(image, (rect.x0, rect.y0), (rect.x1 - 1, rect.y1 - 1), color, thickness)


@dataclass
class _Readings:
    in_battle: bool
    elixir: float | None
    elixir_fraction: float
    hand: tuple[HandCard, ...]
    next_card: str | None


class CalibrationSession:
    """Interactive viewer that draws the configured ROIs over a capture and reloads rois.json on save."""

    WINDOW_NAME = "CR Overlay - Calibracao"

    def __init__(
        self,
        source: FrameSource,
        config_path: Path,
        config_loader: Callable[[Path], VisionConfig],
        output_dir: Path,
        live: bool,
        card_namer: CardNamer | None = None,
    ) -> None:
        self._source = source
        self._card_namer = card_namer
        self._config_path = config_path
        self._config_loader = config_loader
        self._output_dir = output_dir
        self._live = live
        self._config_mtime = 0.0
        self._config: VisionConfig | None = None
        self._config_error: str | None = None
        self._frame: np.ndarray | None = None
        self._scale = 1.0
        self._cursor: tuple[int, int] | None = None
        self._drag_start: tuple[int, int] | None = None
        self._last_roi: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._max_display = self._max_display_size()

    @staticmethod
    def _max_display_size() -> tuple[int, int]:
        user32 = ctypes.windll.user32
        return int(user32.GetSystemMetrics(0) * 0.9), int(user32.GetSystemMetrics(1) * 0.85)

    def run(self) -> None:
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        hwnd = ctypes.windll.user32.FindWindowW(None, self.WINDOW_NAME)
        if not hwnd or not exclude_from_capture(hwnd):
            logger.warning("Nao foi possivel excluir a janela de calibracao da captura; mantenha-a fora do emulador.")
        self._reload_config_if_changed()
        self._frame = self._source.read()
        try:
            while True:
                self._reload_config_if_changed()
                if self._live:
                    self._frame = self._source.read()
                canvas = self._render()
                cv2.imshow(self.WINDOW_NAME, canvas)
                key = cv2.waitKey(80) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("r"):
                    self._frame = self._source.read()
                elif key == ord("l"):
                    self._live = not self._live
                    logger.info("Modo ao vivo %s", "ligado" if self._live else "desligado")
                elif key == ord("s"):
                    self._save(canvas)
        finally:
            cv2.destroyAllWindows()
            self._source.close()

    def _reload_config_if_changed(self) -> None:
        try:
            mtime = self._config_path.stat().st_mtime
        except OSError as error:
            self._config_error = str(error)
            return
        if mtime == self._config_mtime:
            return
        self._config_mtime = mtime
        try:
            config = self._config_loader(self._config_path)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            self._config_error = f"rois.json invalido: {error}"
            logger.error(self._config_error)
            return
        self._config, self._config_error = config, None
        self._source.reconfigure(config.capture)
        logger.info("rois.json carregado")

    def _render(self) -> np.ndarray:
        frame = self._frame
        if frame is None:
            canvas = np.zeros((*NO_WINDOW_SIZE[::-1], 3), dtype=np.uint8)
            put_text(canvas, "Janela do emulador nao encontrada", (20, 60), RED, 0.6)
            put_text(canvas, "Abra o MSI App Player e pressione 'r'", (20, 90))
            self._scale = 1.0
            return canvas

        height, width = frame.shape[:2]
        max_w, max_h = self._max_display
        self._scale = min(1.0, max_w / width, max_h / height)
        size = (round(width * self._scale), round(height * self._scale))
        canvas = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if self._scale < 1.0 else frame.copy()

        if self._config is not None:
            readings = self._measure(frame, self._config)
            self._draw_layout(canvas, self._config.layout.resolve(*size), readings)
        self._draw_hud(canvas, width, height)
        return canvas

    def _measure(self, frame: np.ndarray, config: VisionConfig) -> _Readings:
        full = config.layout.resolve(frame.shape[1], frame.shape[0])
        elixir_reader = ElixirReader(config.elixir)
        hand_reader = HandReader(config.cards, self._card_namer)
        elixir_roi = full.elixir_bar.crop(frame)
        return _Readings(
            in_battle=elixir_reader.is_bar_visible(elixir_roi),
            elixir=elixir_reader.read(elixir_roi),
            elixir_fraction=elixir_reader.fill_fraction(elixir_roi) or 0.0,
            hand=hand_reader.read(frame, full.cards),
            next_card=hand_reader.name_of(frame, full.next_card) if full.next_card else None,
        )

    @staticmethod
    def _draw_layout(canvas: np.ndarray, layout: ResolvedLayout, readings: _Readings) -> None:
        grid = layout.grid
        arena = layout.arena
        tinted = canvas.copy()
        river_top = round(arena.y0 + (grid.rows // 2 - 1) * grid.tile_height)
        river_bottom = round(arena.y0 + (grid.rows // 2 + 1) * grid.tile_height)
        cv2.rectangle(tinted, (arena.x0, river_top), (arena.x1, river_bottom), RIVER_TINT, -1)
        for col in range(1, grid.cols):
            x = round(arena.x0 + col * grid.tile_width)
            cv2.line(tinted, (x, arena.y0), (x, arena.y1), WHITE, 1)
        for row in range(1, grid.rows):
            y = round(arena.y0 + row * grid.tile_height)
            cv2.line(tinted, (arena.x0, y), (arena.x1, y), WHITE, 1)
        cv2.addWeighted(tinted, 0.25, canvas, 0.75, 0, dst=canvas)
        draw_rect(canvas, arena, GREEN, 2)
        battle = "em batalha" if readings.in_battle else "FORA de batalha"
        put_text(canvas, f"arena {grid.cols}x{grid.rows}  {battle}", (arena.x0 + 4, arena.y0 + 16), GREEN)

        bar = layout.elixir_bar
        draw_rect(canvas, bar, MAGENTA, 2)
        fill_x = bar.x0 + round(bar.width * readings.elixir_fraction)
        cv2.line(canvas, (bar.x0, bar.y1 + 3), (fill_x, bar.y1 + 3), WHITE, 2)
        elixir_text = "--" if readings.elixir is None else f"{readings.elixir:.1f}"
        put_text(canvas, f"elixir {elixir_text}", (max(2, bar.x0 - 82), bar.y1), WHITE)

        for card, slot in zip(readings.hand, layout.cards, strict=True):
            draw_rect(canvas, slot, YELLOW if card.affordable else RED, 2)
            label = (card.name or "?") if card.present else "vazio"
            put_text(canvas, f"c{card.index + 1} S{card.saturation:.0f}", (slot.x0 + 3, slot.y0 + 14), WHITE)
            put_text(canvas, label[:12], (slot.x0 + 3, slot.y0 + 30), WHITE)

        if layout.next_card is not None:
            draw_rect(canvas, layout.next_card, CYAN, 1)
            put_text(
                canvas, f"next {readings.next_card or ''}", (layout.next_card.x0 + 2, layout.next_card.y0 - 4), CYAN
            )

    def _draw_hud(self, canvas: np.ndarray, width: int, height: int) -> None:
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 22), (0, 0, 0), -1)
        put_text(canvas, HELP_TEXT, (6, 15), WHITE, 0.4)
        lines = [f"captura {width}x{height}  {'AO VIVO' if self._live else 'congelado'}"]
        if self._cursor is not None:
            nx, ny = self._normalized(self._cursor)
            lines.append(f"x={nx:.3f} y={ny:.3f}{self._tile_text(nx, ny)}")
        if self._config_error:
            lines.append(self._config_error[:80])
        for offset, line in enumerate(lines):
            put_text(canvas, line, (6, 40 + offset * 18), RED if line == self._config_error else WHITE)

        start = self._drag_start
        end = self._cursor if start is not None else None
        rect = (start, end) if start is not None and end is not None else self._last_roi
        if rect is not None:
            cv2.rectangle(canvas, rect[0], rect[1], WHITE, 1, cv2.LINE_AA)

    def _tile_text(self, nx: float, ny: float) -> str:
        if self._config is None or self._frame is None:
            return ""
        height, width = self._frame.shape[:2]
        grid = self._config.layout.resolve(width, height).grid
        px, py = nx * width, ny * height
        if not grid.contains(px, py):
            return ""
        return f"  tile={grid.tile_at(px, py)}"

    def _normalized(self, point: tuple[int, int]) -> tuple[float, float]:
        if self._frame is None:
            return 0.0, 0.0
        height, width = self._frame.shape[:2]
        x, y = point
        return min(max(x / self._scale / width, 0.0), 1.0), min(max(y / self._scale / height, 0.0), 1.0)

    def _on_mouse(self, event: int, x: int, y: int, *_: object) -> None:
        self._cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag_start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self._drag_start is not None:
            start, self._drag_start = self._drag_start, None
            if abs(x - start[0]) > 3 and abs(y - start[1]) > 3:
                self._last_roi = (start, (x, y))
                self._print_roi(start, (x, y))

    def _print_roi(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        (ax, ay), (bx, by) = self._normalized(a), self._normalized(b)
        roi = {
            "x": round(min(ax, bx), 4),
            "y": round(min(ay, by), 4),
            "w": round(abs(bx - ax), 4),
            "h": round(abs(by - ay), 4),
        }
        print(json.dumps(roi), flush=True)

    def _save(self, canvas: np.ndarray) -> None:
        if self._frame is None:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        raw_path = self._output_dir / f"raw_{stamp}.png"
        annotated_path = self._output_dir / f"calibration_{stamp}.png"
        write_image(raw_path, self._frame)
        write_image(annotated_path, canvas)
        logger.info("Salvo: %s e %s", raw_path, annotated_path)
