from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Signal
from PySide6.QtWidgets import QApplication

from src.capture.window_capture import CaptureConfig, WindowCapture, enable_dpi_awareness
from src.config import CAPTURES_DIR, DEFAULT_ROIS_PATH, DEFAULT_RULES_PATH, VisionConfig
from src.decision.engine import DecisionEngine, EngineConfig
from src.overlay.hotkeys import VK_F8, VK_F9, VK_F10, GlobalHotkeys
from src.overlay.overlay_window import OverlayFrame, OverlayWindow
from src.vision.calibration import CalibrationSession, ImageFrameSource, WindowFrameSource
from src.vision.state_extractor import (
    ElixirReader,
    HandReader,
    MockTroopDetector,
    StateExtractor,
    TroopDetector,
    YoloTroopDetector,
)

logger = logging.getLogger("cr_overlay")

WINDOW_RETRY_SECONDS = 0.5
ERROR_BACKOFF_SECONDS = 0.5


class FpsMeter:
    def __init__(self, smoothing: float = 0.1) -> None:
        self._smoothing = smoothing
        self._last: float | None = None
        self.value = 0.0

    def tick(self) -> None:
        now = time.perf_counter()
        if self._last is not None and now > self._last:
            instant = 1.0 / (now - self._last)
            self.value = instant if self.value == 0 else self.value + self._smoothing * (instant - self.value)
        self._last = now

    def reset(self) -> None:
        self._last = None
        self.value = 0.0


class AnalysisWorker(QThread):
    """Capture -> vision -> decision loop. Results cross to the GUI thread through a queued signal."""

    frame_ready = Signal(object)

    def __init__(
        self, capture_config: CaptureConfig, extractor: StateExtractor, engine: DecisionEngine, target_fps: float
    ) -> None:
        super().__init__()
        self._capture_config = capture_config
        self._extractor = extractor
        self._engine = engine
        self._period = 1.0 / max(target_fps, 1.0)

    def run(self) -> None:
        fps = FpsMeter()
        found: bool | None = None
        with WindowCapture(self._capture_config) as capture:
            while not self.isInterruptionRequested():
                started = time.perf_counter()
                try:
                    frame = self._process(capture, fps.value)
                except Exception:
                    logger.exception("Falha ao processar frame")
                    time.sleep(ERROR_BACKOFF_SECONDS)
                    continue
                self.frame_ready.emit(frame)
                if frame is None:
                    if found is not False:
                        logger.info("Aguardando janela do emulador...")
                    found = False
                    fps.reset()
                    time.sleep(WINDOW_RETRY_SECONDS)
                    continue
                if not found:
                    rect = frame.window.rect
                    logger.info(
                        "Janela encontrada: '%s' area do jogo %dx%d", frame.window.title, rect.width, rect.height
                    )
                    found = True
                fps.tick()
                remaining = self._period - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)

    def _process(self, capture: WindowCapture, fps: float) -> OverlayFrame | None:
        captured = capture.read()
        if captured is None:
            return None
        window, image = captured
        state = self._extractor.extract(image)
        return OverlayFrame(window=window, state=state, suggestion=self._engine.decide(state), fps=fps)

    def stop(self) -> None:
        self.requestInterruption()
        self.wait(3000)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay visual de sugestoes para Clash Royale no MSI App Player")
    parser.add_argument("--calibrate", action="store_true", help="abre o visualizador de ROIs em vez do overlay")
    parser.add_argument("--image", type=Path, help="(calibracao) usa um print salvo em vez da janela")
    parser.add_argument("--rois", type=Path, default=DEFAULT_ROIS_PATH)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--window-title", action="append", default=[], help="substring do titulo da janela (repetivel)")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--debug", action="store_true", help="inicia com contorno da arena, grade e ROIs visiveis")
    parser.add_argument("--detector", choices=("mock", "none", "yolo"), default="mock")
    parser.add_argument("--weights", type=Path, help="pesos .pt para --detector yolo")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--always-visible", action="store_true", help="mostra o overlay mesmo sem o emulador em foco")
    parser.add_argument("--capturable", action="store_true", help="nao exclui o overlay de capturas de tela")
    return parser.parse_args(argv)


def build_detector(args: argparse.Namespace) -> TroopDetector | None:
    if args.detector == "mock":
        return MockTroopDetector()
    if args.detector == "yolo":
        if args.weights is None:
            raise SystemExit("--detector yolo requer --weights caminho/para/modelo.pt")
        return YoloTroopDetector(args.weights, confidence=args.confidence)
    return None


def build_extractor(vision: VisionConfig, detector: TroopDetector | None) -> StateExtractor:
    return StateExtractor(
        layout=vision.layout,
        elixir_reader=ElixirReader(vision.elixir),
        hand_reader=HandReader(vision.cards),
        detector=detector,
        smoothing_window=vision.elixir.smoothing_window,
    )


def run_calibration(args: argparse.Namespace, title_patterns: tuple[str, ...]) -> int:
    enable_dpi_awareness()
    vision = VisionConfig.load(args.rois, title_patterns)
    source = ImageFrameSource(args.image) if args.image else WindowFrameSource(vision.capture)
    CalibrationSession(
        source=source,
        config_path=args.rois,
        config_loader=lambda path: VisionConfig.load(path, title_patterns),
        output_dir=CAPTURES_DIR,
        live=args.image is None,
    ).run()
    return 0


def run_overlay(args: argparse.Namespace, title_patterns: tuple[str, ...]) -> int:
    vision = VisionConfig.load(args.rois, title_patterns)
    engine = DecisionEngine(EngineConfig.load(args.rules), vision.layout.grid_cols, vision.layout.grid_rows)
    extractor = build_extractor(vision, build_detector(args))

    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    app = QApplication(sys.argv)
    overlay = OverlayWindow(
        debug=args.debug, always_visible=args.always_visible, exclude_from_capture=not args.capturable
    )
    worker = AnalysisWorker(vision.capture, extractor, engine, args.fps)
    worker.frame_ready.connect(overlay.show_frame)
    app.aboutToQuit.connect(worker.stop)
    hotkeys = GlobalHotkeys({VK_F8: overlay.toggle_debug, VK_F9: overlay.toggle_hidden, VK_F10: app.quit}, parent=app)

    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal_pump = QTimer(app)
    signal_pump.timeout.connect(lambda: None)
    signal_pump.start(200)

    logger.info("Overlay iniciado. Procurando janela: %s", ", ".join(vision.capture.title_patterns))
    logger.info("F8 debug | F9 ocultar | F10 sair")
    worker.start()
    exit_code = app.exec()
    hotkeys.deleteLater()
    return exit_code


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(sys.argv[1:] if argv is None else argv)
    title_patterns = tuple(args.window_title)
    if args.calibrate:
        return run_calibration(args, title_patterns)
    return run_overlay(args, title_patterns)


if __name__ == "__main__":
    sys.exit(main())
