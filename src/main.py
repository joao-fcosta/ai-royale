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

from src.capture.recorder import FrameRecorder
from src.capture.window_capture import CaptureConfig, WindowCapture, enable_dpi_awareness
from src.config import (
    CAPTURES_DIR,
    CARDS_DIR,
    DEFAULT_ROIS_PATH,
    DEFAULT_RULES_PATH,
    TROOPS_DIR,
    VisionConfig,
    load_json,
)
from src.decision.engine import DecisionEngine, EngineConfig
from src.overlay.hotkeys import VK_F8, VK_F9, VK_F10, GlobalHotkeys
from src.overlay.overlay_window import OverlayFrame, OverlayWindow
from src.vision.badge_detector import BadgeTroopDetector
from src.vision.calibration import CalibrationSession, ImageFrameSource, WindowFrameSource
from src.vision.card_classifier import CardClassifier, CardCollector
from src.vision.opponent import OpponentSettings, OpponentTracker
from src.vision.state_extractor import (
    ElixirReader,
    HandReader,
    MockTroopDetector,
    StateExtractor,
    TroopDetector,
    YoloTroopDetector,
)
from src.vision.towers import TowerMonitor
from src.vision.tracker import TroopTracker
from src.vision.troop_classifier import TroopClassifier

logger = logging.getLogger("cr_overlay")

WINDOW_RETRY_SECONDS = 0.5
ERROR_BACKOFF_SECONDS = 0.5
LEARN_INTERVAL_SECONDS = 0.2
DECK_SIZE = 8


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
        self,
        capture_config: CaptureConfig,
        extractor: StateExtractor,
        engine: DecisionEngine,
        target_fps: float,
        recorder: FrameRecorder | None = None,
    ) -> None:
        super().__init__()
        self._capture_config = capture_config
        self._extractor = extractor
        self._engine = engine
        self._period = 1.0 / max(target_fps, 1.0)
        self._recorder = recorder
        self._in_battle: bool | None = None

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
        self._track_battle(state.in_battle)
        if self._recorder is not None and state.in_battle:
            self._recorder.maybe_save(image, state.timestamp)
        return OverlayFrame(window=window, state=state, suggestion=self._engine.decide(state), fps=fps)

    def _track_battle(self, in_battle: bool) -> None:
        if in_battle == self._in_battle:
            return
        self._in_battle = in_battle
        logger.info("Batalha detectada" if in_battle else "Fora de batalha")
        if not in_battle and self._recorder is not None and self._recorder.count:
            logger.info("%d frames gravados em %s", self._recorder.count, self._recorder.directory)

    def stop(self) -> None:
        self.requestInterruption()
        self.wait(3000)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay visual de sugestoes para Clash Royale no MSI App Player")
    parser.add_argument("--calibrate", action="store_true", help="abre o visualizador de ROIs em vez do overlay")
    parser.add_argument("--learn-cards", action="store_true", help="salva um template de cada carta vista na mao")
    parser.add_argument("--record", action="store_true", help="grava frames das batalhas em captures/")
    parser.add_argument("--record-interval", type=float, default=1.0, help="segundos entre frames gravados")
    parser.add_argument("--image", type=Path, help="(calibracao) usa um print salvo em vez da janela")
    parser.add_argument("--rois", type=Path, default=DEFAULT_ROIS_PATH)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--window-title", action="append", default=[], help="substring do titulo da janela (repetivel)")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--debug", action="store_true", help="inicia com contorno da arena, grade e ROIs visiveis")
    parser.add_argument("--detector", choices=("badge", "mock", "none", "yolo"), default="badge")
    parser.add_argument("--weights", type=Path, help="pesos .pt para --detector yolo")
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--always-visible", action="store_true", help="mostra o overlay mesmo sem o emulador em foco")
    parser.add_argument("--capturable", action="store_true", help="nao exclui o overlay de capturas de tela")
    return parser.parse_args(argv)


def build_detector(args: argparse.Namespace, vision: VisionConfig) -> TroopDetector | None:
    if args.detector == "badge":
        return BadgeTroopDetector(vision.troops)
    if args.detector == "mock":
        return MockTroopDetector()
    if args.detector == "yolo":
        if args.weights is None:
            raise SystemExit("--detector yolo requer --weights caminho/para/modelo.pt")
        return YoloTroopDetector(args.weights, confidence=args.confidence)
    return None


def load_card_classifier() -> CardClassifier:
    classifier = CardClassifier.load(CARDS_DIR)
    if len(classifier):
        logger.info("%d cartas conhecidas: %s", len(classifier), ", ".join(classifier.names))
    else:
        logger.info("Nenhum template de carta em %s; rode --learn-cards para criar", CARDS_DIR)
    return classifier


def load_opponent_tracker(rules_path: Path) -> OpponentTracker:
    settings = OpponentSettings.from_dict(load_json(rules_path).get("opponent", {}))
    classifier = TroopClassifier.load(TROOPS_DIR)
    if len(classifier):
        logger.info("%d tropas inimigas conhecidas: %s", len(classifier.troops), ", ".join(classifier.troops))
    else:
        logger.info("Biblioteca de tropas vazia em %s; rode src.tools.troop_library collect", TROOPS_DIR)
    return OpponentTracker(settings, classifier)


def build_extractor(
    vision: VisionConfig, detector: TroopDetector | None, rules_path: Path = DEFAULT_RULES_PATH, **overrides
) -> StateExtractor:
    options = {
        "layout": vision.layout,
        "elixir_reader": ElixirReader(vision.elixir),
        "hand_reader": HandReader(vision.cards, load_card_classifier()),
        "detector": detector,
        "smoothing_window": vision.elixir.smoothing_window,
        "battle_exit_frames": 20,
        "tracker": TroopTracker(vision.tracking),
        "tower_monitor": TowerMonitor(vision.towers),
        "opponent_tracker": load_opponent_tracker(rules_path),
    }
    return StateExtractor(**(options | overrides))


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
        card_namer=load_card_classifier(),
    ).run()
    return 0


def run_learn_cards(args: argparse.Namespace, title_patterns: tuple[str, ...]) -> int:
    enable_dpi_awareness()
    vision = VisionConfig.load(args.rois, title_patterns)
    elixir_reader = ElixirReader(vision.elixir)
    hand_reader = HandReader(vision.cards)
    collector = CardCollector(CARDS_DIR, load_card_classifier(), vision.cards.min_match_score)
    learned: list[Path] = []
    logger.info("Jogue uma partida de treino e cicle o deck inteiro. Ctrl+C para parar.")
    try:
        with WindowCapture(vision.capture) as capture:
            while len(learned) < DECK_SIZE:
                time.sleep(LEARN_INTERVAL_SECONDS)
                captured = capture.read()
                if captured is None:
                    continue
                image = captured[1]
                layout = vision.layout.resolve(image.shape[1], image.shape[0])
                if not elixir_reader.is_bar_visible(layout.elixir_bar.crop(image)):
                    continue
                for card, slot in zip(hand_reader.read(image, layout.cards), layout.cards, strict=True):
                    if not card.affordable:
                        collector.reset(card.index)
                    elif (path := collector.offer(card.index, slot.crop(image))) is not None:
                        learned.append(path)
                        logger.info("Nova carta %d/%d salva: %s", len(learned), DECK_SIZE, path.name)
    except KeyboardInterrupt:
        pass
    if learned:
        logger.info("Renomeie os arquivos em %s com o nome de cada carta (ex.: hog_rider.png)", CARDS_DIR)
    return 0


def run_overlay(args: argparse.Namespace, title_patterns: tuple[str, ...]) -> int:
    vision = VisionConfig.load(args.rois, title_patterns)
    engine = DecisionEngine(EngineConfig.load(args.rules), vision.layout.grid_cols, vision.layout.grid_rows)
    extractor = build_extractor(vision, build_detector(args, vision), args.rules)

    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"
    app = QApplication(sys.argv)
    overlay = OverlayWindow(
        debug=args.debug, always_visible=args.always_visible, exclude_from_capture=not args.capturable
    )
    recorder = FrameRecorder(CAPTURES_DIR, args.record_interval) if args.record else None
    if recorder is not None:
        logger.info("Gravando batalhas em %s", recorder.directory)
    worker = AnalysisWorker(vision.capture, extractor, engine, args.fps, recorder)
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
    if recorder is not None:
        recorder.close()
    return exit_code


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(sys.argv[1:] if argv is None else argv)
    title_patterns = tuple(args.window_title)
    if args.calibrate:
        return run_calibration(args, title_patterns)
    if args.learn_cards:
        return run_learn_cards(args, title_patterns)
    return run_overlay(args, title_patterns)


if __name__ == "__main__":
    sys.exit(main())
