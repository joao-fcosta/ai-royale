from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Slot
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from src.capture.window_capture import GameWindow
from src.capture.window_capture import exclude_from_capture as hide_from_capture
from src.decision.engine import Mode, Suggestion
from src.vision.layout import ArenaGrid, PixelRect, ResolvedLayout
from src.vision.opponent import OpponentState
from src.vision.state_extractor import GameState, Side

logger = logging.getLogger(__name__)

ARENA_COLOR = QColor(255, 255, 255, 110)
GRID_COLOR = QColor(255, 255, 255, 22)
ELIXIR_COLOR = QColor(214, 64, 214)
OPPONENT_COLOR = QColor(255, 90, 90)
CARD_COLOR = QColor(255, 210, 60)
PANEL_COLOR = QColor(10, 10, 20, 170)
TEXT_COLOR = QColor(245, 245, 245)
MODE_COLORS = {Mode.DEFEND: QColor(60, 220, 255), Mode.PUSH: QColor(120, 255, 120)}
MODE_LABELS = {Mode.DEFEND: "DEFESA", Mode.PUSH: "ATAQUE"}
SIDE_COLORS = {Side.ENEMY: QColor(255, 70, 70), Side.ALLY: QColor(70, 140, 255), Side.UNKNOWN: QColor(200, 200, 200)}


@dataclass(frozen=True)
class OverlayFrame:
    window: GameWindow
    state: GameState
    suggestion: Suggestion | None
    fps: float


def _qrect(rect: PixelRect) -> QRectF:
    return QRectF(rect.x0, rect.y0, rect.width, rect.height)


def _with_alpha(color: QColor, alpha: int) -> QColor:
    faded = QColor(color)
    faded.setAlpha(alpha)
    return faded


class OverlayWindow(QWidget):
    """Frameless, transparent, always-on-top and click-through window that mirrors the game area."""

    def __init__(self, *, debug: bool = False, always_visible: bool = False, exclude_from_capture: bool = True) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self.setWindowTitle("CR Overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._frame: OverlayFrame | None = None
        self._debug = debug
        self._always_visible = always_visible
        self._hidden_by_user = False
        if exclude_from_capture and not hide_from_capture(int(self.winId())):
            logger.warning("Nao foi possivel excluir o overlay da captura; a leitura pode ver os desenhos.")

    @Slot()
    def toggle_debug(self) -> None:
        self._debug = not self._debug
        logger.info("Modo debug %s", "ligado" if self._debug else "desligado")
        self.show_frame(self._frame)

    @Slot()
    def toggle_hidden(self) -> None:
        self._hidden_by_user = not self._hidden_by_user
        logger.info("Overlay %s", "oculto" if self._hidden_by_user else "visivel")
        self.show_frame(self._frame)

    @Slot(object)
    def show_frame(self, frame: OverlayFrame | None) -> None:
        self._frame = frame
        if not self._should_display(frame):
            if self.isVisible():
                self.hide()
            return
        rect = frame.window.rect
        target = QRect(rect.left, rect.top, rect.width, rect.height)
        if self.geometry() != target:
            self.setGeometry(target)
        if not self.isVisible():
            self.show()
        self.update()

    def _should_display(self, frame: OverlayFrame | None) -> bool:
        if frame is None or self._hidden_by_user:
            return False
        if not (frame.state.in_battle or self._debug):
            return False
        return self._always_visible or frame.window.is_foreground

    def paintEvent(self, event: QPaintEvent) -> None:
        frame = self._frame
        if frame is None:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            layout = frame.state.layout
            if self._debug:
                self._paint_debug(painter, frame)
            if frame.suggestion is not None:
                self._paint_suggestion(painter, layout, frame.suggestion)
            self._paint_elixir(painter, layout, frame.state.elixir)
            if frame.state.opponent is not None:
                self._paint_opponent(painter, layout, frame.state.opponent)
        finally:
            painter.end()

    def _font(self, layout: ResolvedLayout, scale: float = 1.0) -> QFont:
        font = QFont("Segoe UI")
        font.setPixelSize(max(10, round(layout.height * 0.017 * scale)))
        font.setBold(True)
        return font

    def _paint_label(self, painter: QPainter, anchor: QPointF, text: str, font: QFont, accent: QColor) -> None:
        metrics = QFontMetricsF(font)
        pad = metrics.height() * 0.3
        box = QRectF(0, 0, metrics.horizontalAdvance(text) + 2 * pad, metrics.height() + pad)
        box.moveCenter(anchor)
        box.moveLeft(max(2.0, min(box.left(), self.width() - box.width() - 2)))
        box.moveTop(max(2.0, min(box.top(), self.height() - box.height() - 2)))
        painter.setPen(QPen(accent, 1.5))
        painter.setBrush(PANEL_COLOR)
        painter.drawRoundedRect(box, pad, pad)
        painter.setFont(font)
        painter.setPen(TEXT_COLOR)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_elixir(self, painter: QPainter, layout: ResolvedLayout, elixir: float | None) -> None:
        font = self._font(layout, 1.15)
        text = f"Elixir {elixir:.1f}" if elixir is not None else "Elixir --"
        width = QFontMetricsF(font).horizontalAdvance(text)
        anchor = QPointF(layout.arena.x0 + width / 2 + 16, layout.arena.y0 + layout.height * 0.03)
        self._paint_label(painter, anchor, text, font, ELIXIR_COLOR)

    def _paint_opponent(self, painter: QPainter, layout: ResolvedLayout, opponent: OpponentState) -> None:
        font = self._font(layout, 0.8)
        hand = ", ".join(card or "?" for card in opponent.hand) or "?"
        lines = [f"Oponente ~{opponent.elixir:.1f} elixir", f"Mao: {hand}"]
        if opponent.next_card:
            lines.append(f"Proxima: {opponent.next_card}")
        metrics = QFontMetricsF(font)
        y = layout.arena.y0 + layout.height * 0.03
        for line in lines:
            width = metrics.horizontalAdvance(line)
            self._paint_label(painter, QPointF(layout.arena.x1 - width / 2 - 16, y), line, font, OPPONENT_COLOR)
            y += metrics.height() * 1.5

    def _paint_suggestion(self, painter: QPainter, layout: ResolvedLayout, suggestion: Suggestion) -> None:
        color = MODE_COLORS[suggestion.mode]
        grid = layout.grid
        cx, cy = grid.tile_center(*suggestion.tile)
        tile = min(grid.tile_width, grid.tile_height)
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 6.0)
        radius = tile * (1.1 + 0.3 * pulse)
        center = QPointF(cx, cy)

        painter.setPen(QPen(color, max(2.0, tile * 0.18)))
        painter.setBrush(_with_alpha(color, 45))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(QPen(color, max(1.5, tile * 0.1)))
        reach, gap = radius + tile * 0.6, tile * 0.35
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            painter.drawLine(QPointF(cx + dx * gap, cy + dy * gap), QPointF(cx + dx * reach, cy + dy * reach))
        painter.setBrush(color)
        painter.drawEllipse(center, tile * 0.12, tile * 0.12)

        font = self._font(layout)
        label = f"{MODE_LABELS[suggestion.mode]} · carta {suggestion.card_index + 1}"
        self._paint_label(painter, QPointF(cx, cy - reach - tile * 0.9), label, font, color)

        if 0 <= suggestion.card_index < len(layout.cards):
            card = _qrect(layout.cards[suggestion.card_index]).adjusted(-3, -3, 3, 3)
            painter.setPen(QPen(CARD_COLOR, max(3.0, tile * 0.22)))
            painter.setBrush(_with_alpha(CARD_COLOR, 40 + round(40 * pulse)))
            painter.drawRoundedRect(card, 8, 8)
            self._paint_label(painter, QPointF(card.center().x(), card.top()), "JOGAR", font, CARD_COLOR)

    def _paint_velocity(
        self, painter: QPainter, origin: QPointF, velocity: tuple[float, float], grid: ArenaGrid
    ) -> None:
        tip = origin + QPointF(velocity[0] * grid.tile_width, velocity[1] * grid.tile_height)
        if (tip - origin).manhattanLength() < 3:
            return
        painter.setPen(QPen(TEXT_COLOR, 2))
        painter.drawLine(origin, tip)
        painter.setBrush(TEXT_COLOR)
        painter.drawEllipse(tip, 2.5, 2.5)

    def _paint_debug(self, painter: QPainter, frame: OverlayFrame) -> None:
        layout = frame.state.layout
        grid = layout.grid
        arena = _qrect(layout.arena)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(GRID_COLOR, 1))
        for col in range(1, grid.cols):
            x = arena.left() + col * grid.tile_width
            painter.drawLine(QPointF(x, arena.top()), QPointF(x, arena.bottom()))
        for row in range(1, grid.rows):
            y = arena.top() + row * grid.tile_height
            painter.drawLine(QPointF(arena.left(), y), QPointF(arena.right(), y))

        dashed = QPen(ARENA_COLOR, 1.5, Qt.PenStyle.DashLine)
        painter.setPen(dashed)
        painter.drawRect(arena)

        painter.setPen(QPen(_with_alpha(ELIXIR_COLOR, 160), 1))
        painter.drawRect(_qrect(layout.elixir_bar))

        small = self._font(layout, 0.75)
        painter.setFont(small)
        for slot in layout.cards:
            painter.setPen(QPen(_with_alpha(CARD_COLOR, 140), 1))
            painter.drawRect(_qrect(slot))
        for card in frame.state.hand:
            label = (card.name or "?") if card.present else "vazio"
            painter.setPen(TEXT_COLOR if card.affordable else QColor(150, 150, 150))
            painter.drawText(
                _qrect(layout.cards[card.index]).adjusted(4, 2, -4, -2),
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap,
                f"{label}\nS{card.saturation:.0f}",
            )
        if layout.next_card is not None and frame.state.next_card:
            painter.setPen(TEXT_COLOR)
            painter.drawText(
                _qrect(layout.next_card).adjusted(-20, -small.pixelSize() - 4, 20, 0),
                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter,
                frame.state.next_card,
            )

        for troop in frame.state.troops:
            color = SIDE_COLORS[troop.side]
            painter.setPen(QPen(color, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            box = _qrect(troop.box)
            painter.drawRect(box)
            name = f"#{troop.track_id}" if troop.track_id is not None else troop.label
            painter.drawText(box.bottomLeft() + QPointF(0, small.pixelSize() + 2), f"{name} {troop.tile}")
            if troop.velocity is not None:
                self._paint_velocity(painter, box.center(), troop.velocity, grid)

        battle = "batalha" if frame.state.in_battle else "fora de batalha"
        hud = f"{frame.fps:.0f} FPS  |  {battle}  |  F8 debug  F9 ocultar  F10 sair"
        self._paint_label(painter, QPointF(self.width() / 2, layout.height * 0.012 + 8), hud, small, ARENA_COLOR)
