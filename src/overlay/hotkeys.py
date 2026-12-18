from __future__ import annotations

from collections.abc import Callable

import win32api
import win32con
from PySide6.QtCore import QObject, QTimer

VK_F8 = win32con.VK_F8
VK_F9 = win32con.VK_F9
VK_F10 = win32con.VK_F10
KEY_DOWN_MASK = 0x8000


class GlobalHotkeys(QObject):
    """Polls key state so hotkeys work while the game window keeps focus (the overlay never takes it)."""

    def __init__(
        self, bindings: dict[int, Callable[[], None]], interval_ms: int = 50, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._bindings = bindings
        self._pressed = dict.fromkeys(bindings, False)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._timer.start(interval_ms)

    def _poll(self) -> None:
        for key, action in self._bindings.items():
            down = bool(win32api.GetAsyncKeyState(key) & KEY_DOWN_MASK)
            if down and not self._pressed[key]:
                action()
            self._pressed[key] = down
