from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, replace

import mss
import numpy as np
import pywintypes
import win32gui
import win32process

GA_ROOTOWNER = 3
PROCESS_PER_MONITOR_DPI_AWARE = 2
WDA_EXCLUDEFROMCAPTURE = 0x11


def exclude_from_capture(hwnd: int) -> bool:
    """Hides one of our own windows from screen capture so it never pollutes the frames we analyse."""
    return bool(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))


@dataclass(frozen=True)
class ScreenRect:
    left: int
    top: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return max(self.width, 0) * max(self.height, 0)

    def inset(self, left: int, top: int, right: int, bottom: int) -> ScreenRect:
        return ScreenRect(
            self.left + left,
            self.top + top,
            self.width - left - right,
            self.height - top - bottom,
        )

    def as_mss_monitor(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


@dataclass(frozen=True)
class CaptureConfig:
    title_patterns: tuple[str, ...] = ("MSI App Player", "BlueStacks")
    use_render_child: bool = True
    crop_px: tuple[int, int, int, int] = (0, 0, 0, 0)

    @classmethod
    def from_dict(cls, data: dict) -> CaptureConfig:
        crop = data.get("crop_px", {})
        return cls(
            title_patterns=tuple(data.get("title_patterns", cls.title_patterns)),
            use_render_child=bool(data.get("use_render_child", cls.use_render_child)),
            crop_px=tuple(int(crop.get(side, 0)) for side in ("left", "top", "right", "bottom")),
        )

    def with_title_patterns(self, patterns: tuple[str, ...]) -> CaptureConfig:
        return replace(self, title_patterns=patterns) if patterns else self


@dataclass(frozen=True)
class GameWindow:
    hwnd: int
    title: str
    rect: ScreenRect
    is_foreground: bool


def enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


class WindowLocator:
    """Finds the emulator window and resolves the screen area where the game is rendered."""

    MIN_RENDER_CHILD_COVERAGE = 0.5

    def __init__(self, config: CaptureConfig) -> None:
        self._config = config
        self._patterns = [pattern.lower() for pattern in config.title_patterns]
        self._cached_hwnd: int | None = None

    def locate(self) -> GameWindow | None:
        if not self._is_usable(self._cached_hwnd):
            self._cached_hwnd = self._search()
        hwnd = self._cached_hwnd
        if hwnd is None:
            return None
        try:
            area = self._game_area(hwnd)
            title = win32gui.GetWindowText(hwnd)
        except pywintypes.error:
            self._cached_hwnd = None
            return None
        if area is None:
            return None
        return GameWindow(hwnd=hwnd, title=title, rect=area, is_foreground=self._is_foreground(hwnd))

    @staticmethod
    def _is_usable(hwnd: int | None) -> bool:
        return bool(hwnd) and win32gui.IsWindow(hwnd) and win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd)

    def _search(self) -> int | None:
        own_pid = os.getpid()
        candidates: list[tuple[tuple[int, int], int]] = []

        def visit(hwnd: int, _: object) -> bool:
            if self._is_usable(hwnd):
                rank = self._rank(win32gui.GetWindowText(hwnd))
                if rank is not None and win32process.GetWindowThreadProcessId(hwnd)[1] != own_pid:
                    candidates.append((rank, hwnd))
            return True

        win32gui.EnumWindows(visit, None)
        return min(candidates)[1] if candidates else None

    def _rank(self, title: str) -> tuple[int, int] | None:
        lowered = title.lower()
        for priority, pattern in enumerate(self._patterns):
            if pattern in lowered:
                return (0 if lowered.startswith(pattern) else 1, priority)
        return None

    def _game_area(self, hwnd: int) -> ScreenRect | None:
        area = self._client_rect(hwnd)
        if area.area == 0:
            return None
        if self._config.use_render_child:
            child = self._largest_child(hwnd)
            if child is not None and child.area >= self.MIN_RENDER_CHILD_COVERAGE * area.area:
                area = child
        cropped = area.inset(*self._config.crop_px)
        return cropped if cropped.width > 0 and cropped.height > 0 else None

    @staticmethod
    def _client_rect(hwnd: int) -> ScreenRect:
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        screen_left, screen_top = win32gui.ClientToScreen(hwnd, (left, top))
        return ScreenRect(screen_left, screen_top, right - left, bottom - top)

    @staticmethod
    def _largest_child(hwnd: int) -> ScreenRect | None:
        largest: ScreenRect | None = None

        def visit(child: int, _: object) -> bool:
            nonlocal largest
            if win32gui.IsWindowVisible(child):
                left, top, right, bottom = win32gui.GetWindowRect(child)
                rect = ScreenRect(left, top, right - left, bottom - top)
                if largest is None or rect.area > largest.area:
                    largest = rect
            return True

        try:
            win32gui.EnumChildWindows(hwnd, visit, None)
        except pywintypes.error:
            return None
        return largest

    @staticmethod
    def _is_foreground(hwnd: int) -> bool:
        foreground = win32gui.GetForegroundWindow()
        if not foreground:
            return False
        return foreground == hwnd or ctypes.windll.user32.GetAncestor(foreground, GA_ROOTOWNER) == hwnd


class WindowCapture:
    """Locates the emulator window and grabs BGR frames of its game area."""

    def __init__(self, config: CaptureConfig) -> None:
        self._locator = WindowLocator(config)
        self._sct = mss.MSS()

    def reconfigure(self, config: CaptureConfig) -> None:
        self._locator = WindowLocator(config)

    def locate(self) -> GameWindow | None:
        return self._locator.locate()

    def grab(self, rect: ScreenRect) -> np.ndarray:
        shot = self._sct.grab(rect.as_mss_monitor())
        return np.ascontiguousarray(np.asarray(shot)[:, :, :3])

    def read(self) -> tuple[GameWindow, np.ndarray] | None:
        window = self.locate()
        if window is None:
            return None
        return window, self.grab(window.rect)

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> WindowCapture:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
