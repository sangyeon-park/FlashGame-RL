"""Frame-clocked keyboard and screen adapter for the unmodified Ruffle game."""

from __future__ import annotations

import time

import win32api
import win32com.client as client
import win32con
import win32gui

from state import State
from survival_model import FRAME_RATE


class StorkSession:
    """Drive one discrete key state per nominal 30 Hz game frame."""

    def __init__(self, window_name: str = "Ruffle - bird.swf") -> None:
        hwnd = win32gui.FindWindow(None, window_name)
        if not hwnd:
            raise RuntimeError(f"Window not found: {window_name}")
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        screen_left, screen_top = win32gui.ClientToScreen(hwnd, (left, top))
        screen_right, screen_bottom = win32gui.ClientToScreen(hwnd, (right, bottom))
        self.window_name = window_name
        self.hwnd = hwnd
        self.monitor = {
            "left": screen_left,
            "top": screen_top,
            "width": screen_right - screen_left,
            "height": screen_bottom - screen_top,
        }
        self.screen = State(self.monitor)
        self.shell = client.Dispatch("WScript.Shell")
        self.current_action = 0
        self.started_at: float | None = None

    def _focus(self) -> None:
        win32gui.ShowWindow(self.hwnd, win32con.SW_RESTORE)
        try:
            win32gui.SetForegroundWindow(self.hwnd)
        except win32gui.error:
            # Windows may reject a foreground request when the target already
            # owns the foreground transition. AppActivate below still focuses
            # the correct titled Ruffle window.
            pass
        self.shell.AppActivate(self.window_name)

    @staticmethod
    def _key(action: int) -> int:
        return { -1: 0x25, 1: 0x27 }[action]

    def set_action(self, action: int) -> None:
        if action not in (-1, 0, 1):
            raise ValueError("action must be -1, 0, or 1")
        if action == self.current_action:
            return
        if self.current_action:
            win32api.keybd_event(
                self._key(self.current_action), 0, win32con.KEYEVENTF_KEYUP, 0
            )
        if action:
            win32api.keybd_event(self._key(action), 0, 0, 0)
        self.current_action = action

    def reset_and_start(self) -> None:
        # The original game waits for its fall animation to return to the
        # restartable timeline before clicking the start area.
        time.sleep(2.5)
        self._focus()
        self.set_action(0)
        time.sleep(0.1)
        click_x = self.monitor["left"] + 400
        click_y = self.monitor["top"] + 54
        win32api.SetCursorPos((click_x, click_y))
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        time.sleep(0.5)
        # The game has a preparation screen followed by a separate "start
        # the walk" screen.  Both transitions consume Space.
        win32api.keybd_event(0x20, 0, 0, 0)
        time.sleep(0.01)
        win32api.keybd_event(0x20, 0, win32con.KEYEVENTF_KEYUP, 0)
        time.sleep(0.8)
        win32api.keybd_event(0x20, 0, 0, 0)
        time.sleep(0.01)
        win32api.keybd_event(0x20, 0, win32con.KEYEVENTF_KEYUP, 0)
        # Ruffle takes a short moment to enter the playable timeline.  Start
        # the frame clock only after that transition, as the legacy adapter
        # did before its first observation.
        time.sleep(0.5)
        self.started_at = time.perf_counter()

    def wait_for_frame(self, frame: int) -> None:
        if self.started_at is None:
            raise RuntimeError("Call reset_and_start first")
        target = self.started_at + frame / FRAME_RATE
        remaining = target - time.perf_counter()
        if remaining > 0.002:
            time.sleep(remaining - 0.001)
        while time.perf_counter() < target:
            pass

    def observe(self) -> tuple[float, float, float]:
        self.screen.get_state()
        x, y = self.screen.last_position
        return x, y, float(self.screen.temp_result_value)

    def close(self) -> None:
        self.set_action(0)
