"""Emoji suggestions for texting.

While the app runs, it keeps track of the user's latest *steady* expression (the
same label held for a moment, so a passing grimace doesn't count). That emoji can
then be put into any chat app:

* ``e`` in the app window copies it to the clipboard;
* with ``app.py --texting``, a global hotkey (F8 by default) types it into
  whatever text box has the cursor: Discord, WhatsApp Web, Teams, Notepad...

The last steady expression is kept when the face is lost, because people look
down at the keyboard while typing. The global hotkey needs ``pip install pynput``.
"""

import sys
import threading
import time

from .config import EMOJI_MAP, UNCERTAIN


class EmojiSuggester:
    """Turns per-frame results into one steady emoji suggestion."""

    def __init__(self, hold_seconds=0.5):
        self.hold_seconds = hold_seconds
        self._candidate, self._since = None, 0.0
        self._label = None
        self._lock = threading.Lock()

    def update(self, results, now=None):
        """Feed one frame's FaceResults; returns the current suggestion (label or None)."""
        now = time.perf_counter() if now is None else now
        main = max(results, key=lambda r: r.box[2] * r.box[3], default=None)   # largest face
        label = main.label if main is not None and main.label != UNCERTAIN else None
        if label != self._candidate:
            self._candidate, self._since = label, now
        if label is not None and now - self._since >= self.hold_seconds:
            with self._lock:
                self._label = label
        return self.label

    @property
    def label(self):
        with self._lock:
            return self._label

    @property
    def emoji(self):
        label = self.label
        return EMOJI_MAP[label] if label else None


# ---------------------------------------------------------------- clipboard
def _win_clipboard():
    import ctypes
    from ctypes import wintypes
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.GetClipboardData.restype = ctypes.c_void_p
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    return ctypes, user32, kernel32


CF_UNICODETEXT, GMEM_MOVEABLE = 13, 0x0002


def _open_clipboard(user32, tries=10):
    for _ in range(tries):                     # another app may hold it for a moment
        if user32.OpenClipboard(None):
            return True
        time.sleep(0.02)
    return False


def get_clipboard():
    """Current clipboard text, or None (non-text content or unsupported platform)."""
    if sys.platform != "win32":
        return None
    ctypes, user32, kernel32 = _win_clipboard()
    if not _open_clipboard(user32):
        return None
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return None
        ptr = kernel32.GlobalLock(handle)
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def set_clipboard(text):
    """Put `text` on the clipboard. Returns True on success."""
    if sys.platform != "win32":
        try:
            import tkinter
            root = tkinter.Tk()
            root.withdraw()
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
            root.destroy()
            return True
        except Exception:
            return False
    ctypes, user32, kernel32 = _win_clipboard()
    data = text.encode("utf-16-le") + b"\x00\x00"
    if not _open_clipboard(user32):
        return False
    try:
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        ptr = kernel32.GlobalLock(handle)
        ctypes.memmove(ptr, data, len(data))
        kernel32.GlobalUnlock(handle)
        return bool(user32.SetClipboardData(CF_UNICODETEXT, handle))
    finally:
        user32.CloseClipboard()


# ---------------------------------------------------------------- hotkey
class TextingHotkey:
    """A global hotkey that types the suggested emoji into the focused app.

    The emoji is pasted (clipboard + Ctrl+V, which works in practically every text
    box), then the user's previous clipboard text is put back.
    """

    def __init__(self, suggester, hotkey="<f8>"):
        from pynput import keyboard            # optional dependency

        self._keyboard = keyboard
        self.suggester = suggester
        self.hotkey = hotkey
        self._controller = keyboard.Controller()
        self.last_sent = None                  # (emoji, time) for on-screen feedback
        self._listener = keyboard.GlobalHotKeys({hotkey: self._on_hotkey})
        self._listener.daemon = True
        self._listener.start()

    def _on_hotkey(self):
        emoji = self.suggester.emoji
        if emoji:
            threading.Thread(target=self._paste, args=(emoji,), daemon=True).start()

    def _paste(self, emoji):
        previous = get_clipboard()
        if not set_clipboard(emoji):
            return
        time.sleep(0.05)
        ctrl = self._keyboard.Key.ctrl
        with self._controller.pressed(ctrl):
            self._controller.press("v")
            self._controller.release("v")
        self.last_sent = (emoji, time.perf_counter())
        time.sleep(0.4)                        # let the app read the clipboard first
        if previous is not None:
            set_clipboard(previous)

    def stop(self):
        self._listener.stop()
