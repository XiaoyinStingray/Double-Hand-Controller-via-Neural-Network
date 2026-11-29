"""Windows monitor enumeration and selection (physical pixels)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor v2
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_ulong), ("rcMonitor", _RECT),
                ("rcWork", _RECT), ("dwFlags", ctypes.c_ulong)]


def list_monitors():
    """Return monitors sorted by (left, top), in physical pixels."""
    user32 = ctypes.windll.user32
    out = []
    proc_t = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.POINTER(_RECT), ctypes.c_double)

    def _cb(hmon, hdc, lprc, data):
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            return 1
        r = info.rcMonitor
        out.append({
            "left": int(r.left), "top": int(r.top),
            "right": int(r.right), "bottom": int(r.bottom),
            "width": int(r.right - r.left), "height": int(r.bottom - r.top),
            "primary": bool(info.dwFlags & 1),
        })
        return 1

    user32.EnumDisplayMonitors(0, 0, proc_t(_cb), 0)
    return sorted(out, key=lambda m: (m["left"], m["top"]))


def cursor_monitor(monitors=None):
    monitors = monitors or list_monitors()
    user32 = ctypes.windll.user32
    pt = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(pt)):
        return None
    hmon = user32.MonitorFromPoint(pt, 2)  # nearest
    info = _MONITORINFO()
    info.cbSize = ctypes.sizeof(_MONITORINFO)
    if not user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
        return None
    r = info.rcMonitor
    rect = (int(r.left), int(r.top), int(r.right), int(r.bottom))
    for m in monitors:
        if (m["left"], m["top"], m["right"], m["bottom"]) == rect:
            return m
    return None


def select_monitor(spec):
    """spec: 'auto' | 'primary' | integer index from list_monitors()."""
    monitors = list_monitors()
    if not monitors:
        raise SystemExit("no monitors found")
    if isinstance(spec, str):
        s = spec.strip().lower()
        if s == "auto":
            m = cursor_monitor(monitors) or next(
                (x for x in monitors if x["primary"]), monitors[0])
            return m
        if s == "primary":
            return next((x for x in monitors if x["primary"]), monitors[0])
        spec = int(s)
    if not 0 <= int(spec) < len(monitors):
        raise SystemExit(f"monitor {spec} out of range 0..{len(monitors) - 1}")
    return monitors[int(spec)]


def print_monitors():
    for i, m in enumerate(list_monitors()):
        print(f"{i}: {m['width']}x{m['height']} at "
              f"({m['left']}, {m['top']})"
              f"{'  primary' if m['primary'] else ''}")
