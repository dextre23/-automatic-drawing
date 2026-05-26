import ctypes
from ctypes import wintypes

user32 = ctypes.windll.user32

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_void_p),
    ]


class INPUT(ctypes.Structure):
    class _INPUT(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT)]


def _send_input(*inputs):
    arr = (INPUT * len(inputs))(*inputs)
    return user32.SendInput(
        len(inputs), ctypes.byref(arr), ctypes.sizeof(INPUT)
    )


def _normalize(x, y):
    vw = user32.GetSystemMetrics(78)
    vh = user32.GetSystemMetrics(79)
    vl = user32.GetSystemMetrics(76)
    vt = user32.GetSystemMetrics(77)
    if vw == 0 or vh == 0:
        vw = user32.GetSystemMetrics(0)
        vh = user32.GetSystemMetrics(1)
        vl = 0
        vt = 0
    cx = max(0, min(65535, int((x - vl) * 65535 // vw)))
    cy = max(0, min(65535, int((y - vt) * 65535 // vh)))
    return cx, cy


def send_mouse_move(x, y):
    cx, cy = _normalize(x, y)
    inp = INPUT(
        type=INPUT_MOUSE,
        u=INPUT._INPUT(
            mi=MOUSEINPUT(
                dx=cx,
                dy=cy,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    _send_input(inp)


def send_mouse_down():
    inp = INPUT(
        type=INPUT_MOUSE,
        u=INPUT._INPUT(
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTDOWN,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    _send_input(inp)


def send_mouse_up():
    inp = INPUT(
        type=INPUT_MOUSE,
        u=INPUT._INPUT(
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=MOUSEEVENTF_LEFTUP,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )
    _send_input(inp)
