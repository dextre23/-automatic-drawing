import os
import ctypes
import math
from ctypes import c_int, c_float, c_double

_dll = None
_available = False


def _load_dll():
    global _dll, _available
    dll_path = os.path.join(os.path.dirname(__file__), "drawing_engine.dll")
    if not os.path.isfile(dll_path):
        _available = False
        return
    try:
        _dll = ctypes.CDLL(dll_path)
        _dll.mouse_move.argtypes = [c_int, c_int]
        _dll.mouse_move.restype = None
        _dll.mouse_down.argtypes = []
        _dll.mouse_down.restype = None
        _dll.mouse_up.argtypes = []
        _dll.mouse_up.restype = None
        _dll.precise_sleep.argtypes = [c_double]
        _dll.precise_sleep.restype = None
        _dll.set_stop.argtypes = [c_int]
        _dll.set_stop.restype = None
        _dll.get_stop.argtypes = []
        _dll.get_stop.restype = c_int
        _dll.toggle_pause.argtypes = []
        _dll.toggle_pause.restype = None
        _dll.is_paused.argtypes = []
        _dll.is_paused.restype = c_int
        _dll.draw_all.argtypes = [
            ctypes.POINTER(c_int), ctypes.POINTER(c_float), ctypes.POINTER(c_int),
            ctypes.POINTER(c_int), ctypes.POINTER(c_int),
            c_int, c_int, c_int, c_int, c_int,
        ]
        _dll.draw_all.restype = c_int
        _available = True
    except Exception:
        _available = False


def available():
    if _dll is None:
        _load_dll()
    return _available


def mouse_move(x, y):
    if _dll is None:
        _load_dll()
    _dll.mouse_move(x, y)


def mouse_down():
    if _dll is None:
        _load_dll()
    _dll.mouse_down()


def mouse_up():
    if _dll is None:
        _load_dll()
    _dll.mouse_up()


def precise_sleep(seconds):
    if _dll is None:
        _load_dll()
    _dll.precise_sleep(seconds)


def set_stop(val):
    if _dll is None:
        _load_dll()
    _dll.set_stop(val)


def get_stop():
    if _dll is None:
        _load_dll()
    return _dll.get_stop()


def toggle_pause():
    if _dll is None:
        _load_dll()
    _dll.toggle_pause()


def is_paused():
    if _dll is None:
        _load_dll()
    return _dll.is_paused()


def draw_all_flat(paths, delays, skip_factors, min_move=1, inter_path_delay=80, pre_down_delay=50):
    if _dll is None:
        _load_dll()
    if not _available:
        return -2

    flat = []
    path_starts = []
    path_lengths = []
    offset = 0

    for path in paths:
        path_starts.append(offset)
        n = len(path)
        path_lengths.append(n)
        for pt in path:
            flat.append(pt[0])
            flat.append(pt[1])
        offset += n

    flat_delays = []
    flat_skip = []
    for pd in delays:
        flat_delays.extend(pd)
    for sf in skip_factors:
        flat_skip.extend(sf)

    total_points = offset
    n_paths = len(paths)

    arr_paths = (c_int * len(flat))(*flat)
    arr_delays = (c_float * len(flat_delays))(*flat_delays)
    arr_skip = (c_int * len(flat_skip))(*flat_skip)
    arr_starts = (c_int * len(path_starts))(*path_starts)
    arr_lengths = (c_int * len(path_lengths))(*path_lengths)

    return _dll.draw_all(
        arr_paths, arr_delays, arr_skip,
        arr_starts, arr_lengths,
        n_paths, total_points,
        min_move, inter_path_delay, pre_down_delay,
    )


def reset_stop():
    if _dll is None:
        _load_dll()
    set_stop(0)
