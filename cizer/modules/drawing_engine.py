import time
import math
import ctypes
from ctypes import wintypes
from pynput import keyboard
from PySide6.QtCore import QThread, Signal
from modules.mouse_helper import send_mouse_move as _send_mouse_move, send_mouse_down as _send_mouse_down, send_mouse_up as _send_mouse_up
from modules import native_engine

user32 = ctypes.windll.user32

_USE_NATIVE = native_engine.available()

if _USE_NATIVE:
    _move = native_engine.mouse_move
    _down = native_engine.mouse_down
    _up = native_engine.mouse_up
    _sleep = native_engine.precise_sleep
else:
    _move = _send_mouse_move
    _down = _send_mouse_down
    _up = _send_mouse_up
    _sleep = time.sleep


TURBO = 0.004
FAST = 0.008
MODERATE = 0.018
SLOW = 0.035
VERY_SLOW = 0.060


class DrawingEngine(QThread):
    progress = Signal(int)
    status = Signal(str)
    finished = Signal()
    error = Signal(str)

    def __init__(self, paths, speed_ms=0, skip=1, parent=None, line_width=1, light_values=None, light_strength=0, offset_strength=0, hwnd=None, smooth=False):
        super().__init__(parent)
        self.paths = paths
        self.line_width = line_width
        self.light_values = light_values
        self.light_strength = light_strength
        self.offset_strength = offset_strength
        self._hwnd = hwnd
        self._stopped = False
        self._paused = False
        self._listener = None
        self._last_x = -1
        self._last_y = -1
        self._smooth = smooth
        self._path_data = self._analyze_all_paths()

    def _analyze_all_paths(self):
        data = []
        for idx, path in enumerate(self.paths):
            delays, skip_factors = self._analyze_path(path)
            light_mult = None
            if self.light_values and idx < len(self.light_values) and self.light_strength > 0:
                lv = self.light_values[idx]
                light_mult = []
                for exposure in lv:
                    shadow_boost = (1.0 - exposure) * self.light_strength * 0.5
                    light_reduction = exposure * self.light_strength * 0.15
                    mult = 1.0 + shadow_boost - light_reduction
                    light_mult.append(max(0.5, min(2.0, mult)))
            data.append((delays, skip_factors, light_mult))
        return data

    def _analyze_path(self, path):
        n = len(path)
        if n < 3:
            return [TURBO] * n, [1] * n

        lengths = []
        for i in range(1, n):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]
            lengths.append(math.sqrt(dx * dx + dy * dy))
        lengths.insert(0, lengths[0] if lengths else 0)

        raw = [0.0] * n
        for i in range(1, n - 1):
            raw[i] = self._angle_between(path[i - 1], path[i], path[i + 1])
        raw[0] = raw[1]
        raw[-1] = raw[-2]

        smooth = raw[:]
        k = 2
        for i in range(k, n - k):
            smooth[i] = sum(raw[i - k:i + k + 1]) / (k * 2 + 1)

        density = []
        for i in range(n):
            lo = max(0, i - 3)
            hi = min(n, i + 4)
            nearby = lengths[lo:hi]
            avg_len = sum(nearby) / len(nearby) if nearby else 1
            density.append(1.0 / max(avg_len, 0.5))

        delays = [self._angle_to_delay(smooth[i]) for i in range(n)]

        for i in range(n):
            if smooth[i] < 10:
                continue
            if lengths[i] < 2:
                delays[i] = max(delays[i], VERY_SLOW)
            elif lengths[i] < 5:
                delays[i] = max(delays[i], SLOW)
            elif lengths[i] < 10:
                delays[i] = max(delays[i], MODERATE)
            elif lengths[i] < 20:
                delays[i] = max(delays[i], FAST)

        for i in range(n):
            if smooth[i] < 10:
                continue
            if density[i] > 0.4:
                delays[i] = max(delays[i], SLOW)
            elif density[i] > 0.2:
                delays[i] = max(delays[i], MODERATE)

        for i in range(2, n - 1):
            if smooth[i] > 40:
                pre = max(0, i - 4)
                for j in range(pre, i):
                    delays[j] = max(delays[j], MODERATE)

        for i in range(min(3, n)):
            delays[i] = max(delays[i], MODERATE)

        for _ in range(2):
            smoothed_delays = delays[:]
            for i in range(1, n - 1):
                smoothed_delays[i] = (
                    delays[i - 1] + delays[i] * 2 + delays[i + 1]
                ) / 4
            delays = smoothed_delays

        if self._smooth:
            skip_factors = [1] * n
            delays = [self._smooth_delay(smooth[i]) for i in range(n)]
        else:
            skip_factors = []
            for i in range(0, n):
                angle = smooth[min(i, n - 1)]
                seg_len = lengths[min(i, n - 1)]
                if angle > 15:
                    skip_factors.append(1)
                else:
                    if seg_len > 20:
                        skip_factors.append(2)
                    else:
                        skip_factors.append(1)

        return delays, skip_factors

    @staticmethod
    def _angle_between(p1, p2, p3):
        v_in = (p2[0] - p1[0], p2[1] - p1[1])
        v_out = (p3[0] - p2[0], p3[1] - p2[1])
        m1 = math.hypot(v_in[0], v_in[1])
        m2 = math.hypot(v_out[0], v_out[1])
        if m1 < 1 or m2 < 1:
            return 0.0
        dot = v_in[0] * v_out[0] + v_in[1] * v_out[1]
        cos_a = max(-1.0, min(1.0, dot / (m1 * m2)))
        return math.degrees(math.acos(cos_a))

    @staticmethod
    def _angle_to_delay(angle):
        if angle < 8:
            return TURBO
        if angle < 20:
            return FAST
        if angle < 45:
            return MODERATE
        if angle < 90:
            return SLOW
        return VERY_SLOW

    @staticmethod
    def _smooth_delay(angle):
        if angle < 15:
            return 0.004
        if angle < 25:
            return 0.008
        if angle < 40:
            return 0.012
        if angle < 50:
            return 0.018
        if angle < 60:
            return 0.025
        if angle < 90:
            return 0.035
        return 0.050

    def run(self):
        self._start_keyboard_listener()
        try:
            total = len(self.paths)
            if total == 0:
                self.status.emit("Nothing to draw")
                return
            for idx, path in enumerate(self.paths):
                if self._stopped:
                    break
                if len(path) < 2:
                    continue

                delays, skip_factors, light_mult = self._path_data[idx] if idx < len(self._path_data) else ([0.0] * len(path), [1] * len(path), None)

                self._move_to(path[0][0], path[0][1])
                _sleep(0.050)
                self._check_failsafe()
                if self._stopped:
                    break
                _down()
                _sleep(0.025)

                pts = path[1:]
                i = 0
                safety = 0
                while i < len(pts):
                    if self._stopped:
                        break
                    while self._paused and not self._stopped:
                        _sleep(0.05)

                    pt_idx = i + 1
                    step = skip_factors[min(pt_idx, len(skip_factors) - 1)] if pt_idx < len(skip_factors) else 1

                    x, y = pts[i]
                    self._move_to(x, y)

                    d = delays[min(pt_idx, len(delays) - 1)] if pt_idx < len(delays) else FAST
                    if light_mult:
                        lm = light_mult[min(pt_idx, len(light_mult) - 1)] if pt_idx < len(light_mult) else 1.0
                        d *= lm
                    d = max(d, TURBO)
                    _sleep(d)

                    if i & 31 == 0:
                        self._check_failsafe()

                    i += step
                    safety += 1
                    if safety > 500000:
                        self._stopped = True
                        break

                _up()
                _sleep(0.080)

                # Yöntem B: offset passes for shadow segments
                if not self._stopped and self.offset_strength > 0 and self.light_values and idx < len(self.light_values):
                    lv = self.light_values[idx]
                    for sign in [-1, 1]:
                        offset_path = []
                        for i in range(1, len(path)):
                            ex = lv[min(i, len(lv) - 1)] if lv else 0.5
                            if ex > 0.4:
                                continue
                            dx = path[i][0] - path[i - 1][0]
                            dy = path[i][1] - path[i - 1][1]
                            seg_len = math.sqrt(dx * dx + dy * dy)
                            if seg_len < 1:
                                continue
                            nx = dy / seg_len
                            ny = -dx / seg_len
                            ox = int(path[i][0] + nx * self.offset_strength * sign)
                            oy = int(path[i][1] + ny * self.offset_strength * sign)
                            if not offset_path:
                                ox0 = int(path[0][0] + nx * self.offset_strength * sign)
                                oy0 = int(path[0][1] + ny * self.offset_strength * sign)
                                offset_path.append((ox0, oy0))
                            offset_path.append((ox, oy))
                        if len(offset_path) >= 2 and not self._stopped:
                            self._move_to(offset_path[0][0], offset_path[0][1])
                            self._check_failsafe()
                            if self._stopped:
                                break
                            _down()
                            _sleep(0.012)
                            for op in offset_path[1:]:
                                if self._stopped:
                                    break
                                self._move_to(op[0], op[1])
                                _sleep(FAST)
                            _up()
                            _sleep(0.040)

                if not self._stopped:
                    self.progress.emit(int((idx + 1) / total * 100))

            _up()
            if self._stopped:
                self.status.emit("Drawing stopped by user")
            else:
                self.status.emit("Drawing completed!")
        except Exception as e:
            _up()
            self.error.emit(f"Error: {str(e)}")
        finally:
            self._stop_keyboard_listener()
            self.finished.emit()

    MIN_MOVE = 1

    def _move_to(self, x, y):
        if self._last_x >= 0 and self._last_y >= 0:
            dx = x - self._last_x
            dy = y - self._last_y
            if dx * dx + dy * dy < self.MIN_MOVE * self.MIN_MOVE:
                return
        self._last_x = x
        self._last_y = y
        _move(x, y)

    def _check_failsafe(self):
        if self._stopped:
            return
        pos = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pos))
        if pos.x == 0 and pos.y == 0:
            self._stopped = True
            _up()
            self.error.emit("Fail-safe triggered (mouse at corner)")

    def stop(self):
        self._stopped = True

    def toggle_pause(self):
        self._paused = not self._paused
        return self._paused

    def _start_keyboard_listener(self):
        self._listener = keyboard.Listener(on_press=self._on_key_press)
        self._listener.start()

    def _stop_keyboard_listener(self):
        if self._listener is not None:
            self._listener.stop()

    def _on_key_press(self, key):
        try:
            if key == keyboard.Key.esc:
                self._stopped = True
                return False
            if hasattr(key, "char") and key.char == " ":
                self.toggle_pause()
        except Exception:
            pass
