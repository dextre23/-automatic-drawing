import sys, os, math

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from PySide6.QtWidgets import (
    QDialog,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QLabel,
    QComboBox,
    QPushButton,
    QSlider,
    QCheckBox,
    QSpinBox,
    QFileDialog,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QScrollArea,
    QGridLayout,
    QFrame,
    QRadioButton,
    QButtonGroup,
    QSizePolicy,
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QPixmap, QFont, QShortcut, QKeySequence, QPainter, QColor, QBrush, QPen, QFontMetrics
import gc, json, time, cv2, numpy as np, ctypes

from modules.region_selector import RegionSelector
from modules.image_processor import ImageProcessor
from modules.path_optimizer import PathOptimizer
from modules.drawing_engine import DrawingEngine
from modules.translations import Translator, STRINGS
from modules.contour_selector import ContourSelector


def _cfg_path():
    return os.path.join(os.path.dirname(__file__), "..", "config.json")


def _slider_style():
    return (
        "QSlider::groove:horizontal { background: #21262d; height: 6px; border-radius: 3px; }"
        "QSlider::handle:horizontal { background: #58a6ff; width: 14px; height: 14px; margin: -4px 0; border-radius: 7px; }"
        "QSlider::sub-page:horizontal { background: #58a6ff; border-radius: 3px; }"
    )


def _card_style():
    return (
        "QGroupBox { border: 1px solid #30363d; border-radius: 6px; margin-top: 6px; "
        "padding: 12px 8px 8px 8px; font-size: 13px; font-weight: bold; color: #e6edf3; }"
        "QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }"
    )


def _param_label_style():
    return "color: #8b949e; font-size: 12px;"


def _val_label_style():
    return "color: #e6edf3; font-size: 12px; padding: 0;"


def _btn_primary_style():
    return (
        "QPushButton { background: #238636; color: #fff; border: 1px solid #2ea043; "
        "border-radius: 6px; padding: 8px 16px; font-size: 13px; font-weight: bold; }"
        "QPushButton:hover { background: #2ea043; }"
        "QPushButton:disabled { background: #21262d; color: #484f58; border: 1px solid #30363d; }"
    )


def _btn_secondary_style():
    return (
        "QPushButton { background: #21262d; color: #c9d1d9; border: 1px solid #30363d; "
        "border-radius: 6px; padding: 6px 12px; font-size: 12px; }"
        "QPushButton:hover { background: #30363d; }"
    )


def _toggle_style():
    return "QCheckBox { color: #8b949e; font-size: 12px; spacing: 4px; }"


class PreviewThread(QThread):
    finished = Signal(object, object, object, object)  # paths, path_light_values, canvas, mode
    error = Signal(str)
    progress = Signal(int)  # 0-100

    def __init__(self, window):
        super().__init__(window)
        self.w = window

    def run(self):
        try:
            self.progress.emit(5)
            img = self.w._get_source_image()
            if img is None:
                self.error.emit("No source image loaded")
                return
            src_h, src_w = img.shape[:2]
            self.w.orig_w, self.w.orig_h = src_w, src_h
            mode = self.w._get_draw_mode_name()
            low = self.w.slider_low.value()
            high = self.w.slider_high.value()
            blur = self.w.slider_blur.value()
            clean = self.w.slider_clean.value()
            smooth = self.w.slider_smooth.value()
            merge = self.w.slider_merge_lines.value()
            minlen = self.w.slider_minlen.value()
            thickness = self.w.slider_thickness.value()
            skip = self.w.slider_skip.value()
            bilateral = self.w.slider_bilateral.value()
            sharpen = self.w.slider_sharpen.value()
            upscale = self.w.slider_upscale.value()
            flow = self.w.slider_flow.value()

            proc = self.w.processor
            opt = self.w.optimizer
            squeeze = smooth if smooth > 0 else 0
            merge_edges = merge

            if mode == "pixel":
                self.progress.emit(20)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if blur > 0:
                    gray = cv2.GaussianBlur(gray, (blur * 2 + 1, blur * 2 + 1), 0)
                thresh = self.w.slider_pixel_thresh.value()
                dt = self.w.slider_step.value()
                spacing = self.w.slider_spacing.value()
                paths = self.w._compute_pixel_paths(gray, dt, thresh, spacing)
                self.progress.emit(80)
                self.w.pixel_paths = paths
                self.w.contour_paths = paths
                canvas = self.w._pixel_paths_to_image(paths, src_w, src_h)
                self.progress.emit(100)
                self.finished.emit(paths, None, canvas, mode)
                return

            if mode == "ai":
                ai = self.w.ai_processor
                if ai is None:
                    try:
                        from modules.ai_processor import AIProcessor
                        ai = AIProcessor()
                        self.w.ai_processor = ai
                    except Exception as e:
                        self.error.emit(f"AI processor failed to load: {e}")
                        return
                load_size = self.w._get_load_size()
                ai_threshold = self.w.slider_ai_threshold.value()
                ai_clean = self.w.slider_ai_clean.value()
                ai_smart = self.w.chk_ai_smart.isChecked()
                self.progress.emit(30)
                ai_sketch = ai.process(img, load_size=load_size)
                self.progress.emit(60)
                if ai_sketch.shape[:2] != (src_h, src_w):
                    ai_sketch = cv2.resize(ai_sketch, (src_w, src_h), interpolation=cv2.INTER_LINEAR)

                if self.w.chk_ai_hybrid.isChecked():
                    low = self.w.slider_low.value()
                    high = self.w.slider_high.value()
                    blur_val = self.w.slider_blur.value()
                    k = blur_val * 2 + 1
                    blurred = cv2.GaussianBlur(ai_sketch, (k, k), blur_val * 0.3 + 0.5) if blur_val > 0 else ai_sketch
                    edges = cv2.Canny(blurred, low, high)
                    if ai_smart:
                        ai_edges = cv2.adaptiveThreshold(ai_sketch, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 4)
                        edges = cv2.bitwise_or(edges, ai_edges)
                    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
                    contours = [c for c in contours if cv2.contourArea(c) >= (minlen or 1)]
                    if skip > 0:
                        eps = skip * 0.0002
                        simplified = []
                        for c in contours:
                            peri = cv2.arcLength(c, True)
                            c2 = cv2.approxPolyDP(c, max(eps * peri, 0.3), True)
                            if len(c2) >= 3:
                                simplified.append(c2)
                        contours = simplified
                else:
                    ai_thin = self.w.chk_thin.isChecked()
                    contours, edges = proc.get_ai_contours(ai_sketch, threshold=ai_threshold, clean=ai_clean, thin=ai_thin, auto_thresh=ai_smart, min_area=minlen or 1, detail=skip or 1)
                self.progress.emit(75)
                order_mode = self.w._get_draw_order()
                paths = opt.optimize(contours, order_mode=order_mode)
                if squeeze:
                    paths = opt.smooth_paths(paths, iterations=squeeze)
                path_light_values = None
                if self.w.slider_light_strength.value() > 0 and paths:
                    angle = self.w.slider_light_angle.value()
                    path_light_values = opt.compute_light_values(paths, angle)

                hatch = []
                if self.w.chk_shadow_fill.isChecked():
                    sh_thresh = self.w.slider_shadow_thresh.value()
                    sh_spacing = self.w.slider_shadow_spacing.value()
                    hatch = self.w._generate_shadow_hatch(img, sh_thresh, sh_spacing)

                self.progress.emit(90)
                self.w.contour_paths = paths + hatch
                self.w.path_light_values = path_light_values
                self.w._scaled_light_values = path_light_values
                canvas = np.zeros((self.w.orig_h, self.w.orig_w, 3), dtype=np.uint8)
                lv = path_light_values
                base_lw = thickness
                for i, p in enumerate(self.w.contour_paths):
                    if lv and i < len(lv) and lv[i]:
                        avg_exp = sum(lv[i]) / len(lv[i])
                        if avg_exp > 0.6:
                            color = (100, 255, 100)
                            lw = base_lw
                        elif avg_exp < 0.3:
                            color = (0, 180, 0)
                            lw = base_lw + 1
                        else:
                            color = (0, 255, 0)
                            lw = base_lw
                    else:
                        color = (0, 255, 0)
                        lw = base_lw
                    for j in range(len(p) - 1):
                        cv2.line(canvas, p[j], p[j + 1], color, lw)
                self.progress.emit(100)
                self.finished.emit(self.w.contour_paths, path_light_values, canvas, mode)
                return

            maxdim = self.w._get_maxdim()
            scale_back = 1.0
            if maxdim > 0 and max(src_w, src_h) > maxdim:
                scale_back = maxdim / max(src_w, src_h)
                nw = int(src_w * scale_back)
                nh = int(src_h * scale_back)
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                src_h, src_w = nh, nw

            if bilateral > 0 or sharpen > 0 or upscale > 1 or flow > 0:
                img = proc.preprocess_pipeline(img, sharpen=sharpen, upscale_factor=upscale, bilateral=bilateral, flow_strength=flow)
                src_h, src_w = img.shape[:2]

            thin = self.w.chk_thin.isChecked()
            adaptive = self.w.chk_adaptive.isChecked()
            single_line = self.w.chk_single_line.isChecked()
            params = dict(
                low_thresh=low, high_thresh=high, blur=blur, clean=clean, thin=thin,
                merge_edges=merge_edges, adaptive=adaptive, min_area=minlen or 1, detail=skip or 1,
                max_contours=self.w._get_max_contours(), single_line=single_line,
            )

            self.progress.emit(40)
            contours, edges = proc.get_contours(img, **params)
            self.progress.emit(70)

            order_mode = self.w._get_draw_order()
            paths = opt.optimize(contours, order_mode=order_mode)
            if squeeze:
                paths = opt.smooth_paths(paths, iterations=squeeze)
            if scale_back < 1.0:
                inv = 1.0 / scale_back
                paths = [[(int(x * inv), int(y * inv)) for x, y in p] for p in paths]

            path_light_values = None
            if self.w.slider_light_strength.value() > 0 and paths:
                angle = self.w.slider_light_angle.value()
                path_light_values = opt.compute_light_values(paths, angle)

            hatch = []
            if self.w.chk_shadow_fill.isChecked() and mode != "pixel":
                sh_thresh = self.w.slider_shadow_thresh.value()
                sh_spacing = self.w.slider_shadow_spacing.value()
                hatch = self.w._generate_shadow_hatch(img, sh_thresh, sh_spacing)
                if scale_back < 1.0:
                    inv = 1.0 / scale_back
                    hatch = [[(int(x * inv), int(y * inv)) for x, y in p] for p in hatch]

            self.progress.emit(90)
            self.w.contour_paths = paths + hatch
            self.w.path_light_values = path_light_values
            self.w._scaled_light_values = path_light_values

            canvas = np.zeros((self.w.orig_h, self.w.orig_w, 3), dtype=np.uint8)
            lv = path_light_values
            base_lw = thickness
            total = len(self.w.contour_paths)
            for i, p in enumerate(self.w.contour_paths):
                t = i / max(total - 1, 1)
                b = 0
                g = int(255 * t)
                r = int(255 * (1 - t))
                color = (b, g, r)
                lw = base_lw
                if lv and i < len(lv) and lv[i]:
                    avg_exp = sum(lv[i]) / len(lv[i])
                    if avg_exp < 0.3:
                        lw = base_lw + 1
                for j in range(len(p) - 1):
                    cv2.line(canvas, p[j], p[j + 1], color, lw)

            if len(self.w.contour_paths) > 5000:
                gc.collect()

            self.progress.emit(100)
            self.finished.emit(self.w.contour_paths, path_light_values, canvas, mode)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error.emit(str(e))


class LoadingOverlay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")
        self._text = "Yükleniyor..."
        self._dot = 0
        self._progress = -1
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.setInterval(300)

    def set_progress(self, value):
        self._progress = value
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start()
        self._progress = -1
        self.raise_()

    def hideEvent(self, event):
        self._timer.stop()
        self._progress = -1
        super().hideEvent(event)

    def _tick(self):
        self._dot = (self._dot + 1) % 4
        self.update()

    def paintEvent(self, event):
        if not self.isVisible():
            return
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 160))
        dots = "." * self._dot
        text = self._text + dots
        if self._progress >= 0:
            text += f" %{self._progress}"
        painter.setPen(QColor(200, 200, 200))
        font = painter.font()
        font.setPointSize(16)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        x = (self.width() - tw) // 2
        y = (self.height() - th) // 2 + fm.ascent()
        painter.drawText(x, y, text)
        painter.end()


class MainWindow(QWidget):

    def __init__(self):
        super().__init__()
        self._zoom_level = 100
        self.captured_image = None
        self.loaded_image = None
        self.pdf_image = None
        self.pdf_page = None
        self.pdf_path = None
        self.contour_paths = []
        self.path_light_values = None
        self._scaled_paths = None
        self._scaled_light_values = None
        self.pixel_paths = []
        self.region_x = self.region_y = self.region_w = self.region_h = 0
        self.target_x = self.target_y = self.target_w = self.target_h = 0
        self.orig_w = 0
        self.orig_h = 0
        self._displayed_image = None
        self.engine = None
        self.recent_files = []
        self._lang = "tr"
        self._live_preview_active = False
        self.source_mode = "image"
        # Pixel controls visibility is handled in _on_draw_mode_changed
        self.tone_bands = [
            (0, 64, "Shadow"),
            (64, 128, "Mid"),
            (128, 192, "Light"),
            (192, 256, "White"),
        ]
        self.tone_checkboxes = []
        self.processor = ImageProcessor()
        self.optimizer = PathOptimizer()
        self.ai_processor = None
        self.translations = Translator("tr")
        self.translations.reload(STRINGS)
        self.shortcuts = {}
        self._preview_timer = QTimer()
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._update_live_preview)
        self.setWindowTitle("Cizer")
        self.resize(1200, 800)
        self._setup_ui()
        self._loading = LoadingOverlay(self)
        self._loading.hide()
        self._load_config()
        self._setup_shortcuts()

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+P"), self).activated.connect(self._preview_edges)
        QShortcut(QKeySequence("Ctrl+D"), self).activated.connect(self._toggle_drawing)
        QShortcut(QKeySequence("Ctrl+R"), self).activated.connect(self._select_target)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self._load_image)
        QShortcut(QKeySequence("Space"), self).activated.connect(self._space_toggle)
        QShortcut(QKeySequence("Ctrl++"), self).activated.connect(
            lambda: self._zoom(10)
        )
        QShortcut(QKeySequence("Ctrl+-"), self).activated.connect(
            lambda: self._zoom(-10)
        )
        QShortcut(QKeySequence("Ctrl+0"), self).activated.connect(lambda: self._zoom(0))
        QShortcut(QKeySequence("Ctrl+="), self).activated.connect(
            lambda: self._zoom(10)
        )
        QShortcut(QKeySequence("Ctrl+V"), self).activated.connect(self._paste_image)

    def _update_step_bar(self):
        has_source = bool(
            self.loaded_image is not None
            or self.captured_image is not None
            or self.pdf_image is not None
        )
        has_target = self.target_w > 0 and self.target_h > 0
        has_preview = bool(self.contour_paths)
        t = self.translations
        steps = []
        steps.append(
            "[OK] " + t("step_source") if has_source else "[  ] " + t("step_source")
        )
        steps.append(
            "[OK] " + t("step_target") if has_target else "[  ] " + t("step_target")
        )
        steps.append(
            "[OK] " + t("step_preview") if has_preview else "[  ] " + t("step_preview")
        )
        steps.append(t("step_draw"))
        bar = "  ->  ".join(steps)
        self._step_bar.setText(bar)

    def _show_shortcuts(self):
        QMessageBox.information(
            self,
            self.translations("shortcuts_title"),
            self.translations("shortcuts_content"),
        )

    def _show_about(self):
        QMessageBox.about(
            self, self.translations("about_title"), self.translations("about_content")
        )

    def _save_settings(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Settings", "", "JSON Files (*.json)"
        )
        if not path:
            return
        data = {
            "low": self.slider_low.value(),
            "high": self.slider_high.value(),
            "blur": self.slider_blur.value(),
            "clean": self.slider_clean.value(),
            "smooth": self.slider_smooth.value(),
            "merge_lines": self.slider_merge_lines.value(),
            "pixel_thresh": self.slider_pixel_thresh.value(),
            "spacing": self.slider_spacing.value(),
            "detail": self.slider_step.value(),
            "minlen": self.slider_minlen.value(),
            "thickness": self.slider_thickness.value(),
            "skip": self.slider_skip.value(),
            "bilateral": self.slider_bilateral.value(),
            "sharpen": self.slider_sharpen.value(),
            "upscale": self.slider_upscale.value(),
            "flow": self.slider_flow.value(),
            "light_angle": self.slider_light_angle.value(),
            "light_strength": self.slider_light_strength.value(),
            "offset_strength": self.slider_offset.value(),
            "load_size": self.slider_load_size.value(),
            "ai_threshold": self.slider_ai_threshold.value(),
            "ai_clean": self.slider_ai_clean.value(),
            "draw_mode": self._get_draw_mode_name(),
        }
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _get_draw_mode_name(self):
        for i, rb in enumerate(self.draw_mode_group.buttons()):
            if rb.isChecked():
                return ["edge", "smart", "outer", "pixel", "ai"][i]
        return "edge"

    def _get_draw_order(self):
        if self.rb_order_printer.isChecked():
            return "printer"
        if self.rb_order_rtol.isChecked():
            return "rtol"
        if self.rb_order_mixed.isChecked():
            return "mixed"
        return "normal"

    def _get_max_contours(self):
        if self.rb_detail_high.isChecked():
            return 4000
        if self.rb_detail_full.isChecked():
            return 0
        return 1500

    def _on_detail_changed(self):
        self._preview_timer.start(300)

    def _load_settings(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Settings", "", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            return
        self.slider_low.setValue(data.get("low", 50))
        self.slider_high.setValue(data.get("high", 150))
        self.slider_blur.setValue(data.get("blur", 3))
        self.slider_clean.setValue(data.get("clean", 0))
        self.slider_smooth.setValue(data.get("smooth", 0))
        self.slider_merge_lines.setValue(data.get("merge_lines", 0))
        self.slider_pixel_thresh.setValue(data.get("pixel_thresh", 180))
        self.slider_spacing.setValue(data.get("spacing", 1))
        self.slider_step.setValue(data.get("detail", 5))
        self.slider_minlen.setValue(data.get("minlen", 0))
        self.slider_thickness.setValue(data.get("thickness", 1))
        self.slider_skip.setValue(data.get("skip", 1))
        self.slider_bilateral.setValue(data.get("bilateral", 0))
        self.slider_sharpen.setValue(data.get("sharpen", 0))
        self.slider_upscale.setValue(data.get("upscale", 1))
        self.slider_flow.setValue(data.get("flow", 0))
        self.slider_light_angle.setValue(data.get("light_angle", 315))
        self.slider_light_strength.setValue(data.get("light_strength", 0))
        self.slider_offset.setValue(data.get("offset_strength", 0))
        self.slider_load_size.setValue(data.get("load_size", 2))
        self.slider_ai_threshold.setValue(data.get("ai_threshold", 128))
        self.slider_ai_clean.setValue(data.get("ai_clean", 1))

    def _space_toggle(self):
        if self.engine and self.engine.isRunning():
            self._toggle_drawing()
        elif not self.contour_paths:
            self._preview_edges()
        else:
            self._toggle_drawing()

    def _preview_wheel(self, event):
        if event.modifiers() & Qt.ControlModifier:
            self._zoom(10 if event.angleDelta().y() > 0 else -10)
        else:
            QLabel.wheelEvent(self.lbl_preview, event)

    def _zoom(self, delta):
        self._zoom_level = max(10, min(500, self._zoom_level + delta))
        self.slider_zoom.blockSignals(True)
        self.slider_zoom.setValue(self._zoom_level)
        self.slider_zoom.blockSignals(False)
        self._apply_zoom()

    def _on_zoom_slider(self, val):
        self._zoom_level = val
        self._apply_zoom()

    def _on_maxdim_changed(self, idx):
        vals = [0, 500, 750, 1000, 1500, 2000, 3000]
        px = vals[idx]
        lbl = "No limit" if px == 0 else f"{px}px"
        self.lbl_maxdim_val.setText(lbl)

    def _on_load_size_changed(self, idx):
        vals = [128, 256, 512, 1024, 2048]
        px = vals[idx]
        lbl = f"{px}px"
        self.lbl_load_size_val.setText(lbl)

    def _get_maxdim(self):
        vals = [0, 500, 750, 1000, 1500, 2000, 3000]
        return vals[self.slider_maxdim.value()]

    def _get_load_size(self):
        vals = [128, 256, 512, 1024, 2048]
        idx = self.slider_load_size.value()
        if idx < 0:
            idx = 0
        if idx >= len(vals):
            idx = len(vals) - 1
        return vals[idx]

    def _apply_zoom(self):
        img = self._displayed_image
        if img is not None:
            self.lbl_zoom.setText(f"{self._zoom_level}%")
            self._display_pixmap(img)

    def _on_lang_changed(self, idx):
        self._lang = "tr" if idx == 0 else "en"
        self.translations.set_language(self._lang)
        self._retranslate_ui()

    def _retranslate_ui(self):
        t = self.translations
        self.setWindowTitle(t("app_title"))
        self.target_group.setTitle(t("target"))
        self.btn_select_target.setText(t("select_target"))
        self.btn_load_image.setText(t("open_image"))
        self.btn_load_pdf.setText(t("open_pdf"))
        self.btn_paste.setText(t("paste"))
        self.edge_group.setTitle(t("edge_detection"))
        self.lbl_mode.setText(t("mode"))
        self.lbl_low.setText(t("low_threshold"))
        self.lbl_high.setText(t("high_threshold"))
        self.lbl_blur.setText(t("blur"))
        self.lbl_clean.setText(t("clean"))
        self.lbl_smooth.setText(t("smooth"))
        self.lbl_merge_lines.setText(t("merge_edges"))
        self.lbl_pixel_thresh.setText(t("pixel_threshold"))
        self.lbl_spacing.setText(t("spacing"))
        self.lbl_detail.setText(t("detail"))
        self.lbl_minlen.setText(t("min_length"))
        self.lbl_thickness.setText(t("thickness"))
        self.lbl_skip.setText(t("skip"))
        self.lbl_bilateral.setText(t("bilateral"))
        self.lbl_sharpen.setText(t("sharpen"))
        self.lbl_upscale.setText(t("upscale"))
        self.lbl_flow.setText(t("flow"))
        self.lbl_load_size.setText(t("load_size"))
        self.lbl_ai_threshold.setText(t("ai_threshold"))
        self.lbl_ai_clean.setText(t("ai_clean"))
        self.chk_ai_smart.setText(t("ai_smart"))
        self.chk_ai_smart.setToolTip(t("ai_smart_tooltip"))
        self.chk_thin.setText(t("thin"))
        self.chk_thin.setToolTip(t("thin_tooltip"))
        self.chk_adaptive.setText(t("adaptive"))
        self.chk_adaptive.setToolTip(t("adaptive_tooltip"))
        self.chk_single_line.setText(t("single_line"))
        self.chk_single_line.setToolTip(t("single_line_tooltip"))
        self.rb_ai.setText("AI")
        self.chk_ai_hybrid.setText(t("ai_hybrid"))
        self.chk_ai_hybrid.setToolTip(t("ai_hybrid_tooltip"))
        self.lbl_lang.setText(t("language"))
        self.btn_process.setText(t("process"))
        self.btn_preview.setText(t("preview_edges"))
        self.cb_preview.setText(t("live_preview"))
        self.btn_draw.setText(t("start_drawing"))
        self.chk_ibis.setText(t("smooth_draw"))
        self.btn_simulate.setText(t("simulate"))
        self.rb_order_normal.setText(t("order_normal"))
        self.rb_order_printer.setText(t("order_printer"))
        self.rb_order_rtol.setText(t("order_rtol"))
        self.rb_order_mixed.setText(t("order_mixed"))
        self.btn_save_settings.setText(t("save_settings"))
        self.btn_load_settings.setText(t("load_settings"))
        self.light_group.setTitle(t("light_shadow"))
        self.lbl_angle_lbl.setText(t("light_angle"))
        self.lbl_str_lbl.setText(t("light_strength"))
        self.lbl_off_lbl.setText(t("offset_pass"))
        self.lbl_recent.setText(t("recent"))
        self.btn_select_contours.setText(t("select_contours"))
        self.btn_glitch.setText(t("glitch_btn"))
        self.lbl_maxdim.setText(t("maxdim"))
        self.shadow_group.setTitle(t("shadow_fill"))
        self.chk_shadow_fill.setText(t("shadow_enable"))
        self.chk_shadow_fill.setToolTip(t("shadow_enable_tooltip"))
        self.lbl_shadow_thresh.setText(t("shadow_thresh"))
        self.lbl_shadow_thresh.setToolTip(t("shadow_thresh_tooltip"))
        self.lbl_shadow_spacing.setToolTip(t("shadow_spacing_tooltip"))
        self.lbl_shadow_spacing.setText(t("shadow_spacing"))
        self.lbl_light_info.setText("")
        self.combo_lang.setItemText(0, "Turkce")
        self.combo_lang.setItemText(1, "English")
        self._update_step_bar()

    def closeEvent(self, event):
        self._save_config()
        if self.engine and self.engine.isRunning():
            self.engine.stop()
            self.engine.quit()
            self.engine.wait(2000)
        self._preview_timer.stop()
        event.accept()
        QApplication.quit()

    def _load_config(self):
        p = _cfg_path()
        if not os.path.exists(p):
            return
        try:
            with open(p) as f:
                c = json.load(f)
            idx = 0 if c.get("lang", "tr") == "tr" else 1
            self.combo_lang.setCurrentIndex(idx)
            self._on_lang_changed(idx)
            recent = c.get("recent_files", [])
            if recent:
                self.recent_files = recent
                self._update_recent_combo()
        except Exception:
            pass

    def _save_config(self):
        try:
            c = {"lang": self._lang, "recent_files": self.recent_files[:10]}
            with open(_cfg_path(), "w") as f:
                json.dump(c, f, indent=2)
        except Exception:
            pass

    # ===== UI SETUP =====

    def _setup_ui(self):
        self.setStyleSheet("QWidget { background: #0d1117; color: #e6edf3; }")
        root = QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(8, 6, 8, 6)

        # Workflow bar
        self._step_bar = QLabel("")
        self._step_bar.setStyleSheet(
            "color: #58a6ff; font-size: 13px; padding: 4px 8px;"
        )
        root.addWidget(self._step_bar)

        # Splitter: sidebar + preview
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(4)

        # ── Sidebar ──
        sidebar = QWidget()
        sidebar.setMinimumWidth(280)
        sidebar.setMaximumWidth(380)
        layout = QVBoxLayout(sidebar)
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(sidebar)
        scroll.setFrameShape(QFrame.NoFrame)

        # ── Target Card ──
        self.target_group = QGroupBox()
        self.target_group.setStyleSheet(_card_style())
        tg = QGridLayout()
        tg.setContentsMargins(4, 2, 4, 2)
        tg.setSpacing(4)
        self.btn_select_target = QPushButton()
        self.btn_select_target.setStyleSheet(_btn_secondary_style())
        self.btn_select_target.clicked.connect(self._select_target)
        self.btn_select_target.setEnabled(False)
        tg.addWidget(self.btn_select_target, 0, 0, 1, 2)
        self.btn_load_image = QPushButton()
        self.btn_load_image.setStyleSheet(_btn_secondary_style())
        self.btn_load_image.clicked.connect(self._load_image)
        tg.addWidget(self.btn_load_image, 1, 0)
        self.btn_load_pdf = QPushButton()
        self.btn_load_pdf.setStyleSheet(_btn_secondary_style())
        self.btn_load_pdf.clicked.connect(self._load_pdf)
        tg.addWidget(self.btn_load_pdf, 1, 1)
        self.btn_paste = QPushButton()
        self.btn_paste.setStyleSheet(_btn_secondary_style())
        self.btn_paste.clicked.connect(self._paste_image)
        tg.addWidget(self.btn_paste, 2, 0, 1, 2)
        self.lbl_target = QLabel("")
        self.lbl_target.setStyleSheet("color: #8b949e; font-size: 11px; padding: 2px;")
        tg.addWidget(self.lbl_target, 3, 0, 1, 2)
        self.lbl_recent = QLabel()
        self.lbl_recent.setStyleSheet("color: #8b949e; font-size: 11px; padding: 2px;")
        tg.addWidget(self.lbl_recent, 4, 0)
        self.combo_recent = QComboBox()
        self.combo_recent.setStyleSheet(
            "QComboBox { background: #21262d; color: #e6edf3; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 2px 6px; font-size: 11px; } "
            "QComboBox::drop-down { border: none; } "
            "QComboBox QAbstractItemView { background: #161b22; color: #e6edf3; "
            "selection-background-color: #1f6feb; }"
        )
        self.combo_recent.currentIndexChanged.connect(self._on_recent_selected)
        tg.addWidget(self.combo_recent, 4, 1)

        self.target_group.setLayout(tg)
        layout.addWidget(self.target_group)

        # ── Edge Settings Card ──
        self.edge_group = QGroupBox()
        self.edge_group.setStyleSheet(_card_style())
        edge_layout = QGridLayout()
        edge_layout.setContentsMargins(4, 2, 4, 2)
        edge_layout.setSpacing(4)

        self.lbl_mode = QLabel()
        self.lbl_mode.setStyleSheet(_param_label_style())
        self.draw_mode_group = QButtonGroup(self)
        self.rb_edge = QRadioButton("Edge")
        self.rb_edge.setChecked(True)
        self.rb_pixel = QRadioButton("Pixel")
        self.rb_outer = QRadioButton("Outer")
        self.rb_smart = QRadioButton("Smart")
        self.rb_ai = QRadioButton("AI")
        for i, rb in enumerate([self.rb_edge, self.rb_pixel, self.rb_outer, self.rb_smart, self.rb_ai]):
            rb.setStyleSheet(
                "QRadioButton { color: #e6edf3; font-size: 12px; spacing: 3px; }"
            )
            self.draw_mode_group.addButton(rb, i)
        self.draw_mode_group.idClicked.connect(self._on_draw_mode_changed)
        mode_row = QHBoxLayout()
        mode_row.addWidget(self.rb_edge)
        mode_row.addWidget(self.rb_pixel)
        mode_row.addWidget(self.rb_outer)
        mode_row.addWidget(self.rb_smart)
        mode_row.addWidget(self.rb_ai)
        mode_row.addStretch()
        edge_layout.addWidget(self.lbl_mode, 0, 0)
        edge_layout.addLayout(mode_row, 0, 1, 1, 2)

        def _add_slider(
            edge_layout, lbl_attr, slider_attr, val_attr, row, low, high, default
        ):
            lbl = QLabel()
            lbl.setStyleSheet(_param_label_style())
            setattr(self, lbl_attr, lbl)
            sl = QSlider(Qt.Horizontal)
            sl.setStyleSheet(_slider_style())
            sl.setRange(low, high)
            sl.setValue(default)
            setattr(self, slider_attr, sl)
            vl = QLabel(str(default))
            vl.setStyleSheet(_val_label_style())
            vl.setFixedWidth(36)
            vl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            setattr(self, val_attr, vl)
            edge_layout.addWidget(lbl, row, 0)
            edge_layout.addWidget(sl, row, 1)
            edge_layout.addWidget(vl, row, 2)
            return lbl, sl, vl

        self.lbl_low, self.slider_low, self.lbl_low_val = _add_slider(
            edge_layout, "lbl_low", "slider_low", "lbl_low_val", 1, 1, 255, 50
        )
        self.lbl_high, self.slider_high, self.lbl_high_val = _add_slider(
            edge_layout, "lbl_high", "slider_high", "lbl_high_val", 2, 1, 255, 150
        )
        self.lbl_blur, self.slider_blur, self.lbl_blur_val = _add_slider(
            edge_layout, "lbl_blur", "slider_blur", "lbl_blur_val", 3, 0, 31, 5
        )
        self.lbl_clean, self.slider_clean, self.lbl_clean_val = _add_slider(
            edge_layout, "lbl_clean", "slider_clean", "lbl_clean_val", 4, 0, 40, 1
        )
        self.lbl_smooth, self.slider_smooth, self.lbl_smooth_val = _add_slider(
            edge_layout, "lbl_smooth", "slider_smooth", "lbl_smooth_val", 5, 0, 10, 0
        )
        self.lbl_merge_lines, self.slider_merge_lines, self.lbl_merge_val = _add_slider(
            edge_layout,
            "lbl_merge_lines",
            "slider_merge_lines",
            "lbl_merge_val",
            6,
            0,
            40,
            0,
        )
        self.lbl_pixel_thresh, self.slider_pixel_thresh, self.lbl_pixel_thresh_val = (
            _add_slider(
                edge_layout,
                "lbl_pixel_thresh",
                "slider_pixel_thresh",
                "lbl_pixel_thresh_val",
                7,
                0,
                255,
                180,
            )
        )
        self.lbl_spacing, self.slider_spacing, self.lbl_spacing_val = _add_slider(
            edge_layout, "lbl_spacing", "slider_spacing", "lbl_spacing_val", 8, 1, 10, 3
        )
        self.lbl_detail, self.slider_step, self.lbl_step_val = _add_slider(
            edge_layout, "lbl_detail", "slider_step", "lbl_step_val", 9, 1, 30, 5
        )
        self.lbl_minlen, self.slider_minlen, self.lbl_minlen_val = _add_slider(
            edge_layout, "lbl_minlen", "slider_minlen", "lbl_minlen_val", 10, 0, 200, 0
        )
        self.lbl_thickness, self.slider_thickness, self.lbl_thickness_val = _add_slider(
            edge_layout,
            "lbl_thickness",
            "slider_thickness",
            "lbl_thickness_val",
            11,
            1,
            10,
            1,
        )
        self.lbl_skip, self.slider_skip, self.lbl_skip_val = _add_slider(
            edge_layout, "lbl_skip", "slider_skip", "lbl_skip_val", 12, 0, 50, 1
        )
        self.lbl_bilateral, self.slider_bilateral, self.lbl_bilateral_val = _add_slider(
            edge_layout,
            "lbl_bilateral",
            "slider_bilateral",
            "lbl_bilateral_val",
            13,
            0,
            80,
            3,
        )
        self.lbl_sharpen, self.slider_sharpen, self.lbl_sharpen_val = _add_slider(
            edge_layout,
            "lbl_sharpen",
            "slider_sharpen",
            "lbl_sharpen_val",
            14,
            0,
            10,
            0,
        )
        self.lbl_upscale, self.slider_upscale, self.lbl_upscale_val = _add_slider(
            edge_layout, "lbl_upscale", "slider_upscale", "lbl_upscale_val", 15, 1, 4, 1
        )
        self.lbl_flow, self.slider_flow, self.lbl_flow_val = _add_slider(
            edge_layout, "lbl_flow", "slider_flow", "lbl_flow_val", 16, 0, 10, 0
        )

        self.chk_thin = QCheckBox("İncelt (Skeleton)")
        self.chk_thin.setStyleSheet("QCheckBox { color: #8b949e; font-size: 12px; spacing: 4px; }")
        self.chk_thin.setToolTip("Kenarları 1 piksele incelt — daha temiz çizim")
        edge_layout.addWidget(self.chk_thin, 17, 0, 1, 3)

        self.chk_adaptive = QCheckBox("Adaptif Eşik")
        self.chk_adaptive.setStyleSheet("QCheckBox { color: #8b949e; font-size: 12px; spacing: 4px; }")
        self.chk_adaptive.setToolTip("Bölgesel eşikleme — gölgeli bölgelerde daha iyi kenar çıkarımı")
        edge_layout.addWidget(self.chk_adaptive, 18, 0, 1, 3)

        self.chk_single_line = QCheckBox("Tek Çizgi")
        self.chk_single_line.setStyleSheet("QCheckBox { color: #8b949e; font-size: 12px; spacing: 4px; }")
        self.chk_single_line.setToolTip("Çift kenarları tek çizgiye indirge — daha temiz dış hat")
        edge_layout.addWidget(self.chk_single_line, 19, 0, 1, 3)

        self.lbl_load_size, self.slider_load_size, self.lbl_load_size_val = _add_slider(
            edge_layout, "lbl_load_size", "slider_load_size", "lbl_load_size_val", 20, 0, 4, 2
        )
        self.slider_load_size.valueChanged.connect(self._on_load_size_changed)

        self.lbl_ai_threshold, self.slider_ai_threshold, self.lbl_ai_threshold_val = _add_slider(
            edge_layout, "lbl_ai_threshold", "slider_ai_threshold", "lbl_ai_threshold_val", 20, 1, 255, 128
        )

        self.lbl_ai_clean, self.slider_ai_clean, self.lbl_ai_clean_val = _add_slider(
            edge_layout, "lbl_ai_clean", "slider_ai_clean", "lbl_ai_clean_val", 21, 0, 20, 1
        )

        self.chk_ai_smart = QCheckBox("Smart AI")
        self.chk_ai_smart.setStyleSheet("QCheckBox { color: #8b949e; font-size: 12px; spacing: 4px; }")
        self.chk_ai_smart.setToolTip("CLAHE kontrast + adaptif eşik — AI daha akıllı çizim çıkarır")
        edge_layout.addWidget(self.chk_ai_smart, 22, 0, 1, 3)

        self.chk_ai_hybrid = QCheckBox("Canny Polish")
        self.chk_ai_hybrid.setStyleSheet("QCheckBox { color: #8b949e; font-size: 12px; spacing: 4px; }")
        self.chk_ai_hybrid.setToolTip("AI çıktısını Canny ile temizle")
        edge_layout.addWidget(self.chk_ai_hybrid, 23, 0, 1, 3)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)
        self.btn_select_contours = QPushButton("Seç")
        self.btn_select_contours.setStyleSheet(_btn_primary_style())
        self.btn_select_contours.clicked.connect(self._open_contour_selector)
        btn_row.addWidget(self.btn_select_contours)
        self.btn_glitch = QPushButton()
        self.btn_glitch.setStyleSheet(_btn_secondary_style())
        self.btn_glitch.clicked.connect(self._analyze_glitches)
        btn_row.addWidget(self.btn_glitch)
        edge_layout.addLayout(btn_row, 24, 0, 1, 3)

        self.edge_group.setLayout(edge_layout)
        layout.addWidget(self.edge_group)

        # ── Process & Preview Card ──
        proc_group = QGroupBox()
        proc_group.setStyleSheet(_card_style())
        pg = QVBoxLayout(proc_group)
        pg.setContentsMargins(4, 2, 4, 2)
        pg.setSpacing(4)

        max_row = QHBoxLayout()
        self.lbl_maxdim = QLabel()
        self.lbl_maxdim.setStyleSheet(_param_label_style())
        self.slider_maxdim = QSlider(Qt.Horizontal)
        self.slider_maxdim.setStyleSheet(_slider_style())
        self.slider_maxdim.setRange(0, 6)
        self.slider_maxdim.setValue(3)
        self.lbl_maxdim_val = QLabel("1000px")
        self.lbl_maxdim_val.setStyleSheet(_val_label_style())
        self.lbl_maxdim_val.setFixedWidth(50)
        self.lbl_maxdim_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider_maxdim.valueChanged.connect(self._on_maxdim_changed)
        max_row.addWidget(self.lbl_maxdim)
        max_row.addWidget(self.slider_maxdim)
        max_row.addWidget(self.lbl_maxdim_val)
        pg.addLayout(max_row)

        preview_row = QHBoxLayout()
        self.btn_process = QPushButton()
        self.btn_process.setStyleSheet(_btn_primary_style())
        self.btn_process.clicked.connect(self._preview_edges)
        preview_row.addWidget(self.btn_process)

        self.btn_preview = QPushButton()
        self.btn_preview.setStyleSheet(_btn_secondary_style())
        self.btn_preview.clicked.connect(self._preview_edges)
        preview_row.addWidget(self.btn_preview)

        self.cb_preview = QCheckBox()
        self.cb_preview.setStyleSheet("QCheckBox { color: #8b949e; font-size: 11px; }")
        self.cb_preview.toggled.connect(
            lambda v: setattr(self, "_live_preview_active", v)
        )
        preview_row.addWidget(self.cb_preview)
        pg.addLayout(preview_row)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        self.btn_draw = QPushButton()
        self.btn_draw.setStyleSheet(_btn_primary_style())
        self.btn_draw.setMinimumHeight(36)
        self.btn_draw.setEnabled(False)
        self.btn_draw.clicked.connect(self._toggle_drawing)
        btn_row.addWidget(self.btn_draw)

        self.btn_simulate = QPushButton("▶ Simulate")
        self.btn_simulate.setStyleSheet(_btn_secondary_style())
        self.btn_simulate.setMinimumHeight(36)
        self.btn_simulate.setEnabled(False)
        self.btn_simulate.clicked.connect(self._toggle_simulation)
        btn_row.addWidget(self.btn_simulate)
        pg.addLayout(btn_row)

        self.chk_ibis = QCheckBox("Smooth Draw")
        self.chk_ibis.setStyleSheet("QCheckBox { color: #8b949e; font-size: 11px; }")
        self.chk_ibis.setToolTip("Her noktayı gönder, çizim atlamasın — IbisPaint ve diğer uygulamalar için")
        self.chk_ibis.setChecked(True)
        pg.addWidget(self.chk_ibis)

        order_row = QHBoxLayout()
        order_row.setContentsMargins(0, 0, 0, 0)
        self.rb_order_normal = QRadioButton("Normal")
        self.rb_order_printer = QRadioButton("Printer")
        self.rb_order_rtol = QRadioButton("R→L")
        self.rb_order_mixed = QRadioButton("Mixed")
        self.rb_order_normal.setChecked(True)
        self._order_group = QButtonGroup(self)
        style = "QRadioButton { color: #8b949e; font-size: 11px; spacing: 2px; }"
        for rb in (self.rb_order_normal, self.rb_order_printer, self.rb_order_rtol, self.rb_order_mixed):
            rb.setStyleSheet(style)
            self._order_group.addButton(rb)
        order_row.addWidget(self.rb_order_normal)
        order_row.addWidget(self.rb_order_printer)
        order_row.addWidget(self.rb_order_rtol)
        order_row.addWidget(self.rb_order_mixed)
        pg.addLayout(order_row)

        detail_row = QHBoxLayout()
        detail_row.setContentsMargins(0, 0, 0, 0)
        self.rb_detail_low = QRadioButton("Normal")
        self.rb_detail_high = QRadioButton("İyi")
        self.rb_detail_full = QRadioButton("Full")
        self.rb_detail_low.setChecked(True)
        self._detail_group = QButtonGroup(self)
        for rb in (self.rb_detail_low, self.rb_detail_high, self.rb_detail_full):
            rb.setStyleSheet(style)
            self._detail_group.addButton(rb)
            rb.toggled.connect(lambda checked, r=rb: checked and self._on_detail_changed())
        detail_row.addWidget(QLabel("Detay:"))
        detail_row.addWidget(self.rb_detail_low)
        detail_row.addWidget(self.rb_detail_high)
        detail_row.addWidget(self.rb_detail_full)
        pg.addLayout(detail_row)

        layout.addWidget(proc_group)

        # ── Light & Shadow Card ──
        self.light_group = QGroupBox()
        self.light_group.setStyleSheet(_card_style())
        lg = QGridLayout()
        lg.setContentsMargins(4, 2, 4, 2)
        lg.setSpacing(4)

        def _add_light_slider(lbl_text, attr_prefix, row, low, high, default):
            lbl = QLabel(lbl_text)
            lbl.setStyleSheet(_param_label_style())
            sl = QSlider(Qt.Horizontal)
            sl.setStyleSheet(_slider_style())
            sl.setRange(low, high)
            sl.setValue(default)
            vl = QLabel(str(default))
            vl.setStyleSheet(_val_label_style())
            vl.setFixedWidth(50)
            vl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            setattr(self, f"lbl_{attr_prefix}", lbl)
            setattr(self, f"slider_{attr_prefix}", sl)
            setattr(self, f"lbl_{attr_prefix}_val", vl)
            lg.addWidget(lbl, row, 0)
            lg.addWidget(sl, row, 1)
            lg.addWidget(vl, row, 2)
            return lbl, sl, vl

        self.lbl_angle_lbl, self.slider_light_angle, self.lbl_angle_val = (
            _add_light_slider("", "light_angle", 0, 0, 360, 315)
        )
        self.lbl_str_lbl, self.slider_light_strength, self.lbl_str_val = (
            _add_light_slider("", "light_strength", 1, 0, 10, 0)
        )
        self.lbl_off_lbl, self.slider_offset, self.lbl_off_val = _add_light_slider(
            "", "offset", 2, 0, 3, 0
        )

        self.lbl_light_info = QLabel("")
        self.lbl_light_info.setStyleSheet(
            "color: #8b949e; font-size: 11px; font-style: italic;"
        )
        self.lbl_light_info.setAlignment(Qt.AlignCenter)
        lg.addWidget(self.lbl_light_info, 3, 0, 1, 3)

        self.light_group.setLayout(lg)
        layout.addWidget(self.light_group)

        # ── Shadow Fill Card ──
        self.shadow_group = QGroupBox()
        self.shadow_group.setStyleSheet(_card_style())
        sg = QGridLayout()
        sg.setContentsMargins(4, 2, 4, 2)
        sg.setSpacing(4)

        def _add_shadow_slider(lbl_text, attr_prefix, row, low, high, default):
            lbl = QLabel(lbl_text)
            lbl.setStyleSheet(_param_label_style())
            sl = QSlider(Qt.Horizontal)
            sl.setStyleSheet(_slider_style())
            sl.setRange(low, high)
            sl.setValue(default)
            vl = QLabel(str(default))
            vl.setStyleSheet(_val_label_style())
            vl.setFixedWidth(50)
            vl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            setattr(self, f"lbl_{attr_prefix}", lbl)
            setattr(self, f"slider_{attr_prefix}", sl)
            setattr(self, f"lbl_{attr_prefix}_val", vl)
            sg.addWidget(lbl, row, 0)
            sg.addWidget(sl, row, 1)
            sg.addWidget(vl, row, 2)
            return lbl, sl, vl

        self.chk_shadow_fill = QCheckBox()
        self.chk_shadow_fill.setStyleSheet("color: #e6edf3; font-size: 12px;")
        sg.addWidget(self.chk_shadow_fill, 0, 0, 1, 3)

        self.lbl_shadow_thresh, self.slider_shadow_thresh, self.lbl_shadow_thresh_val = (
            _add_shadow_slider("", "shadow_thresh", 1, 0, 255, 80)
        )
        self.lbl_shadow_spacing, self.slider_shadow_spacing, self.lbl_shadow_spacing_val = (
            _add_shadow_slider("", "shadow_spacing", 2, 2, 30, 8)
        )

        self.shadow_group.setLayout(sg)
        layout.addWidget(self.shadow_group)
        self.chk_shadow_fill.toggled.connect(self._on_threshold_changed)

        # Connect shadow sliders to live preview
        for attr in [
            "slider_low",
            "slider_high",
            "slider_blur",
            "slider_clean",
            "slider_smooth",
            "slider_merge_lines",
            "slider_pixel_thresh",
            "slider_spacing",
            "slider_step",
            "slider_minlen",
            "slider_thickness",
            "slider_skip",
            "slider_bilateral",
            "slider_sharpen",
            "slider_upscale",
            "slider_flow",
            "slider_light_angle",
            "slider_light_strength",
            "slider_offset",
            "slider_shadow_thresh",
            "slider_shadow_spacing",
        ]:
            getattr(self, attr).valueChanged.connect(self._on_threshold_changed)

        for cb in (self.chk_thin, self.chk_adaptive, self.chk_single_line,
                    self.chk_ai_smart, self.chk_ai_hybrid):
            cb.toggled.connect(self._on_threshold_changed)

        # ── Progress & Status ──
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet(
            "QProgressBar::chunk { background: #58a6ff; border-radius: 4px; } "
            "QProgressBar { border: 1px solid #30363d; border-radius: 4px; "
            "text-align: center; color: #c9d1d9; background: #0d1117; height: 20px; }"
        )
        layout.addWidget(self.progress_bar)

        self.lbl_time = QLabel("")
        self.lbl_time.setStyleSheet("color: #8b949e; font-size: 13px; padding: 0;")
        self.lbl_time.setVisible(False)
        self.lbl_time.setAlignment(Qt.AlignCenter)
        self.lbl_time.mousePressEvent = lambda e: None
        layout.addWidget(self.lbl_time)

        # ── Bottom Bar ──
        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.lbl_zoom = QLabel("100%")
        self.lbl_zoom.setStyleSheet("color: #8b949e; font-size: 11px; min-width: 35px;")
        bar.addWidget(self.lbl_zoom)
        self.slider_zoom = QSlider(Qt.Horizontal)
        self.slider_zoom.setRange(10, 500)
        self.slider_zoom.setValue(100)
        self.slider_zoom.setFixedWidth(100)
        self.slider_zoom.valueChanged.connect(self._on_zoom_slider)
        self.slider_zoom.setStyleSheet(
            "QSlider::groove:horizontal { height: 4px; background: #30363d; border-radius: 2px; } "
            "QSlider::handle:horizontal { background: #58a6ff; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }"
        )
        bar.addWidget(self.slider_zoom)
        self.lbl_lang = QLabel()
        self.lbl_lang.setStyleSheet(_param_label_style())
        bar.addWidget(self.lbl_lang)
        self.combo_lang = QComboBox()
        self.combo_lang.addItems(["Turkce", "English"])
        self.combo_lang.currentIndexChanged.connect(self._on_lang_changed)
        self.combo_lang.setFixedWidth(100)
        self.combo_lang.setStyleSheet(
            "QComboBox { background: #21262d; color: #e6edf3; border: 1px solid #30363d; "
            "border-radius: 4px; padding: 3px 8px; font-size: 12px; } "
            "QComboBox::drop-down { border: none; } "
            "QComboBox QAbstractItemView { background: #161b22; color: #e6edf3; "
            "selection-background-color: #1f6feb; }"
        )
        bar.addWidget(self.combo_lang)
        self.btn_save_settings = QPushButton()
        self.btn_save_settings.setFixedWidth(52)
        self.btn_save_settings.setFixedHeight(26)
        self.btn_save_settings.setStyleSheet(_btn_secondary_style())
        self.btn_save_settings.clicked.connect(self._save_settings)
        bar.addWidget(self.btn_save_settings)
        self.btn_load_settings = QPushButton()
        self.btn_load_settings.setFixedWidth(52)
        self.btn_load_settings.setFixedHeight(26)
        self.btn_load_settings.setStyleSheet(_btn_secondary_style())
        self.btn_load_settings.clicked.connect(self._load_settings)
        bar.addWidget(self.btn_load_settings)
        self.lbl_status = QLabel("")
        self.lbl_status.setStyleSheet("color: #8b949e; font-size: 11px;")
        bar.addWidget(self.lbl_status, 1)
        bar.addStretch()
        layout.addLayout(bar)

        # ── Preview Area ──
        preview_scroll = QScrollArea()
        preview_scroll.setFrameShape(QFrame.NoFrame)
        preview_scroll.setWidgetResizable(False)
        preview_scroll.setAlignment(Qt.AlignCenter)
        self._preview_container = QWidget()
        self._preview_container.setStyleSheet("background: transparent;")
        preview_cl = QVBoxLayout(self._preview_container)
        preview_cl.setAlignment(Qt.AlignCenter)
        self.lbl_preview = QLabel("Load an image or select a region")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setStyleSheet("color: #484f58; font-size: 14px;")
        self.lbl_preview.wheelEvent = self._preview_wheel
        preview_cl.addWidget(self.lbl_preview)
        preview_scroll.setWidget(self._preview_container)
        splitter.addWidget(scroll)
        splitter.addWidget(preview_scroll)
        splitter.setSizes([320, 880])
        root.addWidget(splitter, 1)

        # Pixel controls start hidden; shown in _on_draw_mode_changed
        self._on_draw_mode_changed()

    # ===== SOURCE METHODS =====

    def _load_pdf(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open PDF", "", "PDF Files (*.pdf)")
        if not path:
            return
        import fitz

        self.pdf_path = path
        self.pdf_doc = fitz.open(path)
        self.pdf_page = 0
        self._render_pdf_page()
        self.source_mode = "pdf"
        self._add_recent_file(path)
        self._reset_edge_sliders()
        self._update_step_bar()

    def _render_pdf_page(self):
        if self.pdf_doc is None:
            return
        page = self.pdf_doc[self.pdf_page]
        mat = fitz.Matrix(2, 2)
        pix = page.get_pixmap(matrix=mat)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        self.pdf_image = arr
        self.orig_w, self.orig_h = pix.w, pix.h
        self._display_image(arr)
        self.btn_draw.setEnabled(True)
        self.btn_simulate.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self.btn_select_target.setEnabled(True)

    def _pdf_prev_page(self):
        if self.pdf_doc and self.pdf_page > 0:
            self.pdf_page -= 1
            self._render_pdf_page()

    def _pdf_next_page(self):
        if self.pdf_doc and self.pdf_page < len(self.pdf_doc) - 1:
            self.pdf_page += 1
            self._render_pdf_page()

    def _load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        if path:
            self._load_image_file(path)

    def _load_image_file(self, path):
        arr = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.critical(self, "Error", "Failed to load image")
            return
        self.loaded_image = img
        self.source_mode = "image"
        self.captured_image = None
        self.contour_paths = []
        self._scaled_paths = None
        self.path_light_values = None
        self._scaled_light_values = None
        self.orig_w, self.orig_h = img.shape[1], img.shape[0]
        self._display_image(img)
        self.btn_draw.setEnabled(True)
        self.btn_simulate.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self.btn_select_target.setEnabled(True)
        self._add_recent_file(path)
        self._reset_edge_sliders()
        self._update_step_bar()

    def _paste_image(self):
        try:
            from PySide6.QtGui import QGuiApplication

            clip = QGuiApplication.clipboard()
            pix = clip.pixmap()
            if pix.isNull():
                return
            arr = np.array(pix.toImage().constBits(), dtype=np.uint8).reshape(
                pix.height(), pix.width(), 4
            )
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        except Exception:
            self._load_image()
            return
        self.loaded_image = arr
        self.source_mode = "image"
        self.captured_image = None
        self.contour_paths = []
        self._scaled_paths = None
        self.path_light_values = None
        self._scaled_light_values = None
        self.orig_w, self.orig_h = arr.shape[1], arr.shape[0]
        self._display_image(arr)
        self.btn_draw.setEnabled(True)
        self.btn_simulate.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self.btn_select_target.setEnabled(True)
        self._reset_edge_sliders()
        self._update_step_bar()

    # ===== RESET =====

    def _reset_edge_sliders(self):
        """Reset all edge sliders to minimum (except low/high thresholds)."""
        self.slider_blur.setValue(0)
        self.slider_clean.setValue(0)
        self.slider_smooth.setValue(0)
        self.slider_merge_lines.setValue(0)
        self.slider_minlen.setValue(0)
        self.slider_skip.setValue(0)
        self.slider_bilateral.setValue(0)
        self.slider_sharpen.setValue(0)
        self.slider_flow.setValue(0)
        self.slider_light_strength.setValue(0)
        self.slider_offset.setValue(0)
        gc.collect()

    # ===== TARGET METHODS =====

    def _select_target(self):
        if hasattr(self, '_target_selector') and self._target_selector is not None:
            return
        self.showMinimized()
        self._target_selector = RegionSelector()
        self._target_selector.region_selected.connect(self._on_target_selected)
        self._target_selector.cancelled.connect(self._on_target_cancelled)
        self._target_selector.showFullScreen()

    def _on_target_selected(self, x, y, w, h):
        self.target_x, self.target_y, self.target_w, self.target_h = x, y, w, h
        self.lbl_target.setText(f"Target: {w}x{h} @ ({x},{y})")
        self._target_selector = None
        self.showNormal()
        self.activateWindow()
        if not self.contour_paths:
            self._preview_edges()

    def _on_target_cancelled(self):
        self._target_selector = None
        self.showNormal()
        self.activateWindow()

    # ===== PROCESSING =====

    def _compute_scaled_paths(self):
        if not self.contour_paths:
            return
        paths = self.contour_paths
        if self.target_w == 0 or self.target_h == 0:
            self._scaled_paths = paths
            self._scaled_light_values = self.path_light_values
            return
        src_w = self.orig_w
        src_h = self.orig_h
        if src_w == 0 or src_h == 0:
            src = (
                self.captured_image
                if self.captured_image is not None
                else self.loaded_image
            )
            if src is None:
                src = self.pdf_image
            if src is not None:
                src_h, src_w = src.shape[:2]
        scale = min(self.target_w / src_w, self.target_h / src_h)
        cw = int(src_w * scale)
        ch = int(src_h * scale)
        ox = self.target_x + (self.target_w - cw) // 2
        oy = self.target_y + (self.target_h - ch) // 2
        sx = int(self.region_x * scale)
        sy = int(self.region_y * scale)
        ox -= sx
        oy -= sy
        scaled = []
        for path in paths:
            sp = [(int(x * scale) + ox, int(y * scale) + oy) for x, y in path]
            scaled.append(sp)
        self._scaled_paths = scaled
        if self.path_light_values is not None:
            self._scaled_light_values = self.path_light_values

    def _simplify_for_drawing(self, paths, epsilon=0.1):
        if not paths:
            return paths
        simplified = []
        for p in paths:
            if len(p) < 3:
                simplified.append(p)
                continue
            arr = np.array(p, dtype=np.int32).reshape(-1, 1, 2)
            eps = epsilon * 0.01 * cv2.arcLength(arr, False)
            eps = max(eps, 0.3)
            result = cv2.approxPolyDP(arr, eps, False)
            simplified.append([(int(pt[0][0]), int(pt[0][1])) for pt in result])
        smoothed = self.optimizer.smooth_paths(simplified, iterations=1)
        return smoothed

    def _on_draw_mode_changed(self):
        mode = self._get_draw_mode_name()
        is_pixel = mode == "pixel"
        self.lbl_pixel_thresh.setVisible(is_pixel)
        self.slider_pixel_thresh.setVisible(is_pixel)
        self.lbl_pixel_thresh_val.setVisible(is_pixel)
        self.lbl_spacing.setVisible(is_pixel)
        self.slider_spacing.setVisible(is_pixel)
        self.lbl_spacing_val.setVisible(is_pixel)
        self.lbl_detail.setVisible(is_pixel)
        self.slider_step.setVisible(is_pixel)
        self.lbl_step_val.setVisible(is_pixel)
        is_ai = mode == "ai"
        self.lbl_load_size.setVisible(is_ai)
        self.slider_load_size.setVisible(is_ai)
        self.lbl_load_size_val.setVisible(is_ai)
        self.lbl_ai_threshold.setVisible(is_ai)
        self.slider_ai_threshold.setVisible(is_ai)
        self.lbl_ai_threshold_val.setVisible(is_ai)
        self.lbl_ai_clean.setVisible(is_ai)
        self.slider_ai_clean.setVisible(is_ai)
        self.lbl_ai_clean_val.setVisible(is_ai)
        self.chk_ai_smart.setVisible(is_ai)
        self.chk_ai_hybrid.setVisible(is_ai)
        show_canny = not is_ai
        self.lbl_low.setVisible(show_canny)
        self.slider_low.setVisible(show_canny)
        self.lbl_low_val.setVisible(show_canny)
        self.lbl_high.setVisible(show_canny)
        self.slider_high.setVisible(show_canny)
        self.lbl_high_val.setVisible(show_canny)
        self.lbl_blur.setVisible(show_canny)
        self.slider_blur.setVisible(show_canny)
        self.lbl_blur_val.setVisible(show_canny)
        self.lbl_clean.setVisible(show_canny)
        self.slider_clean.setVisible(show_canny)
        self.lbl_clean_val.setVisible(show_canny)
        self.lbl_merge_lines.setVisible(show_canny)
        self.slider_merge_lines.setVisible(show_canny)
        self.lbl_merge_val.setVisible(show_canny)
        self.lbl_bilateral.setVisible(show_canny)
        self.slider_bilateral.setVisible(show_canny)
        self.lbl_bilateral_val.setVisible(show_canny)
        self.lbl_sharpen.setVisible(show_canny)
        self.slider_sharpen.setVisible(show_canny)
        self.lbl_sharpen_val.setVisible(show_canny)
        self.lbl_upscale.setVisible(show_canny)
        self.slider_upscale.setVisible(show_canny)
        self.lbl_upscale_val.setVisible(show_canny)
        self.lbl_flow.setVisible(show_canny)
        self.slider_flow.setVisible(show_canny)
        self.lbl_flow_val.setVisible(show_canny)

    def _on_threshold_changed(self):
        for slider_attr, val_attr in [
            ("slider_low", "lbl_low_val"),
            ("slider_high", "lbl_high_val"),
            ("slider_blur", "lbl_blur_val"),
            ("slider_clean", "lbl_clean_val"),
            ("slider_smooth", "lbl_smooth_val"),
            ("slider_merge_lines", "lbl_merge_val"),
            ("slider_pixel_thresh", "lbl_pixel_thresh_val"),
            ("slider_spacing", "lbl_spacing_val"),
            ("slider_step", "lbl_step_val"),
            ("slider_minlen", "lbl_minlen_val"),
            ("slider_thickness", "lbl_thickness_val"),
            ("slider_skip", "lbl_skip_val"),
            ("slider_bilateral", "lbl_bilateral_val"),
            ("slider_sharpen", "lbl_sharpen_val"),
            ("slider_upscale", "lbl_upscale_val"),
            ("slider_flow", "lbl_flow_val"),
            ("slider_light_angle", "lbl_angle_val"),
            ("slider_light_strength", "lbl_str_val"),
            ("slider_offset", "lbl_off_val"),
            ("slider_shadow_thresh", "lbl_shadow_thresh_val"),
            ("slider_shadow_spacing", "lbl_shadow_spacing_val"),
        ]:
            sl = getattr(self, slider_attr)
            vl = getattr(self, val_attr)
            val = sl.value()
            if "angle" in val_attr:
                vl.setText(f"{val}°")
            else:
                vl.setText(str(val))
        if self._live_preview_active:
            self._preview_timer.start(200)

    def _analyze_glitches(self):
        if not self.contour_paths:
            QMessageBox.information(self, "Glitch Analysis", "No paths to analyze.")
            return
        total_pts = 0
        bad_segments = 0
        bad_angles = 0
        bad_jitter = 0
        worst_path = -1
        worst_score = 0
        highlighted = self.contour_paths
        for pi, path in enumerate(self.contour_paths):
            total_pts += len(path)
            if len(path) < 3:
                continue
            pts = np.array(path, dtype=np.float64)
            vecs = pts[1:] - pts[:-1]
            dists = np.sqrt((vecs * vecs).sum(axis=1))
            tiny = (dists < 1.5).sum()
            bad_jitter += tiny
            angles = []
            for i in range(1, len(path) - 1):
                v1 = pts[i] - pts[i - 1]
                v2 = pts[i + 1] - pts[i]
                n1 = np.linalg.norm(v1)
                n2 = np.linalg.norm(v2)
                if n1 < 0.5 or n2 < 0.5:
                    continue
                dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
                angle = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
                angles.append(angle)
                if angle > 60:
                    bad_angles += 1
            score = tiny * 2 + sum(1 for a in angles if a > 60)
            if score > worst_score:
                worst_score = score
                worst_path = pi
            bad_segments += sum(1 for a in angles if a > 45)

        msg = (
            f"Total paths: {len(self.contour_paths)}\n"
            f"Total points: {total_pts}\n"
            f"Tiny segments (<1.5px): {bad_jitter}\n"
            f"Sharp angles (>60°): {bad_angles}\n"
            f"Sharp segments (>45°): {bad_segments}\n"
        )
        if worst_score > 0:
            msg += f"\nWorst path #{worst_path} (score {worst_score})"
            msg += f"\nPoints: {len(self.contour_paths[worst_path])}"
        msg += "\n\nGlitch-free quality: "
        ratio = max(total_pts, 1)
        quality = (1 - (bad_jitter + bad_angles) / ratio) * 100
        msg += f"%{quality:.1f}"
        if quality < 60:
            msg += " (try increasing Clean or Skip slider)"
        elif quality < 80:
            msg += " (acceptable)"
        else:
            msg += " (good)"

        # Visualize: show problematic paths in red on preview
        if hasattr(self, '_displayed_image') and self._displayed_image is not None:
            canvas = self._displayed_image.copy()
            for pi, path in enumerate(self.contour_paths):
                color = (0, 0, 255) if pi == worst_path else (0, 255, 0)
                for j in range(len(path) - 1):
                    cv2.line(canvas, path[j], path[j + 1], color, 1)
            self._display_image(canvas)

        QMessageBox.information(self, "Glitch Analysis", msg)

    def _generate_shadow_hatch(self, img, threshold, spacing):
        """Generate hatch fill paths for dark/shadow regions.

        Thresholds the image, finds dark-region contours, then fills each
        with evenly-spaced horizontal lines clipped to the contour boundary.
        Returns a list of paths (each path = list of (x,y) tuples).
        """
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hatch_paths = []
        MAX_LINES = 10000
        line_count = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 10:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cnt_pts = cnt[:, 0, :]

            for sy in range(y, y + h, spacing):
                if line_count >= MAX_LINES:
                    break
                # collect all X where this scanline is inside the contour
                inside_x = []
                for sx in range(x, x + w):
                    if cv2.pointPolygonTest(cnt_pts, (float(sx), float(sy)), False) >= 0:
                        inside_x.append(sx)
                if not inside_x:
                    continue
                # group consecutive X's into run segments
                runs = []
                start = inside_x[0]
                for i in range(1, len(inside_x)):
                    if inside_x[i] != inside_x[i - 1] + 1:
                        runs.append((start, inside_x[i - 1]))
                        start = inside_x[i]
                runs.append((start, inside_x[-1]))
                # emit a hatch line for each run longer than spacing
                for x1, x2 in runs:
                    if x2 - x1 >= spacing:
                        hatch_paths.append([(x1, sy), (x2, sy)])
                        line_count += 1
                        if line_count >= MAX_LINES:
                            break
            if line_count >= MAX_LINES:
                break

        return hatch_paths

    def _update_live_preview(self):
        img = self._get_source_image()
        if img is None:
            return
        mode = self._get_draw_mode_name()
        if mode == "pixel":
            thresh = self.slider_pixel_thresh.value()
            spacing = self.slider_spacing.value()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, bin = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
            paths = self._compute_pixel_paths(
                bin, self.slider_step.value(), thresh, spacing
            )
            self.lbl_preview.clear()
            canvas = np.full((img.shape[0], img.shape[1], 3), 255, dtype=np.uint8)
            for path in paths:
                for i in range(len(path) - 1):
                    cv2.line(canvas, path[i], path[i + 1], (0, 0, 0), 1)
            self._display_image(canvas)
        else:
            self._preview_edges()

    # ===== PIXEL MODE =====

    def _get_source_image(self):
        if self.captured_image is not None:
            return self.captured_image
        if self.loaded_image is not None:
            return self.loaded_image
        if self.pdf_image is not None:
            return self.pdf_image
        return None

    def _get_active_tones(self):
        tones = []
        for cb, (lo, hi, _) in zip(self.tone_checkboxes, self.tone_bands):
            if cb.isChecked():
                tones.append((lo, hi))
        if not tones:
            tones = [(0, 256)]
        return tones

    def _compute_pixel_paths(self, img, detail_val, thresh, spacing=1):
        h, w = img.shape[:2] if len(img.shape) == 3 else img.shape
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        _, bin = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        paths = []
        step = max(1, int(detail_val))
        skip = self.slider_skip.value()
        minlen = self.slider_minlen.value()
        for y in range(0, h, step):
            for x in range(0, w, spacing):
                if bin[y, x] == 0:
                    segment = []
                else:
                    segment = []
                    cx, cy = x, y
                    while cx < w and cy < h and bin[cy, cx] > 0:
                        segment.append((cx, cy))
                        cx += step
                        cy += 0
                    if len(segment) >= minlen:
                        paths.append(segment)
        return paths

    def _filter_paths(self, paths):
        min_len = self.slider_minlen.value()
        return [p for p in paths if len(p) >= min_len]

    @staticmethod
    def _seg_intersects_rect(x1, y1, x2, y2, rx, ry, rw, rh):
        left, right = min(x1, x2), max(x1, x2)
        top, bottom = min(y1, y2), max(y1, y2)
        return not (right < rx or left > rx + rw or bottom < ry or top > ry + rh)

    @staticmethod
    def _point_in_ellipse(px, py, ex, ey, ew, eh):
        rx, ry = ew / 2, eh / 2
        cx, cy = ex + rx, ey + ry
        return ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1

    def _seg_intersects_ellipse(self, x1, y1, x2, y2, ex, ey, ew, eh):
        steps = max(int(abs(x2 - x1) + abs(y2 - y1)), 1)
        for i in range(steps + 1):
            t = i / steps
            px = x1 + (x2 - x1) * t
            py = y1 + (y2 - y1) * t
            if self._point_in_ellipse(int(px), int(py), ex, ey, ew, eh):
                return True
        return False

    @staticmethod
    def _point_in_polygon(px, py, pts):
        inside = False
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    def _seg_intersects_polygon(self, x1, y1, x2, y2, pts):
        steps = max(int(abs(x2 - x1) + abs(y2 - y1)), 1)
        for i in range(steps + 1):
            t = i / steps
            px = x1 + (x2 - x1) * t
            py = y1 + (y2 - y1) * t
            if self._point_in_polygon(int(px), int(py), pts):
                return True
        return False

    def _pixel_paths_to_image(self, paths, w, h):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        base_lw = self.slider_thickness.value()
        for path in paths:
            for i in range(len(path) - 1):
                cv2.line(img, path[i], path[i + 1], (0, 255, 0), base_lw)
        return img

    # ===== PREVIEW & DRAWING =====

    def _show_loading(self, text="Yükleniyor..."):
        self._loading._text = text
        self._loading.resize(self.size())
        self._loading.show()
        self._loading.raise_()
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()

    def _hide_loading(self):
        self._loading.hide()
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_loading'):
            self._loading.resize(self.size())

    def _toggle_simulation(self):
        if hasattr(self, '_sim_timer') and self._sim_timer and self._sim_timer.isActive():
            self._sim_stop = True
            self._sim_timer.stop()
            self._sim_timer = None
            self.btn_simulate.setText("▶ Simulate")
            self.progress_bar.setVisible(False)
            self.lbl_time.setVisible(False)
            return
        if not self.contour_paths:
            return
        src_w = self.orig_w
        src_h = self.orig_h
        if src_w == 0 or src_h == 0:
            img = self._get_source_image()
            if img is None:
                return
            src_h, src_w = img.shape[:2]
        self._sim_ink = np.zeros((src_h, src_w, 3), dtype=np.uint8)
        self._sim_paths = list(self.contour_paths)
        self._sim_path_idx = 0
        self._sim_pt_idx = 1
        self._sim_stop = False
        self._sim_skip = self.chk_ibis.isChecked()
        self._sim_lw = self.slider_thickness.value()
        self._sim_total_pts = sum(len(p) for p in self._sim_paths)
        self._sim_drawn_pts = 0
        self._sim_timer = QTimer(self)
        self._sim_timer.timeout.connect(self._simulate_step)
        self._sim_timer.start(1)
        self.btn_simulate.setText("■ Stop")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_time.setVisible(True)
        self.lbl_time.setText("Simulating...")

    def _simulate_step(self):
        if self._sim_stop or self._sim_path_idx >= len(self._sim_paths):
            if not self._sim_stop:
                self._display_image(self._sim_ink)
                self.progress_bar.setValue(100)
                self.lbl_time.setText("Simulation done")
            self._sim_timer.stop()
            self._sim_timer = None
            self.btn_simulate.setText("▶ Simulate")
            return

        path = self._sim_paths[self._sim_path_idx]
        if self._sim_pt_idx >= len(path):
            self._sim_path_idx += 1
            self._sim_pt_idx = 1
            self._sim_timer.setInterval(80)
            return

        i = self._sim_pt_idx
        p1 = path[i - 1]
        p2 = path[i]

        t = self._sim_path_idx / max(len(self._sim_paths) - 1, 1)
        r = int(255 * (1 - t))
        g = int(255 * t)
        color = (0, g, r)

        cv2.line(self._sim_ink, p1, p2, color, self._sim_lw)
        display = self._sim_ink.copy()
        cv2.circle(display, p2, 3, (255, 255, 255), -1)
        cv2.circle(display, p2, 5, (0, 0, 0), 1)
        self._display_image(display)

        self._sim_pt_idx += 1
        self._sim_drawn_pts += 1
        self.progress_bar.setValue(int(self._sim_drawn_pts / self._sim_total_pts * 100))

        if i + 1 < len(path):
            dx1 = p2[0] - p1[0]
            dy1 = p2[1] - p1[1]
            p3 = path[i + 1]
            dx2 = p3[0] - p2[0]
            dy2 = p3[1] - p2[1]
            m1 = math.hypot(dx1, dy1)
            m2 = math.hypot(dx2, dy2)
            if m1 > 0.5 and m2 > 0.5:
                dot = (dx1 * dx2 + dy1 * dy2) / (m1 * m2)
                angle = math.degrees(math.acos(max(-1, min(1, dot))))
            else:
                angle = 0
            if self._sim_skip:
                delay = self._smooth_delay(angle)
            else:
                delay = 0.004 if angle < 8 else 0.006 if angle < 20 else 0.015 if angle < 45 else 0.030 if angle < 90 else 0.050
            delay_ms = max(1, int(delay * 1000))
            self._sim_timer.setInterval(delay_ms)
        else:
            self._sim_timer.setInterval(1)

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

    def _preview_edges(self):
        if hasattr(self, '_preview_thread') and self._preview_thread and self._preview_thread.isRunning():
            return
        self._show_loading("Kenarlar hesaplanıyor...")
        self._preview_thread = PreviewThread(self)
        self._preview_thread.finished.connect(self._on_preview_done)
        self._preview_thread.error.connect(self._on_preview_error)
        self._preview_thread.progress.connect(self._loading.set_progress)
        self._preview_thread.start()

    def _on_preview_done(self, paths, light_values, canvas, mode):
        self._preview_thread = None
        self._display_image(canvas)
        self._hide_loading()
        self._update_step_bar()

    def _on_preview_error(self, msg):
        self._preview_thread = None
        self._hide_loading()
        QMessageBox.critical(self, "Preview Error", msg)

    def _display_image(self, cv_img):
        if cv_img is None:
            return
        self._displayed_image = cv_img
        self._display_pixmap(cv_img)

    def _display_pixmap(self, cv_img):
        h, w = cv_img.shape[:2]
        bytes_per_line = 3 * w
        qimg = QImage(cv_img.tobytes(), w, h, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pix = QPixmap.fromImage(qimg)
        if self._zoom_level != 100:
            nw = max(1, int(pix.width() * self._zoom_level / 100))
            nh = max(1, int(pix.height() * self._zoom_level / 100))
            pix = pix.scaled(nw, nh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.lbl_zoom.setText(f"{self._zoom_level}%")
        self.lbl_preview.setPixmap(pix)
        self._preview_container.setFixedSize(pix.size())

    def _update_preview_from_paths(self):
        if not self.contour_paths:
            return
        src_w = self.orig_w
        src_h = self.orig_h
        if src_w == 0 or src_h == 0:
            img = self._get_source_image()
            if img is None:
                return
            src_h, src_w = img.shape[:2]
        canvas = np.zeros((src_h, src_w, 3), dtype=np.uint8)
        strength = self.slider_light_strength.value()
        lv = (
            self.path_light_values
            if strength > 0 and self.path_light_values is not None
            else None
        )
        base_lw = self.slider_thickness.value()
        total = len(self.contour_paths)
        for i, path in enumerate(self.contour_paths):
            t = i / max(total - 1, 1)
            b = 0
            g = int(255 * t)
            r = int(255 * (1 - t))
            color = (b, g, r)
            lw = base_lw
            if lv is not None and i < len(lv) and lv[i]:
                avg_exp = sum(lv[i]) / len(lv[i])
                if avg_exp < 0.3:
                    lw = base_lw + 1
            for j in range(len(path) - 1):
                cv2.line(canvas, path[j], path[j + 1], color, lw)
        self._display_image(canvas)

    def _toggle_drawing(self):
        if hasattr(self, '_draw_timer') and self._draw_timer and self._draw_timer.isActive():
            self._draw_timer.stop()
            self._draw_timer = None
            self.btn_draw.setText("Start Drawing")
            self.lbl_time.setVisible(False)
            return

        if self.engine and self.engine.isRunning():
            self.engine.stop()
            self.engine.wait(5000)
            self.engine = None
            return

        if self.target_w == 0 or self.target_h == 0:
            QMessageBox.warning(self, "Warning", "Select a target area first")
            return

        self._compute_scaled_paths()
        paths = self._scaled_paths if self._scaled_paths is not None else self.contour_paths
        if not paths:
            QMessageBox.warning(self, "Warning", "No paths to draw")
            return
        paths = self._simplify_for_drawing(paths)

        lv = self.path_light_values if self.path_light_values is not None else None
        ls = self.slider_light_strength.value()
        os_val = self.slider_offset.value() if ls > 0 else 0

        hwnd = ctypes.windll.user32.WindowFromPoint(
            ctypes.wintypes.POINT(self.target_x + self.target_w // 2, self.target_y + self.target_h // 2)
        )
        smooth = self.chk_ibis.isChecked()
        self.engine = DrawingEngine(
            paths,
            line_width=self.slider_thickness.value(),
            smooth=smooth,
            light_values=lv,
            light_strength=ls,
            offset_strength=os_val,
            hwnd=hwnd,
        )
        self.engine.progress.connect(self._on_draw_progress)
        self.engine.finished.connect(self._on_draw_finished)
        self.engine.error.connect(self._on_draw_error)

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_time.setVisible(True)
        self.lbl_time.setText("Starting in 3...")
        self.btn_draw.setText("Stop")

        self.showMinimized()
        QThread.msleep(100)
        self._draw_countdown = 3
        self._draw_timer = QTimer(self)
        self._draw_timer.timeout.connect(self._on_draw_countdown)
        self._draw_timer.start(1000)

    def _on_draw_countdown(self):
        self._draw_countdown -= 1
        if self._draw_countdown > 0:
            self.lbl_time.setText(f"Starting in {self._draw_countdown}...")
        else:
            self._draw_timer.stop()
            self._draw_timer = None
            self.lbl_time.setText("Drawing...")
            self.engine.start()

    def _on_draw_progress(self, value):
        self.progress_bar.setValue(value)

    @staticmethod
    def _fmt_time(secs):
        m, s = divmod(int(secs), 60)
        return f"{m}:{s:02d}"

    def _on_draw_error(self, msg):
        self._bring_to_front()
        QMessageBox.critical(self, "Drawing Error", msg)

    def _on_draw_finished(self):
        self.progress_bar.setValue(100)
        self.lbl_time.setText("Drawing complete!")
        self.btn_draw.setText("Start Drawing")
        self._bring_to_front()

    def _bring_to_front(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    # ===== RECENT FILES =====

    def _add_recent_file(self, path):
        if path in self.recent_files:
            self.recent_files.remove(path)
        self.recent_files.insert(0, path)
        self.recent_files = self.recent_files[:10]
        self._update_recent_combo()

    def _update_recent_combo(self):
        self.combo_recent.blockSignals(True)
        self.combo_recent.clear()
        for path in self.recent_files:
            self.combo_recent.addItem(os.path.basename(path), path)
        self.combo_recent.blockSignals(False)

    def _on_recent_selected(self, idx):
        if idx < 0 or idx >= len(self.recent_files):
            return
        path = self.recent_files[idx]
        if os.path.exists(path):
            self._load_image_file(path)
        else:
            QMessageBox.warning(self, "Warning", "File not found")
            self.recent_files.pop(idx)
            self._update_recent_combo()

    # ===== MASK & CONTOUR =====

    def _open_contour_selector(self):
        if not self.contour_paths:
            QMessageBox.warning(self, "Warning", "Preview edges first")
            return
        img = self._get_source_image()
        if img is None:
            return
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        contours = [np.array(p, dtype=np.int32).reshape(-1, 1, 2) for p in self.contour_paths]
        dialog = ContourSelector(gray, contours, parent=self)
        if dialog.exec() == QDialog.Accepted:
            new_contours = dialog.get_contours()
            sel = set(dialog.get_selected())
            keep = [c for i, c in enumerate(new_contours) if i not in sel]
            self.contour_paths = [
                [(int(pt[0][0]), int(pt[0][1])) for pt in c]
                for c in keep
            ]
            if self.path_light_values is not None:
                old_lv = self.path_light_values
                self.path_light_values = [
                    old_lv[i] for i, c in enumerate(new_contours)
                    if i not in sel and i < len(old_lv)
                ]
            self._update_preview_from_paths()
            self._update_step_bar()

    def _reset_draw_button(self):
        self.btn_draw.setText("Start Drawing")
        self.btn_draw.setEnabled(True)
        self.drawing_thread = None
