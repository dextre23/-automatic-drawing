from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QWidget, QButtonGroup
from PySide6.QtCore import Qt, QRect, QPoint, Signal
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QPixmap, QImage, QPainterPath, QPolygonF


class MaskEditor(QDialog):
    mask_changed = Signal()

    def __init__(self, source_image=None, image_shape=None, parent=None, tr=None):
        super().__init__(parent)
        self.setWindowTitle("Drawing Mask Editor")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.resize(800, 600)

        self._tr = tr or (lambda k: k)
        self._image = source_image
        self._shape = image_shape
        self._pixmap = None
        self._excluded = []
        self._scale = 1.0
        self._mode = "rect"

        self._build_ui()

        if self._image is not None:
            self._update_pixmap()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        lbl_mode = QLabel(self._tr("mask_mode"))
        lbl_mode.setStyleSheet("color: #8b949e; font-size: 11px;")
        mode_row.addWidget(lbl_mode)

        self._mode_group = QButtonGroup(self)
        self._btn_rect = QPushButton(self._tr("mask_rect"))
        self._btn_rect.setCheckable(True)
        self._btn_rect.setChecked(True)
        self._btn_circle = QPushButton(self._tr("mask_circle"))
        self._btn_circle.setCheckable(True)
        self._btn_freehand = QPushButton(self._tr("mask_freehand"))
        self._btn_freehand.setCheckable(True)

        btn_style = """
            QPushButton { background: #333; color: #ccc; border: 1px solid #555; padding: 4px 12px; border-radius: 4px; }
            QPushButton:checked { background: #2d7d2d; color: white; border-color: #3a9a3a; font-weight: bold; }
            QPushButton:hover { background: #444; }
        """
        for b in (self._btn_rect, self._btn_circle, self._btn_freehand):
            b.setStyleSheet(btn_style)
            b.setCursor(Qt.PointingHandCursor)
            mode_row.addWidget(b)

        self._mode_group.addButton(self._btn_rect, 0)
        self._mode_group.addButton(self._btn_circle, 1)
        self._mode_group.addButton(self._btn_freehand, 2)
        self._mode_group.idClicked.connect(self._set_mode)

        mode_row.addStretch()
        layout.addLayout(mode_row)

        self._view = MaskView(self)
        self._view.setStyleSheet("background: #1e1e1e; border: 1px solid #333;")
        self._view.mask_added.connect(self._add_excluded)
        self._view.setMinimumSize(400, 300)
        layout.addWidget(self._view, 1)

        info = QHBoxLayout()
        self._lbl_info = QLabel(self._tr("mask_info"))
        self._lbl_info.setStyleSheet("color: #8b949e; font-size: 11px;")
        info.addWidget(self._lbl_info, 1)

        self._lbl_count = QLabel("")
        self._lbl_count.setStyleSheet("color: #8b949e; font-size: 11px;")
        info.addWidget(self._lbl_count)

        self._btn_clear = QPushButton(self._tr("mask_clear"))
        self._btn_clear.setStyleSheet("""
            QPushButton { background: #333; color: #f0f0f0; border: 1px solid #555;
                          padding: 5px 14px; border-radius: 4px; }
            QPushButton:hover { background: #444; border-color: #777; }
        """)
        self._btn_clear.clicked.connect(self._clear_mask)
        info.addWidget(self._btn_clear)

        self._btn_close = QPushButton(self._tr("mask_done"))
        self._btn_close.setStyleSheet("""
            QPushButton { background: #2d7d2d; color: white; border: none;
                          padding: 5px 14px; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background: #3a9a3a; }
        """)
        self._btn_close.clicked.connect(self.accept)
        info.addWidget(self._btn_close)

        layout.addLayout(info)
        self._update_count()

    def _set_mode(self, mode_id):
        self._mode = ["rect", "circle", "freehand"][mode_id]
        self._view._mode = self._mode

    def set_mode(self, mode_name):
        if mode_name in ("rect", "circle", "freehand"):
            btn = [self._btn_rect, self._btn_circle, self._btn_freehand][["rect", "circle", "freehand"].index(mode_name)]
            btn.setChecked(True)
            self._mode = mode_name
            self._view._mode = mode_name

    def set_image(self, img):
        self._image = img
        self._excluded = []
        self._update_pixmap()
        self._view._shapes = []
        self._view._pixmap = self._pixmap
        self._view._scale = self._scale
        self._view.update()
        self._update_count()

    def _update_pixmap(self):
        if self._image is None:
            return
        h, w = self._image.shape[:2] if hasattr(self._image, 'shape') else (self._shape or (0, 0))
        if w == 0 or h == 0:
            return
        view_w = self._view.width() - 4
        view_h = self._view.height() - 4
        if view_w <= 0 or view_h <= 0:
            view_w, view_h = 780, 560
        self._scale = min(view_w / w, view_h / h)
        disp_w = int(w * self._scale)
        disp_h = int(h * self._scale)
        data = self._image.tobytes()
        if len(self._image.shape) == 3:
            qimg = QImage(data, w, h, 3 * w, QImage.Format_RGB888).rgbSwapped()
        else:
            qimg = QImage(data, w, h, w, QImage.Format_Grayscale8)
        self._pixmap = QPixmap.fromImage(qimg).scaled(disp_w, disp_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._view._pixmap = self._pixmap
        self._view._scale = self._scale
        self._view.update()

    def _add_excluded(self, item):
        self._excluded.append(item)
        self.mask_changed.emit()
        self._update_count()

    def _clear_mask(self):
        self._excluded = []
        self._view._shapes = []
        self._view.update()
        self.mask_changed.emit()
        self._update_count()

    def _update_count(self):
        n = len(self._excluded)
        txt = self._tr("mask_count").format(n)
        self._lbl_count.setText(txt)

    def get_mask(self):
        return list(self._excluded)

    def set_mask(self, items):
        self._excluded = list(items)
        shapes = []
        for item in items:
            if item[0] == "freehand":
                _, pts = item
                poly = QPolygonF()
                for x, y in pts:
                    poly.append(QPoint(int(x * self._scale), int(y * self._scale)))
                shapes.append(("freehand", poly))
            elif item[0] == "circle":
                _, x, y, w, h = item
                shapes.append(("circle", QRect(
                    int(x * self._scale), int(y * self._scale),
                    int(w * self._scale), int(h * self._scale)
                )))
            else:
                _, x, y, w, h = item
                shapes.append(("rect", QRect(
                    int(x * self._scale), int(y * self._scale),
                    int(w * self._scale), int(h * self._scale)
                )))
        self._view._shapes = shapes
        self._view.update()
        self._update_count()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._image is not None:
            self._update_pixmap()


class MaskView(QWidget):
    mask_added = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = None
        self._scale = 1.0
        self._shapes = []
        self._drawing = False
        self._start = None
        self._current = None
        self._mode = "rect"
        self._freehand_pts = []
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

    def _img_coords(self, pos):
        px = (self.width() - self._pixmap.width()) // 2 if self._pixmap else 0
        py = (self.height() - self._pixmap.height()) // 2 if self._pixmap else 0
        return int(pos.x() - px), int(pos.y() - py)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1e1e1e"))

        if self._pixmap:
            px = (self.width() - self._pixmap.width()) // 2
            py = (self.height() - self._pixmap.height()) // 2
            painter.drawPixmap(px, py, self._pixmap)

            pen_red = QPen(QColor(255, 0, 0, 80), 2)
            brush_red = QBrush(QColor(255, 0, 0, 40))
            painter.setBrush(brush_red)

            for shape_type, data in self._shapes:
                if shape_type == "rect":
                    r = data
                    painter.setPen(pen_red)
                    painter.drawRoundedRect(px + r.x(), py + r.y(), r.width(), r.height(), 3, 3)
                elif shape_type == "circle":
                    r = data
                    painter.setPen(pen_red)
                    painter.drawEllipse(px + r.x(), py + r.y(), r.width(), r.height())
                elif shape_type == "freehand":
                    poly = data
                    painter.setPen(QPen(QColor(255, 0, 0, 80), 2))
                    painter.setBrush(QBrush(QColor(255, 0, 0, 25)))
                    offset_poly = QPolygonF()
                    for p in poly:
                        offset_poly.append(QPoint(px + int(p.x()), py + int(p.y())))
                    painter.drawPolygon(offset_poly)

            painter.setPen(QPen(QColor(255, 50, 50, 200), 2, Qt.DashLine))
            painter.setBrush(QBrush(QColor(255, 0, 0, 30)))

            if self._drawing and self._start and self._current:
                sx = px + min(self._start.x(), self._current.x())
                sy = py + min(self._start.y(), self._current.y())
                sw = abs(self._current.x() - self._start.x())
                sh = abs(self._current.y() - self._start.y())

                if self._mode == "circle":
                    cx = px + (self._start.x() + self._current.x()) // 2
                    cy = py + (self._start.y() + self._current.y()) // 2
                    painter.drawEllipse(cx, cy, sw // 2, sh // 2)
                elif self._mode == "freehand":
                    offset_pts = []
                    for p in self._freehand_pts:
                        offset_pts.append(QPoint(px + int(p.x()), py + int(p.y())))
                    if len(offset_pts) > 1:
                        for i in range(len(offset_pts) - 1):
                            painter.drawLine(offset_pts[i], offset_pts[i + 1])
                else:
                    painter.drawRoundedRect(sx, sy, sw, sh, 3, 3)

        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._pixmap:
            img_x, img_y = self._img_coords(event.position())
            if 0 <= img_x < self._pixmap.width() and 0 <= img_y < self._pixmap.height():
                self._drawing = True
                self._start = QPoint(img_x, img_y)
                self._current = QPoint(img_x, img_y)
                if self._mode == "freehand":
                    self._freehand_pts = [QPoint(img_x, img_y)]

    def mouseMoveEvent(self, event):
        if self._drawing and self._pixmap:
            img_x, img_y = self._img_coords(event.position())
            self._current = QPoint(
                max(0, min(img_x, self._pixmap.width())),
                max(0, min(img_y, self._pixmap.height()))
            )
            if self._mode == "freehand":
                self._freehand_pts.append(QPoint(self._current))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False

            if self._mode == "freehand" and len(self._freehand_pts) >= 3:
                pts_view = [(int(p.x()), int(p.y())) for p in self._freehand_pts]
                scaled = [(int(x / self._scale), int(y / self._scale)) for x, y in pts_view]
                poly = QPolygonF()
                for x, y in pts_view:
                    poly.append(QPoint(x, y))
                self._shapes.append(("freehand", poly))
                self.mask_added.emit(("freehand", scaled))
            elif self._start and self._current:
                x = min(self._start.x(), self._current.x())
                y = min(self._start.y(), self._current.y())
                w = abs(self._current.x() - self._start.x())
                h = abs(self._current.y() - self._start.y())
                if w >= 3 or h >= 3:
                    qr = QRect(x, y, w, h)
                    rx = int(x / self._scale)
                    ry = int(y / self._scale)
                    rw = int(w / self._scale)
                    rh = int(h / self._scale)
                    if self._mode == "circle":
                        self._shapes.append(("circle", qr))
                        self.mask_added.emit(("circle", rx, ry, rw, rh))
                    else:
                        self._shapes.append(("rect", qr))
                        self.mask_added.emit(("rect", rx, ry, rw, rh))

            self._start = None
            self._current = None
            self._freehand_pts = []
            self.update()
