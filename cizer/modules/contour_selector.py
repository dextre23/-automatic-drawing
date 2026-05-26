from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QWidget, QButtonGroup, QSplitter,
    QListWidget, QListWidgetItem, QAbstractItemView, QCheckBox,
)
from PySide6.QtCore import Qt, QPoint, QRect, Signal, QTimer
from PySide6.QtGui import (
    QPainter, QColor, QPen, QBrush, QPixmap, QImage,
    QFont, QPolygonF, QMouseEvent, QWheelEvent,
)
import numpy as np
import cv2


class ContourSelector(QDialog):
    def __init__(self, image, contours, offset_x=0, offset_y=0, parent=None, shape_mode=None):
        super().__init__(parent)
        self.setWindowTitle("Contour Editor — Select / Delete / Reorder")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.resize(1000, 700)

        self._image = image
        self._contours = contours[:]
        self._original = contours[:]
        self._offset_x = offset_x
        self._offset_y = offset_y
        self._scale = 1.0
        self._zoom = 1.0
        self._pan_x = 0
        self._pan_y = 0
        self._dragging = False
        self._drag_start = None
        self._hover_idx = -1
        self._shape_mode = shape_mode

        self._build_ui()
        self._update_list()
        self._render_preview()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        # ── Mode selector row ──
        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        lbl = QLabel("Select:")
        lbl.setStyleSheet("color: #8b949e; font-size: 10px;")
        mode_row.addWidget(lbl)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        modes = [("Click", None), ("Rect", "rect"), ("Circle", "circle"), ("Free", "freehand")]
        btn_style = (
            "QPushButton { background: #333; color: #ccc; border: 1px solid #555; "
            "border-radius: 3px; padding: 3px 10px; font-size: 10px; }"
            "QPushButton:checked { background: #2d5f7d; color: #fff; border-color: #4a8fad; font-weight: bold; }"
            "QPushButton:hover { background: #444; }"
        )
        self._mode_btns = {}
        mode_tooltips = {
            None: "Click contours to toggle on/off. Delete removes checked ones.",
            "rect": "Drag rectangle to select contours inside it",
            "circle": "Drag circle to select contours inside it",
            "freehand": "Draw freehand shape to select contours inside it",
        }
        for i, (label, mode_val) in enumerate(modes):
            btn = QPushButton(label)
            btn.setCheckable(True)
            if (self._shape_mode is None and mode_val is None) or self._shape_mode == mode_val:
                btn.setChecked(True)
            btn.setStyleSheet(btn_style)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(mode_tooltips.get(mode_val, ""))
            self._mode_group.addButton(btn, i)
            self._mode_btns[mode_val] = btn
            mode_row.addWidget(btn)
        self._mode_group.buttonClicked.connect(self._on_mode_changed)
        mode_row.addStretch()
        layout.addLayout(mode_row)

        # ── Splitter: list | preview ──
        splitter = QSplitter(Qt.Horizontal)

        # Left: contour list
        list_panel = QWidget()
        list_layout = QVBoxLayout(list_panel)
        list_layout.setContentsMargins(0, 0, 4, 0)
        list_layout.setSpacing(4)

        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self._list.setStyleSheet(
            "QListWidget { background: #161b22; border: 1px solid #30363d; "
            "color: #c9d1d9; font-size: 11px; }"
            "QListWidget::item:selected { background: #1f6feb; color: #fff; }"
            "QListWidget::item:hover { background: #1c2128; }"
        )
        self._list.itemClicked.connect(self._on_list_click)
        list_layout.addWidget(QLabel("Contours (click to toggle):"), 0)
        list_layout.addWidget(self._list, 1)

        btn_list_row = QHBoxLayout()
        btn_list_row.setSpacing(4)

        self._btn_delete = QPushButton("Delete Selected")
        self._btn_delete.setStyleSheet(
            "QPushButton { background: #8b1a1a; color: #fff; border: 1px solid #b33; "
            "padding: 4px 10px; border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background: #a32a2a; }"
        )
        self._btn_delete.clicked.connect(self._delete_selected)
        btn_list_row.addWidget(self._btn_delete)

        self._btn_invert = QPushButton("Invert")
        self._btn_invert.setStyleSheet(
            "QPushButton { background: #333; color: #ccc; border: 1px solid #555; "
            "padding: 4px 10px; border-radius: 3px; font-size: 10px; }"
            "QPushButton:hover { background: #444; }"
        )
        self._btn_invert.clicked.connect(self._invert_selection)
        btn_list_row.addWidget(self._btn_invert)

        list_layout.addLayout(btn_list_row)
        splitter.addWidget(list_panel)

        # Right: preview view
        self._view = ContourView(mode=self._shape_mode)
        self._view.setStyleSheet("background: #1e1e1e; border: 1px solid #333;")
        self._view.setMinimumSize(400, 300)
        self._view.contour_toggled.connect(self._toggle_contour)
        self._view.shape_selected.connect(self._on_shape_selected)
        self._view.zoom_changed.connect(self._on_zoom_changed)
        splitter.addWidget(self._view)

        splitter.setSizes([200, 800])
        layout.addWidget(splitter, 1)

        # ── Bottom info row ──
        info = QHBoxLayout()
        self._lbl_info = QLabel(
            "Click=seç, Ctrl+Click=ekle/kaldır, Shift+Click=aralık seç. "
            "İşaretliler Done'da silinir. Scroll=zoom, Orta tuş=pan."
        )
        self._lbl_info.setStyleSheet("color: #8b949e; font-size: 11px;")
        info.addWidget(self._lbl_info, 1)

        self._btn_all = QPushButton("Select All")
        self._btn_all.setStyleSheet(_btn_small())
        self._btn_all.clicked.connect(self._select_all)
        info.addWidget(self._btn_all)

        self._btn_none = QPushButton("Deselect All")
        self._btn_none.setStyleSheet(_btn_small())
        self._btn_none.clicked.connect(self._deselect_all)
        info.addWidget(self._btn_none)

        self._btn_done = QPushButton("Done")
        self._btn_done.setStyleSheet(
            "QPushButton { background: #2d7d2d; color: white; border: none; "
            "padding: 5px 16px; border-radius: 4px; font-weight: bold; }"
            "QPushButton:hover { background: #3a9a3a; }"
        )
        self._btn_done.clicked.connect(self.accept)
        info.addWidget(self._btn_done)

        self._count_label = QLabel("")
        self._count_label.setStyleSheet("color: #8b949e; font-size: 11px;")
        info.addWidget(self._count_label)

        layout.addLayout(info)
        self._update_count()

    def _on_mode_changed(self, btn):
        modes = [None, "rect", "circle", "freehand"]
        mode_id = self._mode_group.id(btn)
        self._shape_mode = modes[mode_id]
        self._view.set_mode(self._shape_mode)
        self._lbl_info.setText(
            "Shape modu: şekil içindeki konturları seç."
            if self._shape_mode else
            "Tıkla=seç, Ctrl+tıkla=ekle/kaldır, Shift+tıkla=aralık. İşaretliler Done'da silinir."
        )

    def _on_zoom_changed(self, zoom):
        self._zoom = zoom
        self._render_preview()

    def _update_list(self):
        self._list.blockSignals(True)
        self._list.clear()
        for i, cnt in enumerate(self._contours):
            area = cv2.contourArea(cnt)
            peri = cv2.arcLength(cnt, True)
            item = QListWidgetItem(f"#{i}  area={area:.0f}  len={peri:.0f}")
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if self._view._get_selected_state(i) else Qt.Unchecked)
            item.setData(Qt.UserRole, i)
            item.setForeground(QColor("#c9d1d9"))
            if i == self._hover_idx:
                item.setBackground(QColor("#1f6feb"))
            self._list.addItem(item)
        self._list.blockSignals(False)

    def _on_list_click(self, item):
        idx = item.data(Qt.UserRole)
        if idx is not None:
            self._toggle_contour(idx)

    def _render_preview(self):
        if self._image is None or not self._contours:
            return
        h, w = self._image.shape[:2]
        colored = cv2.cvtColor(self._image, cv2.COLOR_GRAY2BGR) if len(self._image.shape) == 2 else self._image.copy()
        overlay = colored.copy()

        for idx, cnt in enumerate(self._contours):
            sel = self._view._get_selected_state(idx)
            if idx == self._hover_idx:
                cv2.drawContours(overlay, [cnt], -1, (0, 255, 255), cv2.FILLED)
                cv2.drawContours(overlay, [cnt], -1, (0, 255, 255), 2)
            elif sel:
                cv2.drawContours(overlay, [cnt], -1, (0, 0, 200), cv2.FILLED)
                cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), 2)
            else:
                cv2.drawContours(overlay, [cnt], -1, (60, 60, 60), cv2.FILLED)
                cv2.drawContours(overlay, [cnt], -1, (100, 100, 100), 1)

        colored = cv2.addWeighted(colored, 0.55, overlay, 0.45, 0)

        # Draw hover/selected index labels
        for idx, cnt in enumerate(self._contours):
            sel = self._view._get_selected_state(idx)
            if idx == self._hover_idx or sel:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.putText(colored, str(idx), (cx - 4, cy + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        view_w = self._view.width() - 4
        view_h = self._view.height() - 4
        if view_w <= 0 or view_h <= 0:
            view_w, view_h = 960, 600

        base_scale = min(view_w / w, view_h / h, 2.0)
        self._scale = base_scale * self._zoom
        disp_w = int(w * self._scale)
        disp_h = int(h * self._scale)

        colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        qimg = QImage(colored_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg).scaled(disp_w, disp_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._view.set_pixmap(self._pixmap, self._scale, self._contours, self._pan_x, self._pan_y)

    def _toggle_contour(self, idx):
        if 0 <= idx < len(self._contours):
            self._last_click_idx = idx
            self._view._toggle_sel(idx)
            self._render_preview()
            self._update_list()
            self._update_count()

    def _select_in_shape(self, shape_mask):
        h, w = shape_mask.shape[:2]
        for idx, cnt in enumerate(self._contours):
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, cv2.FILLED)
            if cv2.bitwise_and(mask, shape_mask).sum() > 0:
                self._view._set_sel(idx, True)
            else:
                self._view._set_sel(idx, False)

    def _on_shape_selected(self, pts, mode):
        if self._image is None:
            return
        h, w = self._image.shape[:2]
        shape_mask = np.zeros((h, w), dtype=np.uint8)
        if mode == "rect" and len(pts) >= 2:
            x1, y1 = pts[0]
            x2, y2 = pts[1]
            x1, y1 = int(x1 / self._scale), int(y1 / self._scale)
            x2, y2 = int(x2 / self._scale), int(y2 / self._scale)
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            cv2.rectangle(shape_mask, (x1, y1), (x2, y2), 255, cv2.FILLED)
        elif mode == "circle" and len(pts) >= 2:
            x1, y1 = pts[0]
            x2, y2 = pts[1]
            x1, y1 = int(x1 / self._scale), int(y1 / self._scale)
            x2, y2 = int(x2 / self._scale), int(y2 / self._scale)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            rx, ry = abs(x2 - x1) // 2, abs(y2 - y1) // 2
            cv2.ellipse(shape_mask, (cx, cy), (max(rx, 1), max(ry, 1)), 0, 0, 360, 255, cv2.FILLED)
        elif mode == "freehand" and len(pts) >= 3:
            scaled = np.array([(int(x / self._scale), int(y / self._scale)) for x, y in pts], dtype=np.int32)
            cv2.fillPoly(shape_mask, [scaled], 255)
        self._select_in_shape(shape_mask)
        self._render_preview()
        self._update_list()
        self._update_count()

    def _delete_selected(self):
        keep = []
        for i in range(len(self._contours)):
            if not self._view._get_selected_state(i):
                keep.append(self._contours[i])
        removed = len(self._contours) - len(keep)
        if removed == 0:
            return
        self._contours = keep
        self._view._reset_sel(len(self._contours))
        self._render_preview()
        self._update_list()
        self._update_count()
        self._lbl_info.setText(f"Deleted {removed} contour(s)")

    def _invert_selection(self):
        for i in range(len(self._contours)):
            self._view._toggle_sel(i)
        self._render_preview()
        self._update_list()
        self._update_count()

    def _select_all(self):
        for i in range(len(self._contours)):
            self._view._set_sel(i, True)
        self._render_preview()
        self._update_list()
        self._update_count()

    def _deselect_all(self):
        for i in range(len(self._contours)):
            self._view._set_sel(i, False)
        self._render_preview()
        self._update_list()
        self._update_count()

    def _update_count(self):
        c = sum(1 for i in range(len(self._contours)) if self._view._get_selected_state(i))
        self._count_label.setText(f"{c}/{len(self._contours)} selected")

    def get_selected(self):
        return [i for i in range(len(self._contours)) if self._view._get_selected_state(i)]

    def get_contours(self):
        return self._contours[:]

    def _on_hover_changed(self, idx):
        self._hover_idx = idx
        self._update_list()
        self._render_preview()

    def _select_only(self, idx):
        self._last_click_idx = idx
        for i in range(len(self._contours)):
            self._view._set_sel(i, i == idx)
        self._render_preview()
        self._update_list()
        self._update_count()

    def _shift_select_to(self, idx):
        last_idx = getattr(self, '_last_click_idx', 0)
        lo, hi = min(last_idx, idx), max(last_idx, idx)
        for i in range(len(self._contours)):
            if lo <= i <= hi:
                self._view._set_sel(i, True)
        self._render_preview()
        self._update_list()
        self._update_count()

    def _on_list_click(self, item):
        idx = item.data(Qt.UserRole)
        if idx is not None:
            from PySide6.QtWidgets import QApplication
            mods = QApplication.keyboardModifiers()
            if mods & Qt.ControlModifier:
                self._toggle_contour(idx)
            elif mods & Qt.ShiftModifier:
                self._shift_select_to(idx)
            else:
                self._select_only(idx)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._image is not None:
            self._render_preview()


class ContourView(QWidget):
    contour_toggled = Signal(int)
    shape_selected = Signal(list, object)
    zoom_changed = Signal(float)

    def __init__(self, parent=None, mode=None):
        super().__init__(parent)
        self._pixmap = None
        self._scale = 1.0
        self._contours = []
        self._selected = []
        self._pan_x = 0
        self._pan_y = 0
        self._mode = mode
        self._drawing = False
        self._start = None
        self._current = None
        self._freehand_pts = []
        self._zoom = 1.0
        self._pan_dragging = False
        self._pan_start = None
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)

    def _reset_sel(self, n):
        self._selected = [True] * n

    def _get_selected_state(self, idx):
        if idx < len(self._selected):
            return self._selected[idx]
        return True

    def _set_sel(self, idx, val):
        if idx < len(self._selected):
            self._selected[idx] = val

    def _toggle_sel(self, idx):
        if idx < len(self._selected):
            self._selected[idx] = not self._selected[idx]

    def set_mode(self, mode):
        self._mode = mode
        self._drawing = False
        self._start = None
        self._current = None
        self._freehand_pts = []
        if mode:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.PointingHandCursor)
        self.update()

    def set_pixmap(self, pixmap, scale, contours, pan_x, pan_y):
        self._pixmap = pixmap
        self._scale = scale
        self._contours = contours
        self._pan_x = pan_x
        self._pan_y = pan_y
        if len(self._selected) != len(contours):
            self._selected = [True] * len(contours)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#1e1e1e"))
        if self._pixmap:
            px = (self.width() - self._pixmap.width()) // 2 + self._pan_x
            py = (self.height() - self._pixmap.height()) // 2 + self._pan_y
            painter.drawPixmap(px, py, self._pixmap)

            if self._drawing and self._start and self._current:
                sx = px + min(self._start.x(), self._current.x())
                sy = py + min(self._start.y(), self._current.y())
                sw = abs(self._current.x() - self._start.x())
                sh = abs(self._current.y() - self._start.y())
                painter.setPen(QPen(QColor(0, 200, 255, 200), 2, Qt.DashLine))
                painter.setBrush(QBrush(QColor(0, 200, 255, 30)))
                if self._mode == "circle":
                    cx = px + (self._start.x() + self._current.x()) // 2
                    cy = py + (self._start.y() + self._current.y()) // 2
                    painter.drawEllipse(cx, cy, sw // 2, sh // 2)
                elif self._mode == "freehand":
                    offset_pts = [QPoint(px + int(p.x()), py + int(p.y())) for p in self._freehand_pts]
                    if len(offset_pts) > 1:
                        for i in range(len(offset_pts) - 1):
                            painter.drawLine(offset_pts[i], offset_pts[i + 1])
                else:
                    painter.drawRoundedRect(sx, sy, sw, sh, 3, 3)
        painter.end()

    def _view_to_img(self, pos):
        if not self._pixmap:
            return None
        px = (self.width() - self._pixmap.width()) // 2 + self._pan_x
        py = (self.height() - self._pixmap.height()) // 2 + self._pan_y
        return int(pos.x() - px), int(pos.y() - py)

    def _get_contour_at(self, pos):
        if not self._pixmap or not self._contours:
            return -1
        px = (self.width() - self._pixmap.width()) // 2 + self._pan_x
        py = (self.height() - self._pixmap.height()) // 2 + self._pan_y
        img_x = (pos.x() - px) / self._scale
        img_y = (pos.y() - py) / self._scale
        if img_x < 0 or img_y < 0:
            return -1
        img_w = self._pixmap.width() / self._scale
        img_h = self._pixmap.height() / self._scale
        if img_x >= img_w or img_y >= img_h:
            return -1
        pt = (int(img_x), int(img_y))
        best_idx = -1
        best_dist = 12
        for idx, cnt in enumerate(self._contours):
            d = cv2.pointPolygonTest(cnt, pt, True)
            if d >= 0:
                return idx
            if abs(d) < best_dist:
                best_dist = abs(d)
                best_idx = idx
        return best_idx

    def wheelEvent(self, event: QWheelEvent):
        delta = event.angleDelta().y()
        if delta > 0:
            self._zoom = min(self._zoom * 1.15, 10.0)
        else:
            self._zoom = max(self._zoom / 1.15, 0.2)
        self.zoom_changed.emit(self._zoom)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            if self._mode:
                vx, vy = self._view_to_img(event.position())
                if vx is not None:
                    self._drawing = True
                    self._start = QPoint(vx, vy)
                    self._current = QPoint(vx, vy)
                    if self._mode == "freehand":
                        self._freehand_pts = [QPoint(vx, vy)]
            else:
                idx = self._get_contour_at(event.position().toPoint())
                if idx >= 0:
                    mods = event.modifiers()
                    if mods & Qt.ControlModifier:
                        self.contour_toggled.emit(idx)
                    elif mods & Qt.ShiftModifier:
                        parent = self.parent()
                        while parent and not hasattr(parent, '_shift_select_to'):
                            parent = parent.parent()
                        if parent:
                            parent._shift_select_to(idx)
                    else:
                        parent = self.parent()
                        while parent and not hasattr(parent, '_select_only'):
                            parent = parent.parent()
                        if parent:
                            parent._select_only(idx)
        elif event.button() == Qt.MiddleButton:
            self._pan_dragging = True
            self._pan_start = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._pan_dragging:
            dx = event.position().x() - self._pan_start.x()
            dy = event.position().y() - self._pan_start.y()
            self._pan_x += dx
            self._pan_y += dy
            self._pan_start = event.position().toPoint()
            self.update()
            return
        if not self._mode:
            idx = self._get_contour_at(event.position().toPoint())
            old = getattr(self, '_hover_idx', -1)
            self._hover_idx = idx
            if idx != old:
                parent = self.parent()
                while parent and not hasattr(parent, '_on_hover_changed'):
                    parent = parent.parent()
                if parent:
                    parent._on_hover_changed(idx)
            self.update()
        if self._drawing and self._pixmap:
            vx, vy = self._view_to_img(event.position())
            if vx is not None:
                self._current = QPoint(
                    max(0, min(vx, int(self._pixmap.width() / self._scale))),
                    max(0, min(vy, int(self._pixmap.height() / self._scale)))
                )
                if self._mode == "freehand":
                    self._freehand_pts.append(QPoint(self._current))
                self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MiddleButton:
            self._pan_dragging = False
            self.setCursor(Qt.CrossCursor if self._mode else Qt.PointingHandCursor)
            return
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            if self._mode == "freehand" and len(self._freehand_pts) >= 3:
                pts = [(int(p.x()), int(p.y())) for p in self._freehand_pts]
                self.shape_selected.emit(pts, "freehand")
            elif self._start and self._current:
                w = abs(self._current.x() - self._start.x())
                h = abs(self._current.y() - self._start.y())
                if w >= 3 or h >= 3:
                    pts = [(int(self._start.x()), int(self._start.y())),
                           (int(self._current.x()), int(self._current.y()))]
                    self.shape_selected.emit(pts, self._mode or "rect")
            self._start = None
            self._current = None
            self._freehand_pts = []
            self.update()


def _btn_small():
    return (
        "QPushButton { background: #333; color: #ccc; border: 1px solid #555; "
        "padding: 4px 10px; border-radius: 3px; font-size: 10px; }"
        "QPushButton:hover { background: #444; }"
    )
