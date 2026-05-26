from PySide6.QtWidgets import QWidget, QApplication
from PySide6.QtCore import Qt, QRect, Signal
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QGuiApplication


class RegionSelector(QWidget):
    region_selected = Signal(int, int, int, int)
    cancelled = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)

        screen = QGuiApplication.primaryScreen()
        self._dpr = screen.devicePixelRatio()

        self.start_point = None
        self.end_point = None
        self.drawing = False

        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def _to_physical(self, x, y):
        return int(x * self._dpr), int(y * self._dpr)

    def mousePressEvent(self, event):
        p = event.globalPosition().toPoint()
        self.start_point = p
        self.end_point = p
        self.drawing = True
        self.update()
        event.accept()

    def mouseMoveEvent(self, event):
        if self.drawing:
            self.end_point = event.globalPosition().toPoint()
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if not self.drawing or self.start_point is None:
            event.accept()
            return
        self.drawing = False
        self.end_point = event.globalPosition().toPoint()
        x1 = min(self.start_point.x(), self.end_point.x())
        y1 = min(self.start_point.y(), self.end_point.y())
        x2 = max(self.start_point.x(), self.end_point.x())
        y2 = max(self.start_point.y(), self.end_point.y())
        w = x2 - x1
        h = y2 - y1
        if w > 5 and h > 5:
            px, py = self._to_physical(x1, y1)
            pw = int(w * self._dpr)
            ph = int(h * self._dpr)
            self.region_selected.emit(px, py, pw, ph)
        self.close()
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.cancelled.emit()
            self.close()
        event.accept()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        dim_color = QColor(0, 0, 0, 60)

        if self.start_point is not None and self.end_point is not None:
            rect = QRect(self.start_point, self.end_point).normalized()
            dim = QBrush(dim_color)

            painter.fillRect(0, 0, self.width(), rect.top(), dim)
            painter.fillRect(0, rect.bottom(), self.width(), self.height() - rect.bottom(), dim)
            painter.fillRect(0, rect.top(), rect.left(), rect.height(), dim)
            painter.fillRect(rect.right(), rect.top(), self.width() - rect.right(), rect.height(), dim)

            painter.setPen(QPen(QColor(255, 50, 50), 2))
            painter.setBrush(QBrush(QColor(255, 255, 255, 20)))
            painter.drawRect(rect)

            handle_size = 6
            painter.setBrush(QBrush(QColor(255, 50, 50)))
            for pt in [rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()]:
                painter.drawRect(QRect(pt.x() - handle_size // 2, pt.y() - handle_size // 2, handle_size, handle_size))

            painter.setPen(QPen(QColor(255, 255, 255)))
            f = painter.font()
            f.setPointSize(11)
            painter.setFont(f)
            painter.drawText(rect.left() + 4, rect.top() - 8, f"{rect.width()} x {rect.height()}")
        else:
            dim = QBrush(dim_color)
            painter.fillRect(self.rect(), dim)
            f = painter.font()
            f.setPointSize(16)
            painter.setFont(f)
            painter.setPen(QPen(QColor(255, 255, 255, 200)))
            painter.drawText(self.rect(), Qt.AlignCenter, "Click and drag to select a region\nPress ESC to cancel")
