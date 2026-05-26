import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'cizer'))
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPalette, QColor
from PySide6.QtWidgets import QApplication
from ui.main_window import MainWindow
from modules.splash_screen import SplashScreen


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Cizer")
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Highlight, QColor(100, 150, 255))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)

    splash = SplashScreen()
    splash.show()
    app.processEvents()

    def on_start():
        splash.parent_start_requested.disconnect(on_start)
        window = MainWindow()
        window.showMaximized()
        window.raise_()
        window.activateWindow()
        QTimer.singleShot(200, splash.close_splash)

    splash.parent_start_requested.connect(on_start)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
