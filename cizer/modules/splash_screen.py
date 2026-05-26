import os
import sys
from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEnginePage


SPLASH_W = 520
SPLASH_H = 400


class SplashPage(QWebEnginePage):
    start_requested = Signal()

    def acceptNavigationRequest(self, url, nav_type, is_main_frame):
        if url.toString() == "app://start":
            self.start_requested.emit()
            return False
        return super().acceptNavigationRequest(url, nav_type, is_main_frame)


class SplashScreen(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setStyleSheet("background: transparent;")

        self.resize(SPLASH_W, SPLASH_H)
        screen = QGuiApplication.primaryScreen().geometry()
        self.move((screen.width() - SPLASH_W) // 2, (screen.height() - SPLASH_H) // 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._web = QWebEngineView(self)
        self._web.setStyleSheet("background: transparent; border: none;")
        self._web.setAttribute(Qt.WA_TranslucentBackground)
        self._page = SplashPage(self._web)
        self._page.start_requested.connect(self._on_start)
        self._web.setPage(self._page)

        html = self._build_html()
        self._page.setHtml(html)

        layout.addWidget(self._web)

        self._close_pending = False

    def _build_html(self):
        return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&amp;display=swap');

  * {{ margin: 0; padding: 0; box-sizing: border-box; }}

  body {{
    width: {SPLASH_W}px;
    height: {SPLASH_H}px;
    background: radial-gradient(ellipse at 50% 0%, #1a2332 0%, #0d1117 100%);
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    user-select: none;
    border-radius: 16px;
  }}

  .orb {{
    position: absolute;
    width: 280px;
    height: 280px;
    border-radius: 50%;
    filter: blur(80px);
    pointer-events: none;
  }}
  .orb-1 {{
    top: -60px; left: -40px;
    background: rgba(45, 125, 45, 0.25);
    animation: float1 6s ease-in-out infinite;
  }}
  .orb-2 {{
    bottom: -80px; right: -60px;
    background: rgba(30, 100, 180, 0.20);
    animation: float2 8s ease-in-out infinite;
  }}
  @keyframes float1 {{
    0%, 100% {{ transform: translate(0, 0); }}
    50% {{ transform: translate(30px, 20px); }}
  }}
  @keyframes float2 {{
    0%, 100% {{ transform: translate(0, 0); }}
    50% {{ transform: translate(-20px, -30px); }}
  }}

  .content {{
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }}

  .icon {{
    width: 64px;
    height: 64px;
    border: 2px solid #2d7d2d;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 4px;
    background: rgba(45, 125, 45, 0.08);
  }}
  .icon svg {{ width: 36px; height: 36px; fill: #4caf50; }}

  .title {{
    font-size: 40px;
    font-weight: 700;
    color: #e6edf3;
    letter-spacing: 6px;
  }}
  .title span {{ color: #4caf50; }}

  .subtitle {{
    font-size: 13px;
    color: #8b949e;
    font-weight: 300;
    letter-spacing: 1px;
  }}

  .divider {{
    width: 120px;
    height: 1px;
    background: linear-gradient(90deg, transparent, #2d7d2d, transparent);
    margin: 12px 0;
  }}

  #loading-section {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
  }}

  .spinner {{
    width: 28px;
    height: 28px;
    border: 2px solid #2d7d2d;
    border-top-color: transparent;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }}
  @keyframes spin {{
    to {{ transform: rotate(360deg); }}
  }}

  .loading-text {{
    font-size: 13px;
    color: #8b949e;
    font-weight: 300;
  }}

  #start-section {{
    display: none;
    flex-direction: column;
    align-items: center;
    gap: 8px;
  }}

  .start-btn {{
    padding: 12px 44px;
    font-size: 16px;
    font-weight: 600;
    color: #fff;
    background: linear-gradient(135deg, #2d7d2d, #4caf50);
    border: none;
    border-radius: 8px;
    cursor: pointer;
    letter-spacing: 1px;
    transition: transform 0.15s, box-shadow 0.15s;
    box-shadow: 0 4px 20px rgba(45, 125, 45, 0.35);
  }}
  .start-btn:hover {{
    transform: translateY(-1px);
    box-shadow: 0 6px 28px rgba(45, 125, 45, 0.5);
  }}
  .start-btn:active {{
    transform: translateY(0);
  }}

  .version {{
    font-size: 11px;
    color: #484f58;
    position: absolute;
    bottom: 14px;
    right: 18px;
  }}
</style>
</head>
<body>
  <div class="orb orb-1"></div>
  <div class="orb orb-2"></div>

  <div class="content">
    <div class="icon">
      <svg viewBox="0 0 24 24"><path d="M3 17.25V21h3.75L17.81 9.94l-3.75-3.75L3 17.25zM20.71 7.04a1 1 0 0 0 0-1.41l-2.34-2.34a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75 1.83-1.83z"/></svg>
    </div>
    <div class="title"><span>Ç</span>izer</div>
    <div class="subtitle">Otomatik Çizim Aracı</div>
    <div class="divider"></div>

    <div id="loading-section">
      <div class="spinner"></div>
      <div class="loading-text">Yükleniyor...</div>
    </div>

    <div id="start-section">
      <button class="start-btn" onclick="window.location.href='app://start'">Başla</button>
      <div style="font-size:11px;color:#484f58;margin-top:4px;">Ana ekranı açmak için tıkla</div>
    </div>
  </div>

  <div class="version">v1.3a</div>

  <script>
    setTimeout(function() {{
      document.getElementById('loading-section').style.display = 'none';
      document.getElementById('start-section').style.display = 'flex';
    }}, 1800);
  </script>
</body>
</html>"""

    def _on_start(self):
        self._close_pending = True
        self.parent_start_requested.emit()

    parent_start_requested = Signal()

    def set_progress(self, value):
        pass

    def close_splash(self):
        if not self._close_pending:
            self._close_pending = True
        self.close()

    def closeEvent(self, event):
        self._web.deleteLater()
        super().closeEvent(event)
