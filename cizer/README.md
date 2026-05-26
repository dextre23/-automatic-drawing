# Cizer Alpha — AI-Powered Edge-to-Drawing Tool

**Cizer** converts images into contour line art and simulates mouse drawing in any painting app (IbisPaint, Paint, Photoshop, etc.). Uses AI edge detection (Anime2Sketch) + OpenCV for real-time preview and customizable drawing.

---

## Features

- **AI Edge Detection** — CLAHE-enhanced Anime2Sketch, optional Canny polish
- **Smart AI** — adaptive threshold + CLAHE + Canny hybrid
- **Multiple edge modes** — Canny, Adaptive, Pixel scan
- **Contour Editor** — select/delete/reorder paths before drawing
- **Drawing Simulation** — point-by-point mouse automation with configurable speed
- **Live Preview** — see edges before drawing, adjust all parameters in real-time
- **Path Optimization** — Normal / Printer / R→L / Mixed ordering
- **Smooth Draw** — angle-adaptive delays for clean lines
- **Light & Shadow** — directional hatching based on light angle
- **Single Line mode** — merge double Canny edges into clean single strokes
- **4 Detail Levels** — Normal / High / Full contour complexity
- **C++ Native Engine** — QPC high-precision sleep + direct SendInput for smoother drawing

## Quick Start

```bash
pip install PySide6 opencv-python mss pyautogui pynput numpy Pillow PyMuPDF
pip install torch torchvision kornia  # for AI mode
python main.py
```

Download AI weights to `cizer/weights/netG.pth` (from Anime2Sketch releases).

## Requirements

- Python 3.10+
- Windows (mouse simulation uses Win32 API)
- Optional: CUDA-capable GPU for faster AI inference

## Building EXE

```bash
cd cizer
pyinstaller Cizer.spec
```

---

# Cizer Alpha — Yapay Zeka Destekli Çizim Aracı

**Cizer** fotoğrafları çizgi sanatına dönüştürür ve fare simülasyonuyla herhangi bir boyama uygulamasında (IbisPaint, Paint, Photoshop vb.) otomatik çizer. AI kenar tespiti (Anime2Sketch) + OpenCV ile gerçek zamanlı önizleme ve özelleştirilebilir çizim.

## Özellikler

- **AI Kenar Tespiti** — CLAHE güçlendirmeli Anime2Sketch, isteğe bağlı Canny düzeltme
- **Akıllı AI** — adaptif eşik + CLAHE + Canny hibrit
- **Çoklu kenar modu** — Canny, Adaptif, Piksel tarama
- **Kontur Düzenleyici** — çizimden önce yol seç/sil/yeniden sırala
- **Çizim Simülasyonu** — nokta nokta fare otomasyonu, ayarlanabilir hız
- **Canlı Önizleme** — çizmeden önce kenarları gör, tüm parametreleri anında ayarla
- **Yol Optimizasyonu** — Normal / Yazıcı / Sağ→Sol / Karışık sıralama
- **Düzgün Çizim** — açıya göre uyarlanan gecikmelerle temiz çizgi
- **Işık & Gölge** — ışık açısına göre yönlü tarama
- **Tek Çizgi Modu** — çift Canny kenarlarını tek çizgide birleştir
- **4 Detay Seviyesi** — Normal / İyi / Full kontur karmaşıklığı
- **C++ Yerel Motor** — QPC hassas bekleme + direkt SendInput ile daha akıcı çizim

## Hızlı Başlangıç

```bash
pip install PySide6 opencv-python mss pyautogui pynput numpy Pillow PyMuPDF
pip install torch torchvision kornia  # AI modu için
python main.py
```

AI ağırlıklarını `cizer/weights/netG.pth` konumuna indir (Anime2Sketch sürümlerinden).

## Gereksinimler

- Python 3.10+
- Windows (fare simülasyonu Win32 API kullanır)
- İsteğe bağlı: CUDA destekli GPU (hızlı AI çıkarımı için)

## EXE Derleme

```bash
cd cizer
pyinstaller Cizer.spec
```

## License / Lisans

MIT
