# AI Deteksi Angka Jari Tangan

Deteksi jumlah jari tangan secara real-time menggunakan webcam,
ditenagai oleh **MediaPipe** + **OpenCV**.

---

# Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Jalankan

```bash
python deteksi_tangan.py
```

---

## Kontrol

| Tombol    | Fungsi                        |
|-----------|-------------------------------|
| `Q` / `ESC` | Keluar dari aplikasi        |
| `S`       | Screenshot (disimpan ke folder `screenshots/`) |
| `M`       | Toggle mirror mode (kamera flip) |
| `H`       | Tampilkan / sembunyikan landmark MediaPipe |

---

## Konfigurasi

Buka `deteksi_tangan.py` dan ubah bagian `CONFIG` di atas:

```python
CONFIG = {
    "camera_index": 0,          # Ganti ke 1, 2 dst. jika webcam tidak terdeteksi
    "width": 1280,              # Resolusi kamera
    "height": 720,
    "min_detection_confidence": 0.75,   # Sensitivitas deteksi (0.0 - 1.0)
    "min_tracking_confidence": 0.75,    # Sensitivitas tracking
    "max_num_hands": 2,         # Maksimal tangan yang dideteksi
    "show_landmarks": True,     # Tampilkan titik landmark
    "mirror_mode": True,        # Mode cermin (dianjurkan untuk webcam)
}
```

---

## Cara Kerja

```
Webcam → Frame BGR → Konversi RGB → MediaPipe Hands
                                        ↓
                               21 Landmark per tangan
                                        ↓
                          Bandingkan posisi ujung jari
                          vs sendi tengah (PIP/MCP)
                                        ↓
                           Hitung jari yang terangkat
                                        ↓
                              Tampilkan di layar
```

### Logika penghitungan jari:
- **Ibu jari** → Bandingkan posisi X (horizontal) karena bergerak ke samping
- **4 jari lainnya** → Ujung jari (`tip.y`) lebih tinggi dari sendi tengah (`pip.y`)
- Mendukung **tangan kanan dan kiri** sekaligus (total 0–10)

---

## Requirements

- Python 3.8+
- Webcam / kamera laptop
- `opencv-python` ≥ 4.8
- `mediapipe` ≥ 0.10

---

## Troubleshooting

| Masalah | Solusi |
|--------|--------|
| Kamera tidak terbuka | Ubah `camera_index` ke `1` atau `2` |
| Error `mediapipe` | `pip install --upgrade mediapipe` |
| Lag / FPS rendah | Kurangi resolusi ke `640x480` di CONFIG |
| Ibu jari tidak terdeteksi | Coba putar tangan sedikit menghadap kamera |
