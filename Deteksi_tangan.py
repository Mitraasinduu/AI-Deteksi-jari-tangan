#AI DETEKSI JARI TANGAN#

# Cara pakai: (python finger_counter.py) #

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components import containers
import numpy as np
import time
import os
import urllib.request
from datetime import datetime

# Konfigurasi #

CONFIG = {
    "camera_index": 0,
    "width": 1280,
    "height": 720,
    "min_detection_confidence": 0.75,
    "min_tracking_confidence": 0.75,
    "max_num_hands": 2,
    "show_landmarks": True,
    "mirror_mode": True,
    "model_path": "hand_landmarker.task",   # akan didownload otomatis #
}

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

COLOR = {
    "primary":    (255, 165,  30),
    "white":      (255, 255, 255),
    "black":      (  0,   0,   0),
    "right_hand": ( 80, 200, 120),
    "left_hand":  ( 80, 150, 255),
}


#  Download model jika belum ada #

def ensure_model(path: str):
    if os.path.exists(path):
        print(f"  Model ditemukan: {path}")
        return
    print(f"  Mendownload model MediaPipe (~5 MB)...")
    print(f"  URL: {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, path)
        print(f"  Download selesai: {path}")
    except Exception as e:
        print(f"\n[ERROR] Gagal download model: {e}")
        print("  Download manual dari:")
        print(f"  {MODEL_URL}")
        print(f"  Simpan sebagai: {path}")
        raise SystemExit(1)

# Penghitungan Jari #

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIP  = [2, 6, 10, 14, 18]

# Koneksi landmark untuk gambar manual #
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # ibu jari
    (0,5),(5,6),(6,7),(7,8),       # telunjuk
    (0,9),(9,10),(10,11),(11,12),  # tengah
    (0,13),(13,14),(14,15),(15,16),# manis
    (0,17),(17,18),(18,19),(19,20),# kelingking
    (5,9),(9,13),(13,17),          # telapak
]

def count_fingers(landmarks, handedness: str):
    fingers_up = []

    # Ibu jari — pakai jarak ke landmark 3, lebih akurat #
    tip = landmarks[4]
    mid = landmarks[3]
    mcp = landmarks[2]
    # Ibu jari terangkat jika tip lebih jauh dari mcp daripada mid 3
    thumb_up = (abs(tip.x - mcp.x) + abs(tip.y - mcp.y)) > \
           (abs(mid.x - mcp.x) + abs(mid.y - mcp.y)) * 1.5
    fingers_up.append(thumb_up)

    # 4 jari lain — sumbu Y #
    for i in range(1, 5):
        tip = landmarks[FINGER_TIPS[i]]
        pip = landmarks[FINGER_PIP[i]]
        fingers_up.append(tip.y < pip.y)

    return sum(fingers_up), fingers_up

# Gambar Landmark Manual #

def draw_hand(frame, landmarks, h, w, color):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)

    for i, (x, y) in enumerate(pts):
        is_tip = i in FINGER_TIPS
        radius = 7 if is_tip else 4
        fill   = color if is_tip else (255, 255, 255)
        cv2.circle(frame, (x, y), radius, fill, -1)
        cv2.circle(frame, (x, y), radius, color, 1)

# Utilitas Gambar #
def draw_rounded_rect(img, pt1, pt2, color, radius=15, alpha=0.6):
    overlay = img.copy()
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2-x1)//2, (y2-y1)//2)
    cv2.rectangle(overlay, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1+r), (x2, y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)


def draw_text_bg(img, text, pos, scale=0.7, thick=2,
                 tc=COLOR["white"], bg=(0,0,0), pad=8, alpha=0.55):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    draw_rounded_rect(img, (x-pad, y-th-pad), (x+tw+pad, y+bl+pad),
                      bg, radius=7, alpha=alpha)
    cv2.putText(img, text, (x, y), font, scale, tc, thick, cv2.LINE_AA)


def draw_big_number(img, number, cx, cy, color=COLOR["primary"]):
    text = str(number)
    font = cv2.FONT_HERSHEY_DUPLEX
    scale, thick = 5.5, 10
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x = cx - tw // 2
    y = cy + th // 2
    cv2.putText(img, text, (x+3, y+3), font, scale, (0,0,0), thick+4, cv2.LINE_AA)
    cv2.putText(img, text, (x, y),     font, scale, color,   thick,   cv2.LINE_AA)


def draw_finger_icons(img, fingers_up, x, y, hand_color):
    labels = ["1","2","3","4","5"]
    for i, (up, lbl) in enumerate(zip(fingers_up, labels)):
        cx = x + i * 38
        bg = hand_color if up else (55, 55, 55)
        cv2.circle(img, (cx, y), 14, bg, -1)
        cv2.circle(img, (cx, y), 14, COLOR["white"], 1)
        cv2.putText(img, lbl, (cx-7, y+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR["white"], 1, cv2.LINE_AA)

# Aplikasi Utama #
def main():
    print("=" * 60)
    print("  AI DETEKSI ANGKA JARI TANGAN")
    print("  MediaPipe Tasks API (v0.10+) + OpenCV")
    print("=" * 60)

    # Download / cek model #
    ensure_model(CONFIG["model_path"])

    # Buat HandLandmarker #
    print("\n  Memuat model...")
    base_opts = mp_python.BaseOptions(model_asset_path=CONFIG["model_path"])
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=CONFIG["max_num_hands"],
        min_hand_detection_confidence=CONFIG["min_detection_confidence"],
        min_hand_presence_confidence=CONFIG["min_detection_confidence"],
        min_tracking_confidence=CONFIG["min_tracking_confidence"],
    )
    detector = mp_vision.HandLandmarker.create_from_options(opts)
    print("  Model berhasil dimuat!\n")

    # ── Kamera #
    print("  Membuka kamera...")
    cap = cv2.VideoCapture(CONFIG["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["height"])
    cap.set(cv2.CAP_PROP_FPS, 60)

    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa dibuka. Ubah camera_index di CONFIG.")
        detector.close()
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Resolusi: {actual_w} x {actual_h}")
    print("  Kamera aktif! Tekan Q untuk keluar.\n")

    mirror   = CONFIG["mirror_mode"]
    show_lm  = CONFIG["show_landmarks"]
    prev_t   = time.time()
    fps_s    = 30.0
    ss_dir   = "screenshots"
    os.makedirs(ss_dir, exist_ok=True)
    frame_ts = 0   # timestamp untuk VIDEO mode (ms) #

    bar_colors = [
        (60,60,60),(20,120,255),(20,180,100),(200,160,20),
        (200,80,20),(180,30,30),(140,30,180),(30,170,200),
        (200,200,20),(20,200,160),(200,100,200),
    ]

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        # ── Deteksi #
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_ts += 33   # ~30fps simulasi
        result = detector.detect_for_video(mp_image, frame_ts)

        # ── Overlay gelap ringan #
        ov = frame.copy()
        cv2.rectangle(ov, (0,0), (w,h), (0,0,0), -1)
        cv2.addWeighted(ov, 0.12, frame, 0.88, 0, frame)

        total_fingers = 0

        if result.hand_landmarks:
            for lm_list, hand_info in zip(result.hand_landmarks, result.handedness):
                label      = hand_info[0].display_name   # "Right" / "Left"
                if mirror:
                    label = "Left" if label == "Right" else "Right"
                hand_color = COLOR["right_hand"] if label == "Right" else COLOR["left_hand"]

                if show_lm:
                    draw_hand(frame, lm_list, h, w, hand_color)

                count, fingers_up = count_fingers(lm_list, label)
                total_fingers += count

                # Posisi tengah tangan (landmark 9) #
                cx = int(lm_list[9].x * w)
                cy = int(lm_list[9].y * h)

                label_id = "Kanan" if label == "Right" else "Kiri "
                draw_text_bg(frame, f"{label_id}: {count}",
                             (cx-45, cy-85), scale=0.8, thick=2,
                             tc=hand_color, bg=(0,0,0), alpha=0.5)

                draw_finger_icons(frame, fingers_up,
                                  x=cx-70, y=cy+85, hand_color=hand_color)

        # ── Panel angka kanan #
        px = w - 240
        draw_rounded_rect(frame, (px, 10), (w-10, 185), (18,18,18), radius=20, alpha=0.65)
        draw_text_bg(frame, "TOTAL JARI", (px+28, 50), scale=0.7, thick=2,
                     tc=COLOR["primary"], bg=(0,0,0), alpha=0.0)
        display_num = total_fingers if result.hand_landmarks else 0
        draw_big_number(frame, display_num, cx=px+110, cy=130, color=COLOR["primary"])

        # -- Bar #
        bar_c  = bar_colors[min(total_fingers, len(bar_colors)-1)]
        filled = int((total_fingers / 10) * 218)
        cv2.rectangle(frame, (px+10, 175), (px+228, 183), (50,50,50), -1)
        if filled > 0:
            cv2.rectangle(frame, (px+10, 175), (px+10+filled, 183), bar_c, -1)

        # ── FPS #
        now   = time.time()
        fps   = 1.0 / (now - prev_t + 1e-9)
        prev_t = now
        fps_s  = 0.9 * fps_s + 0.1 * fps
        draw_text_bg(frame, f"FPS  {fps_s:.0f}", (20, 40),
                     scale=0.7, thick=2, bg=(18,18,18), alpha=0.5)

        # ── Mode #
        draw_text_bg(frame, "MIRROR ON" if mirror else "MIRROR OFF",
                     (w//2-55, 40), scale=0.6, thick=1,
                     tc=(170,170,170), bg=(0,0,0), alpha=0.4)

        # ── Petunjuk #
        if not result.hand_landmarks:
            draw_text_bg(frame, "Tunjukkan tangan ke kamera",
                         (w//2-160, h//2), scale=0.9, thick=2,
                         tc=(140,140,140), bg=(0,0,0), alpha=0.3)

        hints = ["Q/ESC Keluar","S  Screenshot","M  Mirror","H  Landmark"]
        by = h - 20 - len(hints)*26
        for i, t in enumerate(hints):
            draw_text_bg(frame, t, (20, by+i*26), scale=0.5, thick=1,
                         bg=(18,18,18), alpha=0.45)

        cv2.imshow("AI Deteksi Jari Tangan  |  Q = Keluar", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            print("  Keluar...")
            break
        elif key in (ord("s"), ord("S")):
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(ss_dir, f"finger_{ts}.png")
            cv2.imwrite(path, frame)
            print(f"  Screenshot: {path}")
        elif key in (ord("m"), ord("M")):
            mirror = not mirror
            print(f"  Mirror: {'ON' if mirror else 'OFF'}")
        elif key in (ord("h"), ord("H")):
            show_lm = not show_lm
            print(f"  Landmark: {'ON' if show_lm else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("  Selesai.")


if __name__ == "__main__":
    main()
