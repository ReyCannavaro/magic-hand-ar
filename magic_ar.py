import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import time
import os
import urllib.request

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Model downloaded!")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

FINGERTIPS = [4, 8, 12, 16, 20]

def draw_glow_circle(frame, center, radius, color, layers=4):
    """Gambar lingkaran dengan efek glow berlapis"""
    for i in range(layers, 0, -1):
        alpha = 0.15 * i
        r = int(radius + (layers - i) * 8)
        overlay = frame.copy()
        cv2.circle(overlay, center, r, color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.circle(frame, center, int(radius * 0.5), (255, 255, 255), -1)

def draw_glow_line(frame, p1, p2, color, thickness=2):
    """Gambar garis dengan efek glow"""
    overlay = frame.copy()
    cv2.line(overlay, p1, p2, color, thickness + 6)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    cv2.line(frame, p1, p2, color, thickness)

def hand_open(points, h):
    """Cek apakah tangan terbuka (jari-jari terentang)"""
    palm_y = points[9][1]
    tips_up = sum(1 for tip in FINGERTIPS[1:] if points[tip][1] < palm_y)
    return tips_up >= 3

def palm_size(points):
    """Hitung ukuran telapak untuk scaling AR"""
    d = math.dist(points[0], points[9])
    return max(30, min(120, int(d * 0.9)))

def effect_energy_ball(frame, points, t, color):
    cx, cy = points[9]
    size = palm_size(points)
    pulse = int(math.sin(t * 3) * 10)
    draw_glow_circle(frame, (cx, cy), size + pulse, color)

    for tip_idx in FINGERTIPS:
        tx, ty = points[tip_idx]
        small_pulse = int(math.sin(t * 4 + tip_idx) * 4)
        draw_glow_circle(frame, (tx, ty), 12 + small_pulse, color, layers=3)
        draw_glow_line(frame, (cx, cy), (tx, ty), color)

def effect_magic_circle(frame, points, t, color):
    cx, cy = points[9]
    size = palm_size(points)

    for i in range(3):
        radius = size + i * 20
        angle_offset = t * (1.5 + i * 0.5)
        for j in range(8):
            angle = angle_offset + j * (math.pi * 2 / 8)
            px = int(cx + radius * math.cos(angle))
            py = int(cy + radius * math.sin(angle))
            draw_glow_circle(frame, (px, py), 6, color, layers=2)

    draw_glow_circle(frame, (cx, cy), int(size * 0.4), color, layers=3)

def effect_lightning(frame, points, t, color):
    cx, cy = points[9]

    for tip_idx in FINGERTIPS:
        tx, ty = points[tip_idx]
        pts = [(cx, cy)]
        steps = 6
        for i in range(1, steps):
            ratio = i / steps
            mx = int(cx + (tx - cx) * ratio + np.random.randint(-12, 12))
            my = int(cy + (ty - cy) * ratio + np.random.randint(-12, 12))
            pts.append((mx, my))
        pts.append((tx, ty))

        for i in range(len(pts) - 1):
            draw_glow_line(frame, pts[i], pts[i+1], color, thickness=1)

        draw_glow_circle(frame, (tx, ty), 10, color, layers=2)

def effect_two_hand_beam(frame, points_list, t, color):
    if len(points_list) < 2:
        return
    p1 = points_list[0][9]
    p2 = points_list[1][9]

    draw_glow_line(frame, p1, p2, color, thickness=3)

    for i in range(5):
        ratio = (math.sin(t * 2 + i * 0.4) + 1) / 2
        bx = int(p1[0] + (p2[0] - p1[0]) * ratio)
        by = int(p1[1] + (p2[1] - p1[1]) * ratio)
        draw_glow_circle(frame, (bx, by), 10, color, layers=2)

EFFECTS = {
    '1': ('Energy Ball',   (80, 200, 255)),
    '2': ('Magic Circle',  (255, 100, 200)),
    '3': ('Lightning',     (255, 255, 100)),
}

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

current_mode = '1'
show_landmarks = True
prev_time = time.time()

print("=== Magic Hand AR ===")
print("1 = Energy Ball | 2 = Magic Circle | 3 = Lightning")
print("L = toggle landmark | Q = keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    t = time.time()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    effect_name, color = EFFECTS[current_mode]
    all_points = []

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            all_points.append(points)
            if show_landmarks:
                for a, b in CONNECTIONS:
                    cv2.line(frame, points[a], points[b], (60, 60, 60), 1)
                for pt in points:
                    cv2.circle(frame, pt, 3, (100, 100, 100), -1)
            if current_mode == '1':
                effect_energy_ball(frame, points, t, color)
            elif current_mode == '2':
                effect_magic_circle(frame, points, t, color)
            elif current_mode == '3':
                effect_lightning(frame, points, t, color)

        if len(all_points) == 2:
            effect_two_hand_beam(frame, all_points, t, (100, 255, 150))

    # FPS
    fps = 1 / (t - prev_time + 0.001)
    prev_time = t

    cv2.rectangle(frame, (0, 0), (360, 55), (0, 0, 0), -1)
    cv2.addWeighted(frame[0:55, 0:360], 0.4, frame[0:55, 0:360], 0.6, 0, frame[0:55, 0:360])

    cv2.putText(frame, f"Mode: {current_mode} - {effect_name}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, f"FPS: {fps:.0f} | Tangan: {len(all_points)} | L=landmark Q=keluar", (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    status = "Tangan Terdeteksi!" if all_points else "Arahkan tangan ke kamera..."
    status_color = (0, 255, 100) if all_points else (0, 100, 255)
    cv2.putText(frame, status, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    cv2.imshow("Magic Hand AR", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('1'):
        current_mode = '1'
    elif key == ord('2'):
        current_mode = '2'
    elif key == ord('3'):
        current_mode = '3'
    elif key == ord('l'):
        show_landmarks = not show_landmarks

cap.release()
cv2.destroyAllWindows()
print("Selesai!")