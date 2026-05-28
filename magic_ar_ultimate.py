import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import time
import os
import random
import urllib.request

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading model... tunggu sebentar...")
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

MODES = {
    '1': 'Energy Ball',
    '2': 'Magic Circle',
    '3': 'Lightning',
    '4': 'Elemental',
    '5': 'Portal Generator',
    '6': 'Gravity Field',
    '7': 'Bubble Popper',
    '8': 'Air Drawing',
    '9': 'Theramin AR',
    '0': 'Gesture Control',
}

current_mode    = '1'
show_landmarks  = False
element_idx     = 0   # 0=Fire 1=Water 2=Wind 3=Earth
draw_canvas     = None
draw_prev_point = None
bubble_list     = []
bubble_score    = 0
bubble_timer    = 30.0
bubble_active   = True
particles       = []   # gravity field particles
portal_angle    = 0.0
theramin_freq   = 440.0
prev_time       = time.time()

def glow_circle(frame, center, radius, color, layers=4):
    for i in range(layers, 0, -1):
        r = int(radius + (layers - i) * 7)
        ov = frame.copy()
        cv2.circle(ov, center, r, color, -1)
        cv2.addWeighted(ov, 0.13 * i, frame, 1 - 0.13 * i, 0, frame)
    cv2.circle(frame, center, max(3, int(radius * 0.4)), (255, 255, 255), -1)

def glow_line(frame, p1, p2, color, thickness=2):
    ov = frame.copy()
    cv2.line(ov, p1, p2, color, thickness + 6)
    cv2.addWeighted(ov, 0.2, frame, 0.8, 0, frame)
    cv2.line(frame, p1, p2, color, thickness)

def palm_center(points):
    return points[9]

def palm_size(points):
    d = math.dist(points[0], points[9])
    return max(30, min(110, int(d * 0.85)))

def is_open(points):
    py = points[9][1]
    return sum(1 for tip in FINGERTIPS[1:] if points[tip][1] < py) >= 3

def is_pinch(points):
    return math.dist(points[4], points[8]) < 35

def fingers_up(points):
    up = []
    py = points[9][1]
    for tip in FINGERTIPS[1:]:
        up.append(points[tip][1] < py)
    up.insert(0, points[4][0] < points[3][0] or points[4][0] > points[3][0])
    return up

def mode_energy_ball(frame, points_list, t):
    color = (80, 200, 255)
    for points in points_list:
        cx, cy = palm_center(points)
        size   = palm_size(points)
        pulse  = int(math.sin(t * 3) * 10)
        glow_circle(frame, (cx, cy), size + pulse, color)
        for i, tip in enumerate(FINGERTIPS):
            tx, ty = points[tip]
            sp = int(math.sin(t * 4 + i) * 4)
            glow_circle(frame, (tx, ty), 12 + sp, color, 3)
            glow_line(frame, (cx, cy), (tx, ty), color)
    if len(points_list) == 2:
        p1, p2 = palm_center(points_list[0]), palm_center(points_list[1])
        glow_line(frame, p1, p2, (100, 255, 150), 3)
        for i in range(5):
            ratio = (math.sin(t * 2 + i * 0.4) + 1) / 2
            bx = int(p1[0] + (p2[0] - p1[0]) * ratio)
            by = int(p1[1] + (p2[1] - p1[1]) * ratio)
            glow_circle(frame, (bx, by), 10, (100, 255, 150), 2)

def mode_magic_circle(frame, points_list, t):
    color = (255, 100, 200)
    for points in points_list:
        cx, cy = palm_center(points)
        size   = palm_size(points)
        for i in range(3):
            radius = size + i * 22
            off    = t * (1.5 + i * 0.5)
            for j in range(8):
                angle = off + j * (math.pi * 2 / 8)
                px = int(cx + radius * math.cos(angle))
                py = int(cy + radius * math.sin(angle))
                glow_circle(frame, (px, py), 6, color, 2)
        glow_circle(frame, (cx, cy), int(size * 0.4), color, 3)
        for k in range(6):
            a1 = t * 0.5 + k * math.pi / 3
            a2 = a1 + math.pi * 0.7
            x1 = int(cx + size * math.cos(a1))
            y1 = int(cy + size * math.sin(a1))
            x2 = int(cx + size * math.cos(a2))
            y2 = int(cy + size * math.sin(a2))
            glow_line(frame, (x1, y1), (x2, y2), color, 1)

def mode_lightning(frame, points_list, t):
    color = (255, 255, 80)
    for points in points_list:
        cx, cy = palm_center(points)
        for tip in FINGERTIPS:
            tx, ty = points[tip]
            pts = [(cx, cy)]
            for i in range(1, 7):
                ratio = i / 7
                mx = int(cx + (tx - cx) * ratio + random.randint(-14, 14))
                my = int(cy + (ty - cy) * ratio + random.randint(-14, 14))
                pts.append((mx, my))
            pts.append((tx, ty))
            for i in range(len(pts) - 1):
                glow_line(frame, pts[i], pts[i+1], color, 1)
            glow_circle(frame, (tx, ty), 10, color, 2)
    if len(points_list) == 2:
        p1, p2 = palm_center(points_list[0]), palm_center(points_list[1])
        mid_pts = [p1]
        for i in range(1, 8):
            ratio = i / 8
            mx = int(p1[0] + (p2[0] - p1[0]) * ratio + random.randint(-20, 20))
            my = int(p1[1] + (p2[1] - p1[1]) * ratio + random.randint(-20, 20))
            mid_pts.append((mx, my))
        mid_pts.append(p2)
        for i in range(len(mid_pts) - 1):
            glow_line(frame, mid_pts[i], mid_pts[i+1], (200, 200, 255), 2)

ELEMENTS = [
    ('Fire',  (30, 80,  255), (0,  150, 255)),
    ('Water', (255, 150, 50), (255, 200, 100)),
    ('Wind',  (200, 255, 200),(100, 255, 150)),
    ('Earth', (30, 100, 80),  (50,  180, 100)),
]

def mode_elemental(frame, points_list, t):
    global element_idx
    name, color1, color2 = ELEMENTS[element_idx]
    h_frame, w_frame = frame.shape[:2]

    for points in points_list:
        cx, cy = palm_center(points)
        size   = palm_size(points)

        if name == 'Fire':
            for i in range(18):
                angle  = random.uniform(0, math.pi * 2)
                dist   = random.uniform(0, size)
                px = int(cx + dist * math.cos(angle))
                py = int(cy + dist * math.sin(angle) - random.uniform(0, size))
                py = max(0, min(h_frame - 1, py))
                px = max(0, min(w_frame - 1, px))
                r  = random.randint(4, 14)
                c  = color1 if random.random() > 0.5 else color2
                glow_circle(frame, (px, py), r, c, 2)

        elif name == 'Water':
            for i in range(12):
                angle = t * 2 + i * (math.pi * 2 / 12)
                wave  = math.sin(t * 3 + i) * 15
                px = int(cx + (size + wave) * math.cos(angle))
                py = int(cy + (size * 0.5 + wave) * math.sin(angle))
                glow_circle(frame, (px, py), 8, color1, 2)
            glow_circle(frame, (cx, cy), int(size * 0.5), color2, 3)

        elif name == 'Wind':
            for i in range(3):
                for j in range(20):
                    angle  = t * (1 + i * 0.3) + j * (math.pi * 2 / 20)
                    radius = size * (0.5 + i * 0.3)
                    px = int(cx + radius * math.cos(angle))
                    py = int(cy + radius * math.sin(angle) * 0.5)
                    alpha = int(180 * (j / 20))
                    c  = tuple(int(x * alpha / 255) for x in color1)
                    cv2.circle(frame, (px, py), 3, c, -1)

        elif name == 'Earth':
            for i in range(8):
                angle = i * (math.pi * 2 / 8) + t * 0.3
                px = int(cx + size * math.cos(angle))
                py = int(cy + size * math.sin(angle))
                s  = int(12 + math.sin(t * 2 + i) * 4)
                pts_diamond = np.array([
                    [px, py - s], [px + s, py],
                    [px, py + s], [px - s, py]
                ], np.int32)
                cv2.fillPoly(frame, [pts_diamond], color1)
                cv2.polylines(frame, [pts_diamond], True, color2, 1)
            glow_circle(frame, (cx, cy), int(size * 0.35), color2, 3)

        for tip in FINGERTIPS:
            glow_circle(frame, points[tip], 8, color2, 2)

    cv2.putText(frame, f"Element: {name}  (E to change)", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color2, 2)

def mode_portal(frame, points_list, t):
    global portal_angle
    portal_angle += 0.05
    color_outer = (255, 100, 50)
    color_inner = (200, 50, 255)

    if len(points_list) == 2:
        p1 = palm_center(points_list[0])
        p2 = palm_center(points_list[1])
        cx = (p1[0] + p2[0]) // 2
        cy = (p1[1] + p2[1]) // 2
        radius = int(math.dist(p1, p2) * 0.45)
        radius = max(40, min(200, radius))

        for i in range(24):
            angle = portal_angle + i * (math.pi * 2 / 24)
            px = int(cx + radius * math.cos(angle))
            py = int(cy + radius * math.sin(angle))
            glow_circle(frame, (px, py), 7, color_outer, 2)

        for i in range(16):
            angle = -portal_angle * 1.5 + i * (math.pi * 2 / 16)
            r2 = int(radius * 0.65)
            px = int(cx + r2 * math.cos(angle))
            py = int(cy + r2 * math.sin(angle))
            glow_circle(frame, (px, py), 5, color_inner, 2)

        ov = frame.copy()
        cv2.ellipse(ov, (cx, cy), (int(radius * 0.4), int(radius * 0.4)), 0, 0, 360, (80, 0, 120), -1)
        cv2.addWeighted(ov, 0.5, frame, 0.5, 0, frame)

        glow_line(frame, p1, (cx, cy), color_outer, 1)
        glow_line(frame, p2, (cx, cy), color_outer, 1)

        cv2.putText(frame, "Portal Active!", (cx - 50, cy + radius + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_inner, 2)
    else:
        for points in points_list:
            cx, cy = palm_center(points)
            size   = palm_size(points)
            for i in range(16):
                angle = portal_angle + i * (math.pi * 2 / 16)
                px = int(cx + size * math.cos(angle))
                py = int(cy + size * math.sin(angle))
                glow_circle(frame, (px, py), 6, color_outer, 2)
        cv2.putText(frame, "Hadapkan 2 tangan untuk buka portal!", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_inner, 1)

def init_particles(w, h, n=120):
    return [{
        'x': random.uniform(0, w),
        'y': random.uniform(0, h),
        'vx': random.uniform(-1, 1),
        'vy': random.uniform(-1, 1),
        'r': random.randint(3, 7),
        'color': random.choice([(100, 255, 200), (200, 100, 255), (255, 200, 50)])
    } for _ in range(n)]

def mode_gravity(frame, points_list, t):
    global particles
    h_frame, w_frame = frame.shape[:2]
    if not particles:
        particles = init_particles(w_frame, h_frame)

    for p in particles:
        for points in points_list:
            cx, cy = palm_center(points)
            dx = cx - p['x']
            dy = cy - p['y']
            dist = max(1, math.sqrt(dx*dx + dy*dy))
            strength = 300 / (dist * dist) if is_open(points) else 1500 / (dist * dist)
            p['vx'] += dx / dist * strength
            p['vy'] += dy / dist * strength

        p['vx'] *= 0.92
        p['vy'] *= 0.92
        p['x']  += p['vx']
        p['y']  += p['vy']

        p['x'] = p['x'] % w_frame
        p['y'] = p['y'] % h_frame

        px, py = int(p['x']), int(p['y'])
        cv2.circle(frame, (px, py), p['r'], p['color'], -1)

    for points in points_list:
        cx, cy = palm_center(points)
        size   = palm_size(points)
        label  = "ATTRACT" if is_open(points) else "PULL STRONG"
        glow_circle(frame, (cx, cy), size, (255, 200, 50), 3)
        cv2.putText(frame, label, (cx - 40, cy - size - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 50), 1)

def init_bubble(w, h):
    return {
        'x': int(random.randint(60, w - 60)),
        'y': int(random.randint(60, h - 60)),
        'r': random.randint(25, 55),
        'vy': random.uniform(-0.5, -1.5),
        'color': random.choice([(255, 100, 100), (100, 255, 150), (100, 150, 255), (255, 220, 80)]),
        'alive': True,
        'pop_t': 0
    }

def mode_bubble(frame, points_list, t):
    global bubble_list, bubble_score, bubble_timer, bubble_active
    h_frame, w_frame = frame.shape[:2]

    if not bubble_active:
        cv2.putText(frame, f"GAME OVER! Score: {bubble_score}", (w_frame//2 - 150, h_frame//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 100), 3)
        cv2.putText(frame, "Tekan R untuk restart", (w_frame//2 - 120, h_frame//2 + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return

    if len(bubble_list) < 12:
        bubble_list.append(init_bubble(w_frame, h_frame))

    tip_pts = []
    for points in points_list:
        for tip in FINGERTIPS:
            tip_pts.append(points[tip])

    for b in bubble_list:
        if not b['alive']:
            continue
        b['y'] += b['vy']
        if b['y'] < -b['r']:
            b['y'] = h_frame + b['r']

        for tp in tip_pts:
            if math.dist(tp, (b['x'], b['y'])) < b['r']:
                b['alive'] = False
                b['pop_t'] = t
                bubble_score += 1
                break

        if b['alive']:
            bx, by = int(b['x']), int(b['y'])
            ov = frame.copy()
            cv2.circle(ov, (bx, by), b['r'], b['color'], -1)
            cv2.addWeighted(ov, 0.35, frame, 0.65, 0, frame)
            cv2.circle(frame, (bx, by), b['r'], b['color'], 2)
            hx = bx - b['r'] // 3
            hy = by - b['r'] // 3
            cv2.circle(frame, (hx, hy), b['r'] // 5, (255, 255, 255), -1)
        else:
            age = t - b['pop_t']
            if age < 0.4:
                for k in range(8):
                    angle = k * math.pi / 4
                    dist  = int(age * 120)
                    px = int(b['x']) + int(dist * math.cos(angle))
                    py = int(b['y']) + int(dist * math.sin(angle))
                    glow_circle(frame, (px, py), max(2, int(8 - age * 20)), b['color'], 1)

    bubble_list = [b for b in bubble_list if b['alive'] or (t - b['pop_t']) < 0.4]
    bubble_timer -= 1 / 30
    if bubble_timer <= 0:
        bubble_active = False

    cv2.putText(frame, f"Score: {bubble_score}", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 150), 2)
    cv2.putText(frame, f"Time: {max(0, bubble_timer):.1f}s", (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 220, 80), 2)

def mode_air_draw(frame, points_list, t):
    global draw_canvas, draw_prev_point
    h_frame, w_frame = frame.shape[:2]

    if draw_canvas is None:
        draw_canvas = np.zeros((h_frame, w_frame, 3), dtype=np.uint8)

    draw_colors = [(0, 100, 255), (0, 255, 100), (255, 100, 0),
                   (255, 0, 200), (0, 220, 255), (255, 255, 0)]

    if points_list:
        points = points_list[0]

        if is_pinch(points):
            draw_canvas[:] = 0
            draw_prev_point = None
            cv2.putText(frame, "Canvas cleared!", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        else:
            tip = points[8]
            color_idx = int(t * 0.5) % len(draw_colors)
            draw_color = draw_colors[color_idx]

            if draw_prev_point is not None:
                cv2.line(draw_canvas, draw_prev_point, tip, draw_color, 5)
                cv2.line(draw_canvas, draw_prev_point, tip,
                         tuple(min(255, c + 80) for c in draw_color), 1)
            draw_prev_point = tip

            glow_circle(frame, tip, 10, draw_color, 3)
    else:
        draw_prev_point = None

    mask = cv2.cvtColor(draw_canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    frame[mask > 0] = draw_canvas[mask > 0]

    cv2.putText(frame, "Telunjuk=gambar | Pinch=hapus | S=simpan", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

try:
    import sounddevice as sd
    AUDIO_OK = True
except Exception:
    AUDIO_OK = False

theramin_phase = 0.0
theramin_vol   = 0.0
theramin_freq  = 440.0

def mode_theramin(frame, points_list, t):
    global theramin_phase, theramin_vol, theramin_freq
    h_frame, w_frame = frame.shape[:2]

    if points_list:
        points = points_list[0]
        cx, cy = palm_center(points)
        freq = 200 + (h_frame - cy) / h_frame * 800
        vol  = cx / w_frame
        theramin_freq = freq
        theramin_vol  = vol

        wave_pts = []
        for i in range(0, w_frame, 4):
            wave_y = int(h_frame * 0.5 + math.sin(i * freq / 5000 + t * 10) * vol * 80)
            wave_pts.append((i, wave_y))
        for i in range(len(wave_pts) - 1):
            intensity = int(100 + 155 * vol)
            cv2.line(frame, wave_pts[i], wave_pts[i+1], (intensity, 255 - intensity, 200), 2)

        bar_h = int(vol * 150)
        cv2.rectangle(frame, (w_frame - 30, h_frame - 20 - bar_h),
                      (w_frame - 10, h_frame - 20), (100, 255, 150), -1)

        glow_circle(frame, (cx, cy), palm_size(points), (100, 200, 255), 3)
        cv2.putText(frame, f"Freq: {freq:.0f} Hz", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 200), 2)
        cv2.putText(frame, f"Vol:  {vol:.2f}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 200), 2)

        if not AUDIO_OK:
            cv2.putText(frame, "sounddevice not available (visual only)", (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    else:
        cv2.putText(frame, "Arahkan tangan: Y=nada, X=volume", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1)

GESTURE_COLORS = {
    'Rock':      (80, 80, 255),
    'Paper':     (80, 255, 80),
    'Scissors':  (255, 200, 50),
    'Peace':     (200, 80, 255),
    'Thumbs Up': (255, 150, 50),
    'Point':     (50, 220, 255),
    'Pinch':     (255, 80, 150),
    'Unknown':   (150, 150, 150),
}

def classify_gesture(points):
    if is_pinch(points):
        return 'Pinch'
    fu = fingers_up(points)
    n  = sum(fu[1:])
    if n == 0:
        return 'Rock'
    if n == 4:
        return 'Paper'
    if fu[1] and fu[2] and not fu[3] and not fu[4]:
        return 'Scissors'
    if fu[1] and fu[4] and not fu[2] and not fu[3]:
        return 'Peace'
    if fu[1] and not fu[2] and not fu[3] and not fu[4]:
        return 'Point'
    if fu[0] and not any(fu[1:]):
        return 'Thumbs Up'
    return 'Unknown'

def mode_gesture(frame, points_list, t):
    h_frame, w_frame = frame.shape[:2]
    for points in points_list:
        gesture = classify_gesture(points)
        color   = GESTURE_COLORS.get(gesture, (150, 150, 150))
        cx, cy  = palm_center(points)
        size    = palm_size(points)

        glow_circle(frame, (cx, cy), size, color, 4)

        text_size = cv2.getTextSize(gesture, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        tx = cx - text_size[0] // 2
        ty = cy - size - 15
        cv2.rectangle(frame, (tx - 8, ty - text_size[1] - 8),
                      (tx + text_size[0] + 8, ty + 8), (0, 0, 0), -1)
        cv2.putText(frame, gesture, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        for tip in FINGERTIPS:
            glow_circle(frame, points[tip], 8, color, 2)

    if not points_list:
        cv2.putText(frame, "Tunjukkan gesture: Rock, Paper, Scissors, Peace...",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("=" * 50)
print("  MAGIC HAND AR — ULTIMATE EDITION")
print("=" * 50)
print("1=Energy Ball  2=Magic Circle  3=Lightning")
print("4=Elemental    5=Portal        6=Gravity Field")
print("7=Bubble Popper 8=Air Drawing  9=Theramin")
print("0=Gesture Control")
print("E=ganti elemen  L=landmark  R=reset  S=simpan  Q=keluar")
print("=" * 50)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h_f, w_f = frame.shape[:2]
    t = time.time()

    rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result   = detector.detect(mp_image)

    all_points = []
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            pts = [(int(lm.x * w_f), int(lm.y * h_f)) for lm in hand]
            all_points.append(pts)
            if show_landmarks:
                for a, b in CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (60, 60, 60), 1)
                for pt in pts:
                    cv2.circle(frame, pt, 3, (100, 100, 100), -1)

    if   current_mode == '1': mode_energy_ball(frame, all_points, t)
    elif current_mode == '2': mode_magic_circle(frame, all_points, t)
    elif current_mode == '3': mode_lightning(frame, all_points, t)
    elif current_mode == '4': mode_elemental(frame, all_points, t)
    elif current_mode == '5': mode_portal(frame, all_points, t)
    elif current_mode == '6': mode_gravity(frame, all_points, t)
    elif current_mode == '7': mode_bubble(frame, all_points, t)
    elif current_mode == '8': mode_air_draw(frame, all_points, t)
    elif current_mode == '9': mode_theramin(frame, all_points, t)
    elif current_mode == '0': mode_gesture(frame, all_points, t)

    fps = 1 / (t - prev_time + 0.001)
    prev_time = t

    mode_name = MODES[current_mode]
    cv2.rectangle(frame, (0, 0), (420, 52), (0, 0, 0), -1)
    cv2.addWeighted(frame[0:52, 0:420], 0.35, frame[0:52, 0:420], 0.65, 0, frame[0:52, 0:420])
    cv2.putText(frame, f"Mode {current_mode}: {mode_name}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 80), 2)
    cv2.putText(frame, f"FPS:{fps:.0f}  Tangan:{len(all_points)}  L=landmark Q=keluar", (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

    status = "Tangan terdeteksi!" if all_points else "Arahkan tangan ke kamera..."
    col    = (0, 255, 100) if all_points else (0, 100, 255)
    cv2.putText(frame, status, (10, h_f - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    cv2.imshow("Magic Hand AR — Ultimate", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif chr(key) in MODES:
        current_mode = chr(key)
        particles = []
        bubble_list = []
        bubble_score = 0
        bubble_timer = 30.0
        bubble_active = True
        draw_canvas = None
    elif key == ord('l'):
        show_landmarks = not show_landmarks
    elif key == ord('e') and current_mode == '4':
        element_idx = (element_idx + 1) % 4
    elif key == ord('r'):
        bubble_list  = []
        bubble_score = 0
        bubble_timer = 30.0
        bubble_active = True
        draw_canvas = None
        particles   = []
    elif key == ord('s') and current_mode == '8' and draw_canvas is not None:
        fname = f"drawing_{int(time.time())}.png"
        cv2.imwrite(fname, draw_canvas)
        print(f"Gambar disimpan: {fname}")

cap.release()
cv2.destroyAllWindows()
print("Selesai!")