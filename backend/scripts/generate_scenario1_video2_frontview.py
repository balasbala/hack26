import math
from pathlib import Path

import cv2
import numpy as np

WIDTH = 1280
HEIGHT = 720
FPS = 24
DURATION_SEC = 60
TOTAL_FRAMES = FPS * DURATION_SEC

OUTPUT_PATH = Path(__file__).resolve().parents[2] / "scenario1_video2_frontview.mp4"


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def vignette_mask(width: int, height: int, strength: float = 0.65) -> np.ndarray:
    y, x = np.ogrid[:height, :width]
    cx, cy = width / 2.0, height / 2.0
    dx = (x - cx) / (width / 2.0)
    dy = (y - cy) / (height / 2.0)
    dist = np.sqrt(dx * dx + dy * dy)
    return (1.0 - np.clip(dist * strength, 0.0, 0.9)).astype(np.float32)


def draw_gradient_bg(frame: np.ndarray, heat_ratio: float) -> None:
    for y in range(HEIGHT):
        t = y / HEIGHT
        b = int(lerp(28, 15, heat_ratio) + lerp(20, 52, t))
        g = int(lerp(34, 20, heat_ratio) + lerp(18, 58, t))
        r = int(lerp(42, 30, heat_ratio) + lerp(24, 86, t) + 55 * heat_ratio)
        frame[y, :] = (b, g, r)


def draw_cabin(frame: np.ndarray, t: float) -> None:
    sx = int(2 * math.sin(t * 3.3) + 1.5 * math.sin(t * 7.2))
    sy = int(1.6 * math.sin(t * 2.8))

    cv2.rectangle(frame, (0 + sx, 0 + sy), (WIDTH + sx, 130 + sy), (28, 24, 22), -1)
    cv2.rectangle(frame, (0 + sx, 130 + sy), (WIDTH + sx, 150 + sy), (45, 40, 36), -1)

    cv2.fillConvexPoly(frame, np.array([(0 + sx, 0 + sy), (170 + sx, 0 + sy), (250 + sx, HEIGHT + sy), (0 + sx, HEIGHT + sy)]), (25, 22, 20))
    cv2.fillConvexPoly(frame, np.array([(WIDTH + sx, 0 + sy), (WIDTH - 170 + sx, 0 + sy), (WIDTH - 250 + sx, HEIGHT + sy), (WIDTH + sx, HEIGHT + sy)]), (25, 22, 20))

    cv2.ellipse(frame, (275 + sx, 540 + sy), (220, 270), 0, 0, 360, (23, 21, 20), -1)
    cv2.ellipse(frame, (1005 + sx, 540 + sy), (220, 270), 0, 0, 360, (23, 21, 20), -1)
    cv2.ellipse(frame, (275 + sx, 615 + sy), (185, 80), 0, 0, 360, (32, 30, 28), -1)
    cv2.ellipse(frame, (1005 + sx, 615 + sy), (185, 80), 0, 0, 360, (32, 30, 28), -1)

    cv2.rectangle(frame, (270 + sx, 325 + sy), (1010 + sx, 615 + sy), (52, 47, 44), -1)
    cv2.rectangle(frame, (285 + sx, 340 + sy), (995 + sx, 605 + sy), (66, 60, 57), -1)
    cv2.rectangle(frame, (330 + sx, 350 + sy), (950 + sx, 458 + sy), (75, 69, 66), -1)

    cv2.rectangle(frame, (380 + sx, 180 + sy), (900 + sx, 325 + sy), (90, 96, 104), -1)
    cv2.rectangle(frame, (392 + sx, 192 + sy), (888 + sx, 313 + sy), (105, 114, 122), -1)
    glare_x = int(500 + 130 * math.sin(t * 0.55))
    cv2.ellipse(frame, (glare_x + sx, 238 + sy), (120, 26), -16, 0, 360, (150, 155, 162), -1)


def draw_child(frame: np.ndarray, t: float, stress: float) -> None:
    sway = int(3 * math.sin(t * 1.4))
    breathe = 1.0 + 0.12 * math.sin(t * 4.6) + 0.06 * stress
    cx, cy = 640 + sway, 455

    cv2.ellipse(frame, (cx - 34, cy + 104), (34, 72), 12, 0, 360, (85, 96, 118), -1)
    cv2.ellipse(frame, (cx + 34, cy + 104), (34, 72), -12, 0, 360, (85, 96, 118), -1)
    cv2.ellipse(frame, (cx - 42, cy + 168), (26, 12), 10, 0, 360, (38, 38, 40), -1)
    cv2.ellipse(frame, (cx + 42, cy + 168), (26, 12), -10, 0, 360, (38, 38, 40), -1)

    torso_h = int(95 * breathe)
    cv2.ellipse(frame, (cx, cy + 16), (74, torso_h), 0, 0, 360, (95, 128, 188), -1)
    cv2.ellipse(frame, (cx - 83, cy + 28), (18, 62), 34, 0, 360, (205, 180, 162), -1)
    cv2.ellipse(frame, (cx + 83, cy + 28), (18, 62), -34, 0, 360, (205, 180, 162), -1)

    cv2.rectangle(frame, (cx - 10, cy - 82), (cx + 10, cy - 56), (198, 171, 150), -1)
    head_tilt = int(6 + 6 * stress)
    cv2.ellipse(frame, (cx + head_tilt, cy - 108), (48, 56), -10 - head_tilt, 0, 360, (212, 186, 167), -1)
    cv2.ellipse(frame, (cx + head_tilt - 2, cy - 123), (49, 31), -8, 0, 360, (58, 52, 46), -1)

    eye_y = cy - 112
    cv2.line(frame, (cx + head_tilt - 18, eye_y), (cx + head_tilt - 4, eye_y + 2), (38, 38, 38), 2)
    cv2.line(frame, (cx + head_tilt + 4, eye_y + 2), (cx + head_tilt + 18, eye_y), (38, 38, 38), 2)
    mouth_open = int(6 + 8 * stress + 2 * (1 + math.sin(t * 5.0)))
    cv2.ellipse(frame, (cx + head_tilt + 6, cy - 86), (8, mouth_open), 0, 0, 360, (62, 58, 56), 2)

    cv2.line(frame, (cx - 98, cy - 30), (cx + 58, cy + 128), (74, 74, 76), 5)


def draw_hud(frame: np.ndarray, t: float, temp: float, co2: float, stress: float) -> None:
    cv2.rectangle(frame, (18, 18), (505, 76), (8, 10, 14), -1)
    cv2.rectangle(frame, (18, 18), (505, 76), (115, 120, 125), 1)
    cv2.putText(frame, "CABIN CAM 01  |  FRONT VIEW", (30, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (215, 220, 225), 2, cv2.LINE_AA)
    cv2.putText(frame, f"00:{int(t//60):02d}:{int(t%60):02d}.{int((t%1)*100):02d}", (30, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (192, 200, 208), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (18, 640), (1262, 704), (10, 12, 16), -1)
    cv2.rectangle(frame, (18, 640), (1262, 704), (115, 120, 125), 1)

    temp_color = (110, 215, 120) if temp < 38 else (40, 190, 255) if temp < 44 else (40, 60, 235)
    co2_color = (110, 215, 120) if co2 < 1400 else (40, 190, 255) if co2 < 2200 else (40, 60, 235)

    cv2.putText(frame, f"TEMP {temp:04.1f} C", (48, 680), cv2.FONT_HERSHEY_DUPLEX, 0.76, temp_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"CO2 {co2:04.0f} ppm", (338, 680), cv2.FONT_HERSHEY_DUPLEX, 0.76, co2_color, 2, cv2.LINE_AA)
    cv2.putText(frame, "CAR LOCKED", (630, 680), cv2.FONT_HERSHEY_DUPLEX, 0.76, (220, 224, 228), 2, cv2.LINE_AA)
    cv2.putText(frame, "AC OFF", (850, 680), cv2.FONT_HERSHEY_DUPLEX, 0.76, (220, 224, 228), 2, cv2.LINE_AA)

    if stress < 0.4:
        state, c = "BREATHING STRAIN: EARLY", (65, 205, 255)
    elif stress < 0.75:
        state, c = "BREATHING STRAIN: MODERATE", (45, 165, 245)
    else:
        pulse = int(155 + 90 * (0.5 + 0.5 * math.sin(t * 8.5)))
        state, c = "BREATHING STRAIN: SEVERE", (40, 40, pulse)

    cv2.putText(frame, state, (986, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2, cv2.LINE_AA)

    if stress > 0.86:
        cv2.rectangle(frame, (866, 104), (1248, 188), (18, 22, 34), -1)
        cv2.rectangle(frame, (866, 104), (1248, 188), (225, 230, 235), 2)
        cv2.putText(frame, "CRITICAL CABIN RISK", (888, 138), cv2.FONT_HERSHEY_DUPLEX, 0.75, (230, 235, 240), 2, cv2.LINE_AA)
        cv2.putText(frame, "Notify guardian / emergency services", (888, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (216, 222, 228), 1, cv2.LINE_AA)


def add_camera_effects(frame: np.ndarray, rng: np.random.Generator, vignette: np.ndarray, heat: float) -> np.ndarray:
    out = frame.astype(np.float32)
    noise = rng.normal(0.0, 4.0 + 3.0 * heat, frame.shape).astype(np.float32)
    out += noise
    out = cv2.GaussianBlur(out, (3, 3), 0)

    for _ in range(6):
        y = int(210 + rng.uniform(0, 160))
        shift = int(rng.uniform(-2, 3) * (0.8 + heat))
        out[y:y+1, 420:860] = np.roll(out[y:y+1, 420:860], shift, axis=1)

    out[:, :, 0] *= vignette
    out[:, :, 1] *= vignette
    out[:, :, 2] *= vignette
    return np.clip(out, 0, 255).astype(np.uint8)


def make_video() -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (WIDTH, HEIGHT))

    rng = np.random.default_rng(42)
    vignette = vignette_mask(WIDTH, HEIGHT)

    for i in range(TOTAL_FRAMES):
        t = i / FPS
        p = t / DURATION_SEC
        temp = lerp(31.5, 50.8, p)
        co2 = lerp(760.0, 3600.0, p)
        stress = max(0.0, min(1.0, (p - 0.13) / 0.76))
        heat = max(0.0, min(1.0, (temp - 31.5) / 19.3))

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_gradient_bg(frame, heat)
        draw_cabin(frame, t)
        draw_child(frame, t, stress)
        draw_hud(frame, t, temp, co2, stress)
        frame = add_camera_effects(frame, rng, vignette, heat)

        writer.write(frame)

    writer.release()


if __name__ == "__main__":
    make_video()
    print(f"Video generated: {OUTPUT_PATH}")
