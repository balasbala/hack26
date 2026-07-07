import math
from pathlib import Path

import cv2
import numpy as np

WIDTH = 1280
HEIGHT = 720
FPS = 24
DURATION_SEC = 60
TOTAL_FRAMES = FPS * DURATION_SEC

OUTPUT_PATH = Path(__file__).resolve().parents[2] / "scenario1_video1.mp4"


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_panel(frame: np.ndarray, x: int, y: int, w: int, h: int, color=(25, 25, 25)) -> None:
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 2)


def draw_progress_bar(frame: np.ndarray, x: int, y: int, w: int, h: int, value: float, max_value: float, danger_threshold: float, label: str, unit: str) -> None:
    ratio = max(0.0, min(1.0, value / max_value))
    filled = int(w * ratio)

    if value < danger_threshold * 0.7:
        fill_color = (80, 190, 70)
    elif value < danger_threshold:
        fill_color = (0, 180, 255)
    else:
        fill_color = (40, 40, 230)

    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + h), fill_color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (180, 180, 180), 2)

    text = f"{label}: {value:.1f} {unit}"
    cv2.putText(frame, text, (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)


def draw_car_scene(frame: np.ndarray, t_sec: float, distress_ratio: float) -> None:
    for y in range(HEIGHT):
        mix = y / HEIGHT
        b = int(lerp(30, 110, mix))
        g = int(lerp(45, 140, mix))
        r = int(lerp(70, 210, mix))
        frame[y, :] = (b, g, r)

    cv2.rectangle(frame, (0, 520), (WIDTH, HEIGHT), (35, 35, 35), -1)
    for i in range(0, WIDTH, 90):
        cv2.rectangle(frame, (i, 615), (i + 45, 625), (220, 220, 220), -1)

    car_x, car_y = 250, 300
    car_w, car_h = 780, 230
    cv2.rectangle(frame, (car_x, car_y + 40), (car_x + car_w, car_y + car_h), (35, 35, 35), -1)
    cv2.rectangle(frame, (car_x + 120, car_y), (car_x + 660, car_y + 80), (35, 35, 35), -1)
    cv2.rectangle(frame, (car_x + 145, car_y + 15), (car_x + 380, car_y + 95), (150, 120, 90), -1)
    cv2.rectangle(frame, (car_x + 420, car_y + 15), (car_x + 635, car_y + 95), (150, 120, 90), -1)

    cv2.circle(frame, (car_x + 180, car_y + car_h + 5), 55, (20, 20, 20), -1)
    cv2.circle(frame, (car_x + 600, car_y + car_h + 5), 55, (20, 20, 20), -1)
    cv2.circle(frame, (car_x + 180, car_y + car_h + 5), 25, (120, 120, 120), -1)
    cv2.circle(frame, (car_x + 600, car_y + car_h + 5), 25, (120, 120, 120), -1)

    child_x = car_x + 500
    child_y = car_y + 130
    breath_wave = 10 * math.sin(t_sec * 5.5)
    head_shift = int(5 * math.sin(t_sec * 1.8))

    cv2.circle(frame, (child_x, child_y - 45 + head_shift), 24, (60, 80, 210), -1)
    cv2.rectangle(frame, (child_x - 24, child_y - 18), (child_x + 24, child_y + 45), (60, 80, 210), -1)

    wave_color = (30, 30, int(130 + 110 * distress_ratio))
    for i in range(3):
        radius = int(20 + i * 18 + abs(breath_wave))
        cv2.circle(frame, (child_x + 50, child_y - 10), radius, wave_color, 2)

    cv2.rectangle(frame, (car_x + 35, car_y + 120), (car_x + 70, car_y + 165), (20, 20, 20), -1)
    cv2.rectangle(frame, (car_x + 39, car_y + 96), (car_x + 66, car_y + 125), (20, 20, 20), 3)


def make_video() -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (WIDTH, HEIGHT))

    for frame_idx in range(TOTAL_FRAMES):
        t = frame_idx / FPS
        progress = t / DURATION_SEC

        temp_c = lerp(31.0, 51.5, progress)
        co2_ppm = lerp(700.0, 3800.0, progress)
        distress = min(1.0, max(0.0, (progress - 0.15) / 0.75))

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_car_scene(frame, t, distress)

        draw_panel(frame, 20, 18, WIDTH - 40, 86, color=(18, 18, 18))
        cv2.putText(frame, "SCENARIO 1 - VIDEO 1", (42, 55), cv2.FONT_HERSHEY_DUPLEX, 0.95, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(frame, "Child inside locked car | AC OFF | Air quality and heat risk escalating", (42, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (210, 210, 210), 2, cv2.LINE_AA)

        draw_panel(frame, 22, 110, 520, 170)
        draw_progress_bar(frame, 44, 165, 470, 26, temp_c, 60.0, 40.0, "Cabin Temp", "C")
        draw_progress_bar(frame, 44, 232, 470, 26, co2_ppm, 5000.0, 2000.0, "CO2 Level", "ppm")

        draw_panel(frame, 560, 110, 698, 170)
        breathing_status = "MILD DISTRESS"
        if distress > 0.5:
            breathing_status = "MODERATE DISTRESS"
        if distress > 0.8:
            breathing_status = "SEVERE DISTRESS"

        cv2.putText(frame, "Vehicle: LOCKED", (590, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "A/C: OFF", (590, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Breathing: {breathing_status}", (590, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)

        draw_panel(frame, 22, 628, WIDTH - 44, 70)
        cv2.putText(frame, f"Elapsed: {t:05.1f}s / 60.0s", (46, 673), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (240, 240, 240), 2, cv2.LINE_AA)

        if progress < 0.33:
            msg = "Initial risk detected: heat and CO2 beginning to climb."
            color = (120, 220, 255)
        elif progress < 0.66:
            msg = "Danger increasing: child discomfort and breathing strain observed."
            color = (70, 190, 255)
        elif progress < 0.88:
            msg = "Critical: cabin conditions unsafe. Immediate response needed."
            color = (0, 170, 255)
        else:
            msg = "EMERGENCY: trigger alerts, notify guardian, and contact responders."
            flash = int((math.sin(t * 10) + 1) * 0.5 * 255)
            color = (20, 20, flash)

        cv2.putText(frame, msg, (360, 673), cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 2, cv2.LINE_AA)

        if progress > 0.82:
            pulse = 8 + int(6 * (1 + math.sin(t * 8)))
            cv2.rectangle(frame, (905 - pulse, 300 - pulse), (1235 + pulse, 390 + pulse), (30, 30, 220), -1)
            cv2.rectangle(frame, (905 - pulse, 300 - pulse), (1235 + pulse, 390 + pulse), (235, 235, 235), 3)
            cv2.putText(frame, "HIGH PRIORITY ALERT", (940, 350), cv2.FONT_HERSHEY_DUPLEX, 0.95, (245, 245, 245), 2, cv2.LINE_AA)

        writer.write(frame)

    writer.release()


if __name__ == "__main__":
    make_video()
    print(f"Video generated: {OUTPUT_PATH}")
