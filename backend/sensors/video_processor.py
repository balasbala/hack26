"""
Optimized Video Processing Engine for AutoGuardian Grid.
Targets ~20 FPS on Raspberry Pi via:
- Smaller processing resolution
- Skip-frame face detection
- Lighter blur/morph kernels
- Efficient JPEG encoding
"""

import cv2
import numpy as np
import time
import base64
import os
import threading
from dataclasses import dataclass, field, asdict
from collections import deque
from pathlib import Path

from sensors.face_analyzer import FaceAnalyzer


PROCESS_W = 480
PROCESS_H = 360


@dataclass
class VideoAnalysis:
    timestamp: float = 0.0
    frame_number: int = 0
    occupant_detected: bool = False
    occupant_type: str = "none"
    occupant_state: str = "none"
    motion_level: float = 0.0
    motion_frequency: float = 0.0
    movement_intensity: float = 0.0
    contour_count: int = 0
    largest_contour_area: float = 0.0
    avg_motion_region_temp: float = 0.0

    face_detected: bool = False
    face_count: int = 0
    face_confidence: float = 0.0
    expression: str = "neutral"
    expression_confidence: float = 0.0
    distress_level: float = 0.0
    distress_description: str = ""

    is_crying: bool = False
    crying_confidence: float = 0.0
    crying_likelihood: float = 0.0
    is_gasping: bool = False
    gasping_confidence: float = 0.0
    is_in_pain: bool = False
    pain_confidence: float = 0.0
    is_struggling: bool = False
    struggling_detected: bool = False
    struggling_confidence: float = 0.0
    is_unconscious: bool = False
    unconscious_confidence: float = 0.0

    eyes_open: bool = True
    eyes_closed_duration: float = 0.0
    blink_rate: float = 0.0
    mouth_open: bool = False
    mouth_open_wide: bool = False
    mouth_aspect_ratio: float = 0.0
    head_drooped: bool = False
    head_tilt_angle: float = 0.0

    panting_likelihood: float = 0.0
    face_visible: bool = False
    confidence: float = 0.0
    annotated_frame_b64: str = ""
    thermal_frame_b64: str = ""
    fps: float = 0.0
    video_source: str = "none"

    def to_dict(self):
        return asdict(self)


class VideoProcessor:
    MOTION_THRESHOLD = 25
    MIN_CONTOUR_AREA = 300
    SIGNIFICANT_MOTION_AREA = 2000

    def __init__(self):
        self._cap = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_analysis = VideoAnalysis()

        self._bg_sub = None
        self._prev_gray = None
        self._motion_history = deque(maxlen=90)
        self._motion_events = deque(maxlen=120)

        self._occupant_type = "unknown"
        self._no_motion_count = 0
        self._high_motion_count = 0
        self._frame_count = 0
        self._start_time = time.time()
        self._fps = 0.0
        self._fps_frames = 0
        self._fps_time = time.time()

        self._video_source = "none"
        self._video_files = []
        self._current_video_idx = 0

        # Reusable kernels
        self._kern3 = np.ones((3, 3), np.uint8)
        self._kern5 = np.ones((5, 5), np.uint8)

        # AI Face Analyzer
        self._face_analyzer = FaceAnalyzer()

        # Skip thermal every other frame
        self._last_thermal_b64 = ""

    def start_file(self, video_path, occupant_type="unknown"):
        with self._lock:
            self._stop_internal()
            if not os.path.exists(video_path):
                return False, "File not found"
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                return False, "Cannot open video"
            self._init(occupant_type, "file:" + os.path.basename(video_path))
            self._running = True
            return True, "Processing started"

    def start_webcam(self, camera_id=0, occupant_type="unknown"):
        with self._lock:
            self._stop_internal()
            self._cap = cv2.VideoCapture(camera_id)
            if not self._cap.isOpened():
                return False, "Cannot open webcam"
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._init(occupant_type, "webcam:" + str(camera_id))
            self._running = True
            return True, "Webcam started"

    def load_video_folder(self, folder_path, occupant_type="unknown"):
        with self._lock:
            self._stop_internal()
            exts = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}
            folder = Path(folder_path)
            if not folder.exists():
                return False, "Folder not found"
            self._video_files = sorted([str(f) for f in folder.iterdir() if f.suffix.lower() in exts])
            if not self._video_files:
                return False, "No video files found"
            self._current_video_idx = 0
            self._cap = cv2.VideoCapture(self._video_files[0])
            if not self._cap.isOpened():
                return False, "Cannot open " + self._video_files[0]
            self._init(occupant_type, "folder:" + folder_path)
            self._running = True
            return True, "Loaded " + str(len(self._video_files)) + " videos"

    def _init(self, occupant_type, source):
        self._occupant_type = occupant_type
        self._video_source = source
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False)  # no shadow detection = faster
        self._prev_gray = None
        self._motion_history.clear()
        self._motion_events.clear()
        self._no_motion_count = 0
        self._high_motion_count = 0
        self._frame_count = 0
        self._start_time = time.time()
        self._fps = 0.0
        self._fps_frames = 0
        self._fps_time = time.time()
        self._last_thermal_b64 = ""
        self._face_analyzer.reset()

    def stop(self):
        with self._lock:
            self._stop_internal()

    def _stop_internal(self):
        self._running = False
        if self._cap and self._cap.isOpened():
            self._cap.release()
        self._cap = None
        self._video_source = "none"

    @property
    def is_running(self):
        return self._running

    def process_frame(self):
        with self._lock:
            if not self._running or not self._cap:
                return self._latest_analysis

            ret, frame = self._cap.read()
            if not ret:
                frame = self._next_video()
                if frame is None:
                    return self._latest_analysis

            self._frame_count += 1
            self._fps_frames += 1
            now = time.time()
            dt = now - self._fps_time
            if dt >= 1.0:
                self._fps = self._fps_frames / dt
                self._fps_frames = 0
                self._fps_time = now

            # Resize for processing
            frame = cv2.resize(frame, (PROCESS_W, PROCESS_H))
            analysis = self._analyze(frame)
            self._latest_analysis = analysis
            return analysis

    def _next_video(self):
        if self._video_files:
            self._current_video_idx = (self._current_video_idx + 1) % len(self._video_files)
            if self._current_video_idx == 0:
                self._reset_bg()
            self._cap.release()
            self._cap = cv2.VideoCapture(self._video_files[self._current_video_idx])
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._reset_bg()

        ret, frame = self._cap.read() if self._cap else (False, None)
        if not ret:
            self._running = False
            return None
        return frame

    def _reset_bg(self):
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False)
        self._prev_gray = None
        self._face_analyzer.reset()

    def _analyze(self, frame):
        a = VideoAnalysis()
        a.timestamp = time.time()
        a.frame_number = self._frame_count
        a.fps = round(self._fps, 1)
        a.video_source = self._video_source

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (11, 11), 0)

        # 1. Background subtraction (detectShadows=False for speed)
        fg = self._bg_sub.apply(frame)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kern3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, self._kern5)

        # 2. Contours
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sig_contours = [c for c in contours if cv2.contourArea(c) > self.MIN_CONTOUR_AREA]
        a.contour_count = len(sig_contours)

        largest = 0
        bboxes = []
        for c in sig_contours:
            area = cv2.contourArea(c)
            if area > largest:
                largest = area
            if area > self.SIGNIFICANT_MOTION_AREA:
                bboxes.append(cv2.boundingRect(c) + (area,))
        a.largest_contour_area = largest

        # 3. Frame diff
        intensity = 0.0
        if self._prev_gray is not None:
            diff = cv2.absdiff(self._prev_gray, gray_blur)
            _, thresh = cv2.threshold(diff, self.MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
            intensity = cv2.countNonZero(thresh) / (gray.shape[0] * gray.shape[1]) * 100
        self._prev_gray = gray_blur

        a.movement_intensity = round(intensity, 2)
        motion = min(100, intensity * 10)
        a.motion_level = round(motion, 1)
        self._motion_history.append(motion)

        # 4. Motion frequency
        if motion > 5:
            self._motion_events.append(time.time())
        cutoff = time.time() - 60
        a.motion_frequency = sum(1 for t in self._motion_events if t > cutoff)

        # 5. Face analysis
        fr = self._face_analyzer.analyze(frame, self._occupant_type)

        a.face_detected = fr.face_detected
        a.face_visible = fr.face_detected
        a.face_count = fr.face_count
        a.face_confidence = fr.face_confidence
        a.expression = fr.expression
        a.expression_confidence = fr.expression_confidence
        a.distress_level = fr.distress_level
        a.distress_description = fr.distress_description
        a.is_crying = fr.is_crying
        a.crying_confidence = fr.crying_confidence
        a.crying_likelihood = fr.crying_confidence
        a.is_gasping = fr.is_gasping
        a.gasping_confidence = fr.gasping_confidence
        a.is_in_pain = fr.is_in_pain
        a.pain_confidence = fr.pain_confidence
        a.is_struggling = fr.is_struggling or motion > 70
        a.struggling_detected = a.is_struggling
        a.struggling_confidence = max(fr.struggling_confidence, motion/100 if motion > 60 else 0)
        a.is_unconscious = fr.is_unconscious
        a.unconscious_confidence = fr.unconscious_confidence
        a.eyes_open = fr.eyes_open
        a.eyes_closed_duration = fr.eyes_closed_duration
        a.blink_rate = fr.blink_rate
        a.mouth_open = fr.mouth_open
        a.mouth_open_wide = fr.mouth_open_wide
        a.mouth_aspect_ratio = fr.mouth_aspect_ratio
        a.head_drooped = fr.head_drooped
        a.head_tilt_angle = fr.head_tilt_angle

        # 6. Occupant detection
        has_face = fr.face_detected
        has_big = largest > self.SIGNIFICANT_MOTION_AREA
        has_any = len(sig_contours) > 0
        a.occupant_detected = has_face or has_big or (has_any and self._frame_count > 20)
        a.occupant_type = self._occupant_type if a.occupant_detected else "none"
        sigs = []
        if has_face: sigs.append(fr.face_confidence)
        if has_big: sigs.append(0.7)
        if has_any: sigs.append(0.5)
        a.confidence = max(sigs) if sigs else 0.0

        # 7. State
        a.occupant_state = self._classify_state(a, fr, motion)

        # Pet panting
        if self._occupant_type == "pet" and motion > 50:
            a.panting_likelihood = min(1.0, motion / 80)

        # 8. Annotated frame
        annotated = frame.copy()
        if fr.face_detected:
            annotated = self._face_analyzer.draw_analysis(annotated, fr)
        self._draw_overlay(annotated, a, bboxes)
        a.annotated_frame_b64 = self._to_b64(annotated)

        # 9. Thermal (every other frame to save time)
        if self._frame_count % 2 == 0:
            thermal = self._thermal(frame, fg)
            self._last_thermal_b64 = self._to_b64(thermal)
        a.thermal_frame_b64 = self._last_thermal_b64

        return a

    def _classify_state(self, a, fr, motion):
        if not a.occupant_detected:
            return "none"

        # Face expression priority
        if fr.face_detected and fr.distress_level > 0:
            if fr.is_unconscious: return "unconscious"
            if fr.distress_level > 60: return "distressed"
            if fr.distress_level > 30: return "restless"

        # Motion based
        if len(self._motion_history) >= 5:
            avg = sum(list(self._motion_history)[-20:]) / min(20, len(self._motion_history))
        else:
            avg = motion

        if motion < 3:
            self._no_motion_count += 1
            self._high_motion_count = 0
        elif motion > 50:
            self._high_motion_count += 1
            self._no_motion_count = 0
        else:
            self._no_motion_count = max(0, self._no_motion_count - 1)
            self._high_motion_count = max(0, self._high_motion_count - 1)

        if self._no_motion_count > 45: return "unconscious"
        if avg > 75 or self._high_motion_count > 30: return "distressed"
        if avg > 45: return "restless"
        if avg <= 15: return "calm"
        return "restless"

    def _draw_overlay(self, frame, a, bboxes):
        h, w = frame.shape[:2]
        colors = {"none":(128,128,128), "calm":(0,200,100), "restless":(0,180,255),
                  "distressed":(0,100,255), "unconscious":(0,0,255)}
        color = colors.get(a.occupant_state, (128,128,128))

        if not a.face_detected:
            for (x, y, bw, bh, area) in bboxes:
                cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, 2)

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 30), (0,0,0), -1)
        cv2.putText(frame, "AutoGuardian Grid - AI Analysis", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,220,220), 1)

        # Bottom bar
        cv2.rectangle(frame, (0, h-70), (w, h), (0,0,0), -1)
        cv2.rectangle(frame, (0, h-70), (w, h-67), color, -1)

        state = a.occupant_state.upper()
        desc = a.distress_description
        if desc and desc != "Normal":
            state += " - " + desc[:55]
        cv2.putText(frame, state, (8, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

        # Indicator chips
        chips = []
        if a.is_crying: chips.append("CRYING")
        if a.is_gasping: chips.append("GASPING")
        if a.is_in_pain: chips.append("PAIN")
        if a.is_struggling: chips.append("STRUGGLING")
        if a.is_unconscious: chips.append("UNRESPONSIVE")

        xp = 8
        for label in chips:
            tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
            cv2.rectangle(frame, (xp-1, h-38), (xp+tw+6, h-23), (0,0,220), -1)
            cv2.putText(frame, label, (xp+3, h-26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
            xp += tw + 10

        if not chips:
            cv2.putText(frame, "No distress", (8, h-28), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,180,0), 1)

        info = "Motion:{:.0f}% Distress:{:.0f}% Face:{} FPS:{:.0f}".format(
            a.motion_level, a.distress_level, "Y" if a.face_detected else "N", a.fps)
        cv2.putText(frame, info, (8, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (140,140,140), 1)

        # Flash on critical
        if a.distress_level > 60 or a.occupant_state in ("distressed", "unconscious"):
            if int(time.time() * 3) % 2 == 0:
                cv2.rectangle(frame, (0,0), (w,h), (0,0,255), 3)

    def _thermal(self, frame, fg):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        t = cv2.applyColorMap(clahe.apply(gray), cv2.COLORMAP_JET)
        hot = cv2.applyColorMap(fg, cv2.COLORMAP_HOT)
        t = cv2.addWeighted(t, 0.7, hot, 0.3, 0)
        cv2.putText(t, "THERMAL", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        return t

    def _to_b64(self, frame):
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 55])
        return base64.b64encode(buf).decode('utf-8')

    def get_latest(self):
        with self._lock:
            return self._latest_analysis

    def list_video_files(self, folder_path):
        exts = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}
        folder = Path(folder_path)
        if not folder.exists():
            return []
        return sorted([
            {"name": f.name, "path": str(f), "size_mb": round(f.stat().st_size/1024/1024, 2)}
            for f in folder.iterdir() if f.suffix.lower() in exts
        ], key=lambda x: x["name"])
