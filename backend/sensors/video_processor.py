"""
Video Processing Engine for AutoGuardian Grid.
Processes video streams/files using OpenCV + AI Face Analysis to detect:
- Occupant presence (child/pet/adult)
- Movement intensity and patterns
- Facial expression & distress (crying, gasping, pain, unconscious)
- Generates annotated frames for dashboard display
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

    # Expression & Distress (from face analyzer)
    face_detected: bool = False
    face_count: int = 0
    face_confidence: float = 0.0
    expression: str = "neutral"
    expression_confidence: float = 0.0
    distress_level: float = 0.0
    distress_description: str = ""

    # Specific distress flags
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

    # Eye & Mouth metrics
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
    """
    Processes video input (file or webcam) with integrated AI face analysis.
    Combines motion detection + facial expression recognition for distress assessment.
    """

    MOTION_THRESHOLD = 25
    MIN_CONTOUR_AREA = 500
    SIGNIFICANT_MOTION_AREA = 3000
    CALM_MOTION_MAX = 15
    RESTLESS_MOTION_MAX = 45
    DISTRESS_MOTION_MAX = 75

    def __init__(self):
        self._cap = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_analysis = VideoAnalysis()

        self._bg_subtractor = None
        self._prev_gray = None
        self._motion_history = deque(maxlen=150)
        self._motion_events = deque(maxlen=300)
        self._state_history = deque(maxlen=30)

        self._occupant_type = "unknown"
        self._no_motion_frames = 0
        self._high_motion_frames = 0
        self._frame_count = 0
        self._start_time = time.time()
        self._last_fps_time = time.time()
        self._fps = 0

        self._video_source = "none"
        self._video_files = []
        self._current_video_idx = 0

        # AI Face Analyzer
        self._face_analyzer = FaceAnalyzer()

    def start_file(self, video_path, occupant_type="unknown"):
        with self._lock:
            self._stop_internal()
            if not os.path.exists(video_path):
                return False, "File not found"
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                return False, "Cannot open video file"
            self._init_processing(occupant_type, "file:" + os.path.basename(video_path))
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
            self._init_processing(occupant_type, "webcam:" + str(camera_id))
            self._running = True
            return True, "Webcam started"

    def load_video_folder(self, folder_path, occupant_type="unknown"):
        with self._lock:
            self._stop_internal()
            video_exts = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}
            folder = Path(folder_path)
            if not folder.exists():
                return False, "Folder not found"
            self._video_files = sorted([
                str(f) for f in folder.iterdir()
                if f.suffix.lower() in video_exts
            ])
            if not self._video_files:
                return False, "No video files found in folder"
            self._current_video_idx = 0
            self._cap = cv2.VideoCapture(self._video_files[0])
            if not self._cap.isOpened():
                return False, "Cannot open " + self._video_files[0]
            self._init_processing(occupant_type, "folder:" + folder_path)
            self._running = True
            return True, "Loaded " + str(len(self._video_files)) + " videos"

    def _init_processing(self, occupant_type, source):
        self._occupant_type = occupant_type
        self._video_source = source
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True)
        self._prev_gray = None
        self._motion_history.clear()
        self._motion_events.clear()
        self._state_history.clear()
        self._no_motion_frames = 0
        self._high_motion_frames = 0
        self._frame_count = 0
        self._start_time = time.time()
        self._last_fps_time = time.time()
        self._fps = 0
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
                frame = self._try_next_video()
                if frame is None:
                    return self._latest_analysis

            self._frame_count += 1
            now = time.time()
            if now - self._last_fps_time >= 1.0:
                self._fps = self._frame_count / (now - self._start_time)
                self._last_fps_time = now

            frame = cv2.resize(frame, (640, 480))
            analysis = self._analyze_frame(frame)
            self._latest_analysis = analysis
            return analysis

    def _try_next_video(self):
        if self._video_files and self._current_video_idx < len(self._video_files) - 1:
            self._current_video_idx += 1
            self._cap.release()
            self._cap = cv2.VideoCapture(self._video_files[self._current_video_idx])
            ret, frame = self._cap.read()
            if ret:
                return frame
        elif self._video_files:
            self._current_video_idx = 0
            self._cap.release()
            self._cap = cv2.VideoCapture(self._video_files[0])
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50, detectShadows=True)
            self._prev_gray = None
            self._face_analyzer.reset()
            ret, frame = self._cap.read()
            if ret:
                return frame
        else:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=50, detectShadows=True)
            self._prev_gray = None
            self._face_analyzer.reset()
            ret, frame = self._cap.read()
            if ret:
                return frame

        self._running = False
        return None

    def _analyze_frame(self, frame):
        analysis = VideoAnalysis()
        analysis.timestamp = time.time()
        analysis.frame_number = self._frame_count
        analysis.fps = round(self._fps, 1)
        analysis.video_source = self._video_source

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)

        # --- 1. Background subtraction ---
        fg_mask = self._bg_subtractor.apply(frame)
        fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, np.ones((7, 7), np.uint8))

        # --- 2. Motion contours ---
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant_contours = [c for c in contours if cv2.contourArea(c) > self.MIN_CONTOUR_AREA]
        analysis.contour_count = len(significant_contours)

        total_motion_area = 0
        largest_area = 0
        bounding_boxes = []
        for contour in significant_contours:
            area = cv2.contourArea(contour)
            total_motion_area += area
            if area > largest_area:
                largest_area = area
            if area > self.SIGNIFICANT_MOTION_AREA:
                x, y, w, h = cv2.boundingRect(contour)
                bounding_boxes.append((x, y, w, h, area))

        analysis.largest_contour_area = largest_area

        # --- 3. Frame differencing ---
        motion_intensity = 0
        if self._prev_gray is not None:
            frame_diff = cv2.absdiff(self._prev_gray, gray_blur)
            _, thresh = cv2.threshold(frame_diff, self.MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
            motion_pixels = cv2.countNonZero(thresh)
            total_pixels = gray.shape[0] * gray.shape[1]
            motion_intensity = (motion_pixels / total_pixels) * 100
        self._prev_gray = gray_blur.copy()

        analysis.movement_intensity = round(motion_intensity, 2)
        motion_level = min(100, motion_intensity * 10)
        analysis.motion_level = round(motion_level, 1)
        self._motion_history.append(motion_level)

        # --- 4. Motion frequency ---
        if motion_level > 5:
            self._motion_events.append(time.time())
        cutoff = time.time() - 60
        analysis.motion_frequency = sum(1 for t in self._motion_events if t > cutoff)

        # --- 5. AI Face Analysis ---
        face_result = self._face_analyzer.analyze(frame, self._occupant_type)

        # Copy face analysis results
        analysis.face_detected = face_result.face_detected
        analysis.face_visible = face_result.face_detected
        analysis.face_count = face_result.face_count
        analysis.face_confidence = face_result.face_confidence
        analysis.expression = face_result.expression
        analysis.expression_confidence = face_result.expression_confidence
        analysis.distress_level = face_result.distress_level
        analysis.distress_description = face_result.distress_description

        analysis.is_crying = face_result.is_crying
        analysis.crying_confidence = face_result.crying_confidence
        analysis.crying_likelihood = face_result.crying_confidence
        analysis.is_gasping = face_result.is_gasping
        analysis.gasping_confidence = face_result.gasping_confidence
        analysis.is_in_pain = face_result.is_in_pain
        analysis.pain_confidence = face_result.pain_confidence
        analysis.is_struggling = face_result.is_struggling or motion_level > 70
        analysis.struggling_detected = analysis.is_struggling
        analysis.struggling_confidence = max(face_result.struggling_confidence,
                                              motion_level / 100 if motion_level > 60 else 0)
        analysis.is_unconscious = face_result.is_unconscious
        analysis.unconscious_confidence = face_result.unconscious_confidence

        analysis.eyes_open = face_result.eyes_open
        analysis.eyes_closed_duration = face_result.eyes_closed_duration
        analysis.blink_rate = face_result.blink_rate
        analysis.mouth_open = face_result.mouth_open
        analysis.mouth_open_wide = face_result.mouth_open_wide
        analysis.mouth_aspect_ratio = face_result.mouth_aspect_ratio
        analysis.head_drooped = face_result.head_drooped
        analysis.head_tilt_angle = face_result.head_tilt_angle

        # --- 6. Occupant detection (combine motion + face) ---
        has_face = face_result.face_detected
        has_large_motion = largest_area > self.SIGNIFICANT_MOTION_AREA
        has_motion = len(significant_contours) > 0

        analysis.occupant_detected = has_face or has_large_motion or (has_motion and self._frame_count > 30)
        analysis.occupant_type = self._occupant_type if analysis.occupant_detected else "none"

        confidence_signals = []
        if has_face:
            confidence_signals.append(face_result.face_confidence)
        if has_large_motion:
            confidence_signals.append(0.7)
        if has_motion:
            confidence_signals.append(0.5)
        analysis.confidence = max(confidence_signals) if confidence_signals else 0.0

        # --- 7. State classification (combine motion + face expression) ---
        analysis.occupant_state = self._classify_state(analysis, face_result)

        # Pet-specific
        if self._occupant_type == "pet":
            if motion_level > 50 and analysis.occupant_state in ("restless", "distressed"):
                analysis.panting_likelihood = min(1.0, motion_level / 80)

        # --- 8. Generate annotated frame ---
        annotated = frame.copy()
        # First apply face analysis overlay
        if face_result.face_detected:
            annotated = self._face_analyzer.draw_analysis(annotated, face_result)
        # Then add motion and system overlays
        self._draw_system_overlay(annotated, analysis, bounding_boxes)
        analysis.annotated_frame_b64 = self._frame_to_base64(annotated)

        # --- 9. Thermal view ---
        thermal = self._generate_thermal_view(frame, fg_mask)
        analysis.thermal_frame_b64 = self._frame_to_base64(thermal)

        return analysis

    def _classify_state(self, analysis, face_result):
        if not analysis.occupant_detected:
            return "none"

        motion = analysis.motion_level
        self._state_history.append(motion)

        # Face expression takes priority for state classification
        if face_result.face_detected and face_result.distress_level > 0:
            if face_result.is_unconscious:
                return "unconscious"
            if face_result.distress_level > 60:
                return "distressed"
            if face_result.distress_level > 30:
                return "restless"

        # Fall back to motion-based classification
        if len(self._motion_history) >= 5:
            avg_motion = sum(list(self._motion_history)[-30:]) / min(30, len(self._motion_history))
        else:
            avg_motion = motion

        if motion < 3:
            self._no_motion_frames += 1
            self._high_motion_frames = 0
        elif motion > 50:
            self._high_motion_frames += 1
            self._no_motion_frames = 0
        else:
            self._no_motion_frames = max(0, self._no_motion_frames - 1)
            self._high_motion_frames = max(0, self._high_motion_frames - 1)

        if self._no_motion_frames > 45 and analysis.occupant_detected:
            return "unconscious"
        if avg_motion > self.DISTRESS_MOTION_MAX or self._high_motion_frames > 30:
            return "distressed"
        if avg_motion > self.RESTLESS_MOTION_MAX:
            return "restless"
        if avg_motion <= self.CALM_MOTION_MAX:
            return "calm"
        return "restless"

    def _draw_system_overlay(self, frame, analysis, bboxes):
        h, w = frame.shape[:2]

        state_colors = {
            "none": (128, 128, 128), "calm": (0, 200, 100),
            "restless": (0, 180, 255), "distressed": (0, 100, 255),
            "unconscious": (0, 0, 255),
        }
        color = state_colors.get(analysis.occupant_state, (128, 128, 128))

        # Draw motion bounding boxes (only if no face overlay already drawn)
        if not analysis.face_detected:
            for (x, y, bw, bh, area) in bboxes:
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

        # Top bar
        cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 0), -1)
        cv2.putText(frame, "AutoGuardian Grid - AI Analysis",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 1)

        # Bottom status bar
        cv2.rectangle(frame, (0, h - 85), (w, h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, h - 85), (w, h - 81), color, -1)

        state_text = analysis.occupant_state.upper()
        if analysis.distress_description and analysis.distress_description != "Normal":
            state_text += " - " + analysis.distress_description[:60]

        cv2.putText(frame, state_text,
                    (10, h - 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Distress indicators at bottom
        indicators = []
        if analysis.is_crying:
            indicators.append(("CRYING", (0, 0, 255)))
        if analysis.is_gasping:
            indicators.append(("GASPING", (0, 50, 255)))
        if analysis.is_in_pain:
            indicators.append(("PAIN", (0, 100, 255)))
        if analysis.is_struggling:
            indicators.append(("STRUGGLING", (0, 140, 255)))
        if analysis.is_unconscious:
            indicators.append(("UNRESPONSIVE", (0, 0, 255)))

        if indicators:
            x_pos = 10
            for label, lcolor in indicators:
                tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
                cv2.rectangle(frame, (x_pos - 2, h - 45), (x_pos + tw + 8, h - 28), lcolor, -1)
                cv2.putText(frame, label, (x_pos + 3, h - 32),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                x_pos += tw + 14
        else:
            cv2.putText(frame, "No distress signals",
                        (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)

        # Motion + FPS info
        info_text = "Motion: {:.0f}%  Distress: {:.0f}%  Face: {}  FPS: {:.0f}".format(
            analysis.motion_level, analysis.distress_level,
            "Yes" if analysis.face_detected else "No", analysis.fps)
        cv2.putText(frame, info_text,
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        # Alert flash
        if analysis.occupant_state in ("distressed", "unconscious") or analysis.distress_level > 60:
            if int(time.time() * 3) % 2 == 0:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), 4)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                if analysis.distress_level > 60:
                    alert_text = analysis.distress_description[:50] if analysis.distress_description != "Normal" else "ALERT!"
                else:
                    alert_text = "DISTRESS DETECTED!" if analysis.occupant_state == "distressed" else "UNRESPONSIVE!"
                text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                tx = (w - text_size[0]) // 2
                cv2.rectangle(frame, (tx - 5, 42), (tx + text_size[0] + 5, 68), (0, 0, 0), -1)
                cv2.putText(frame, alert_text, (tx, 63),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    def _generate_thermal_view(self, frame, fg_mask):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        thermal = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)
        hot_mask = cv2.applyColorMap(fg_mask, cv2.COLORMAP_HOT)
        thermal = cv2.addWeighted(thermal, 0.7, hot_mask, 0.3, 0)
        cv2.putText(thermal, "THERMAL VIEW", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return thermal

    def _frame_to_base64(self, frame):
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buffer).decode('utf-8')

    def get_latest(self):
        with self._lock:
            return self._latest_analysis

    def list_video_files(self, folder_path):
        video_exts = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}
        folder = Path(folder_path)
        if not folder.exists():
            return []
        return sorted([
            {"name": f.name, "path": str(f), "size_mb": round(f.stat().st_size / 1024 / 1024, 2)}
            for f in folder.iterdir()
            if f.suffix.lower() in video_exts
        ], key=lambda x: x["name"])
