"""
Video Processing Engine for AutoGuardian Grid.
Processes video streams/files using OpenCV to detect:
- Occupant presence (child/pet)
- Movement intensity and patterns
- Behavioral state (calm, restless, distressed, unconscious)
- Generates annotated frames for dashboard display
"""

import cv2
import numpy as np
import time
import base64
import os
import threading
from dataclasses import dataclass, asdict
from collections import deque
from pathlib import Path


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
    crying_likelihood: float = 0.0
    panting_likelihood: float = 0.0
    struggling_detected: bool = False
    face_visible: bool = False
    eyes_open: bool = False
    confidence: float = 0.0
    annotated_frame_b64: str = ""
    thermal_frame_b64: str = ""
    fps: float = 0.0
    video_source: str = "none"

    def to_dict(self):
        return asdict(self)


class VideoProcessor:
    """
    Processes video input (file or webcam) to detect occupant presence,
    movement patterns, and behavioral state using computer vision.
    """

    # Motion detection thresholds
    MOTION_THRESHOLD = 25
    MIN_CONTOUR_AREA = 500
    SIGNIFICANT_MOTION_AREA = 3000

    # State classification thresholds
    CALM_MOTION_MAX = 15
    RESTLESS_MOTION_MAX = 45
    DISTRESS_MOTION_MAX = 75
    # Above DISTRESS_MOTION_MAX with high frequency = distressed
    # Very low motion for extended time = unconscious

    def __init__(self):
        self._cap = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_analysis = VideoAnalysis()
        self._latest_frame_b64 = ""
        self._latest_thermal_b64 = ""

        # Background subtractor for motion detection
        self._bg_subtractor = None
        self._prev_gray = None

        # Motion history for state classification
        self._motion_history = deque(maxlen=150)  # ~5 seconds at 30fps
        self._motion_events = deque(maxlen=300)    # motion event timestamps
        self._state_history = deque(maxlen=30)     # smooth state transitions

        # Occupant tracking
        self._occupant_type = "unknown"
        self._no_motion_frames = 0
        self._high_motion_frames = 0
        self._frame_count = 0
        self._start_time = time.time()
        self._last_fps_time = time.time()
        self._fps = 0

        # Video source info
        self._video_source = "none"
        self._video_files = []
        self._current_video_idx = 0

        # Face detection cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self._face_cascade = cv2.CascadeClassifier(cascade_path)

        # Upper body cascade for detecting people
        upper_body_path = cv2.data.haarcascades + 'haarcascade_upperbody.xml'
        self._body_cascade = cv2.CascadeClassifier(upper_body_path)

    def start_file(self, video_path, occupant_type="unknown"):
        """Start processing a video file."""
        with self._lock:
            self._stop_internal()
            if not os.path.exists(video_path):
                return False, "File not found"
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                return False, "Cannot open video file"
            self._init_processing(occupant_type, f"file:{os.path.basename(video_path)}")
            self._running = True
            return True, "Processing started"

    def start_webcam(self, camera_id=0, occupant_type="unknown"):
        """Start processing webcam feed."""
        with self._lock:
            self._stop_internal()
            self._cap = cv2.VideoCapture(camera_id)
            if not self._cap.isOpened():
                return False, "Cannot open webcam"
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._init_processing(occupant_type, f"webcam:{camera_id}")
            self._running = True
            return True, "Webcam started"

    def load_video_folder(self, folder_path, occupant_type="unknown"):
        """Load all video files from a folder for sequential processing."""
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
                return False, f"Cannot open {self._video_files[0]}"
            self._init_processing(occupant_type, f"folder:{folder_path}")
            self._running = True
            return True, f"Loaded {len(self._video_files)} videos"

    def _init_processing(self, occupant_type, source):
        self._occupant_type = occupant_type
        self._video_source = source
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=True
        )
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
        """
        Process one frame from the video source.
        Returns VideoAnalysis with annotated frame.
        Call this in a loop or timer.
        """
        with self._lock:
            if not self._running or not self._cap:
                return self._latest_analysis

            ret, frame = self._cap.read()
            if not ret:
                # Try next video in folder
                if self._video_files and self._current_video_idx < len(self._video_files) - 1:
                    self._current_video_idx += 1
                    self._cap.release()
                    self._cap = cv2.VideoCapture(self._video_files[self._current_video_idx])
                    ret, frame = self._cap.read()
                    if not ret:
                        self._running = False
                        return self._latest_analysis
                elif self._video_files:
                    # Loop back to first video
                    self._current_video_idx = 0
                    self._cap.release()
                    self._cap = cv2.VideoCapture(self._video_files[0])
                    self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                        history=500, varThreshold=50, detectShadows=True
                    )
                    self._prev_gray = None
                    ret, frame = self._cap.read()
                    if not ret:
                        self._running = False
                        return self._latest_analysis
                else:
                    # Single file: loop it
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                        history=500, varThreshold=50, detectShadows=True
                    )
                    self._prev_gray = None
                    ret, frame = self._cap.read()
                    if not ret:
                        self._running = False
                        return self._latest_analysis

            self._frame_count += 1

            # FPS calculation
            now = time.time()
            if now - self._last_fps_time >= 1.0:
                self._fps = self._frame_count / (now - self._start_time)
                self._last_fps_time = now

            # Resize for processing efficiency
            frame = cv2.resize(frame, (640, 480))
            analysis = self._analyze_frame(frame)
            self._latest_analysis = analysis
            return analysis

    def _analyze_frame(self, frame):
        """Core frame analysis pipeline."""
        analysis = VideoAnalysis()
        analysis.timestamp = time.time()
        analysis.frame_number = self._frame_count
        analysis.fps = round(self._fps, 1)
        analysis.video_source = self._video_source

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        # --- 1. Background subtraction for motion detection ---
        fg_mask = self._bg_subtractor.apply(frame)
        # Remove shadows (shadow pixels = 127 in MOG2)
        fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, np.ones((7, 7), np.uint8))

        # --- 2. Find contours (motion regions) ---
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

        # --- 3. Frame differencing for motion intensity ---
        motion_intensity = 0
        if self._prev_gray is not None:
            frame_diff = cv2.absdiff(self._prev_gray, gray)
            _, thresh = cv2.threshold(frame_diff, self.MOTION_THRESHOLD, 255, cv2.THRESH_BINARY)
            motion_pixels = cv2.countNonZero(thresh)
            total_pixels = gray.shape[0] * gray.shape[1]
            motion_intensity = (motion_pixels / total_pixels) * 100
        self._prev_gray = gray.copy()

        analysis.movement_intensity = round(motion_intensity, 2)

        # Normalize motion level to 0-100
        motion_level = min(100, motion_intensity * 10)
        analysis.motion_level = round(motion_level, 1)
        self._motion_history.append(motion_level)

        # --- 4. Motion frequency (movements per minute) ---
        if motion_level > 5:
            self._motion_events.append(time.time())
        # Count events in last 60 seconds
        cutoff = time.time() - 60
        recent_events = sum(1 for t in self._motion_events if t > cutoff)
        analysis.motion_frequency = recent_events

        # --- 5. Face detection ---
        faces = self._face_cascade.detectMultiScale(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
        )
        analysis.face_visible = len(faces) > 0

        # --- 6. Body detection ---
        bodies = self._body_cascade.detectMultiScale(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            scaleFactor=1.1, minNeighbors=3, minSize=(50, 50)
        )

        # --- 7. Occupant detection ---
        has_motion = len(significant_contours) > 0
        has_body = len(bodies) > 0 or len(faces) > 0
        has_large_motion = largest_area > self.SIGNIFICANT_MOTION_AREA

        analysis.occupant_detected = has_body or has_large_motion or (has_motion and self._frame_count > 30)
        analysis.occupant_type = self._occupant_type if analysis.occupant_detected else "none"

        # Confidence based on detection signals
        confidence_signals = []
        if has_body:
            confidence_signals.append(0.9)
        if len(faces) > 0:
            confidence_signals.append(0.95)
        if has_large_motion:
            confidence_signals.append(0.7)
        if has_motion:
            confidence_signals.append(0.5)
        analysis.confidence = max(confidence_signals) if confidence_signals else 0.0

        # --- 8. State classification ---
        analysis.occupant_state = self._classify_state(analysis)

        # --- 9. Distress indicators ---
        if analysis.occupant_state == "distressed":
            analysis.struggling_detected = True
            if self._occupant_type == "child":
                analysis.crying_likelihood = min(1.0, motion_level / 80)
            elif self._occupant_type == "pet":
                analysis.panting_likelihood = min(1.0, motion_level / 70)

        # --- 10. Generate annotated frame ---
        annotated = frame.copy()
        self._draw_annotations(annotated, analysis, bounding_boxes, faces, bodies)
        analysis.annotated_frame_b64 = self._frame_to_base64(annotated)

        # --- 11. Generate thermal-style visualization ---
        thermal = self._generate_thermal_view(frame, fg_mask)
        analysis.thermal_frame_b64 = self._frame_to_base64(thermal)

        return analysis

    def _classify_state(self, analysis):
        """Classify occupant behavioral state from motion patterns."""
        if not analysis.occupant_detected:
            return "none"

        motion = analysis.motion_level
        self._state_history.append(motion)

        # Average motion over recent history
        if len(self._motion_history) >= 5:
            avg_motion = sum(list(self._motion_history)[-30:]) / min(30, len(self._motion_history))
            recent_avg = sum(list(self._motion_history)[-5:]) / 5
        else:
            avg_motion = motion
            recent_avg = motion

        # Track sustained low/high motion
        if motion < 3:
            self._no_motion_frames += 1
            self._high_motion_frames = 0
        elif motion > 50:
            self._high_motion_frames += 1
            self._no_motion_frames = 0
        else:
            self._no_motion_frames = max(0, self._no_motion_frames - 1)
            self._high_motion_frames = max(0, self._high_motion_frames - 1)

        # Unconscious: very low motion for extended period (>3 sec at ~15fps)
        if self._no_motion_frames > 45 and analysis.occupant_detected:
            return "unconscious"

        # Distressed: high erratic motion, high frequency
        if avg_motion > self.DISTRESS_MOTION_MAX or self._high_motion_frames > 30:
            return "distressed"

        # Restless: moderate motion, increasing trend
        if avg_motion > self.RESTLESS_MOTION_MAX or (recent_avg > avg_motion * 1.5 and avg_motion > 20):
            return "restless"

        # Calm: low steady motion
        if avg_motion <= self.CALM_MOTION_MAX:
            return "calm"

        return "restless"

    def _draw_annotations(self, frame, analysis, bboxes, faces, bodies):
        """Draw detection overlays on the frame."""
        h, w = frame.shape[:2]

        # State colors
        state_colors = {
            "none": (128, 128, 128),
            "calm": (0, 200, 100),
            "restless": (0, 180, 255),
            "distressed": (0, 100, 255),
            "unconscious": (0, 0, 255),
        }
        color = state_colors.get(analysis.occupant_state, (128, 128, 128))

        # Draw motion bounding boxes
        for (x, y, bw, bh, area) in bboxes:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

        # Draw face detections
        for (fx, fy, fw, fh) in faces:
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 2)
            cv2.putText(frame, "FACE", (fx, fy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

        # Draw body detections
        for (bx, by, bw, bh) in bodies:
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (200, 200, 0), 2)

        # Top-left: system info
        cv2.rectangle(frame, (0, 0), (w, 36), (0, 0, 0), -1)
        cv2.putText(frame, "AutoGuardian Grid - Live Analysis",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 1)

        # Status bar at bottom
        bar_color = color
        cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, h - 80), (w, h - 76), bar_color, -1)

        state_text = analysis.occupant_state.upper()
        if analysis.struggling_detected:
            state_text += " - STRUGGLING!"

        cv2.putText(frame, f"State: {state_text}",
                    (10, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"Motion: {analysis.motion_level:.0f}%  |  Confidence: {analysis.confidence:.0f}%",
                    (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f"Type: {analysis.occupant_type}  |  Frame: {analysis.frame_number}",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

        # Motion level bar
        bar_x = w - 160
        bar_w = 140
        cv2.rectangle(frame, (bar_x, h - 65), (bar_x + bar_w, h - 50), (50, 50, 50), -1)
        fill_w = int(bar_w * min(1, analysis.motion_level / 100))
        cv2.rectangle(frame, (bar_x, h - 65), (bar_x + fill_w, h - 50), color, -1)
        cv2.putText(frame, "MOTION", (bar_x, h - 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)

        # Alert flash for critical states
        if analysis.occupant_state in ("distressed", "unconscious"):
            if int(time.time() * 3) % 2 == 0:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 255), 4)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
                alert_text = "DISTRESS DETECTED!" if analysis.occupant_state == "distressed" else "UNRESPONSIVE!"
                text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
                tx = (w - text_size[0]) // 2
                cv2.putText(frame, alert_text, (tx, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    def _generate_thermal_view(self, frame, fg_mask):
        """Generate a thermal-camera-style visualization."""
        # Convert to grayscale and apply colormap
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Apply thermal colormap (COLORMAP_JET simulates thermal)
        thermal = cv2.applyColorMap(enhanced, cv2.COLORMAP_JET)

        # Highlight motion areas as "hot spots"
        motion_highlight = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
        hot_mask = cv2.applyColorMap(fg_mask, cv2.COLORMAP_HOT)
        # Blend motion hotspots
        thermal = cv2.addWeighted(thermal, 0.7, hot_mask, 0.3, 0)

        # Add thermal overlay text
        cv2.putText(thermal, "THERMAL VIEW", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return thermal

    def _frame_to_base64(self, frame):
        """Convert frame to base64 JPEG string."""
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buffer).decode('utf-8')

    def get_latest(self):
        """Get latest analysis result (thread-safe)."""
        with self._lock:
            return self._latest_analysis

    def list_video_files(self, folder_path):
        """List available video files in a folder."""
        video_exts = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}
        folder = Path(folder_path)
        if not folder.exists():
            return []
        return sorted([
            {"name": f.name, "path": str(f), "size_mb": round(f.stat().st_size / 1024 / 1024, 2)}
            for f in folder.iterdir()
            if f.suffix.lower() in video_exts
        ], key=lambda x: x["name"])
