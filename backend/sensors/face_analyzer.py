"""
Advanced Face & Expression Analyzer for AutoGuardian Grid.
Uses OpenCV YuNet face detection (5 landmarks) + geometric analysis
to detect distress signals: crying, gasping, pain, unconsciousness.
Works for adults, children, and pets (motion-based for pets).
"""

import cv2
import numpy as np
import time
import math
from dataclasses import dataclass, asdict
from collections import deque
from pathlib import Path


@dataclass
class FaceAnalysisResult:
    """Detailed facial expression and distress analysis."""
    # Detection
    face_detected: bool = False
    face_count: int = 0
    face_confidence: float = 0.0
    face_bbox: list = None  # [x, y, w, h]

    # Landmark positions
    right_eye: list = None
    left_eye: list = None
    nose_tip: list = None
    right_mouth: list = None
    left_mouth: list = None

    # Eye Analysis
    eye_aspect_ratio: float = 0.0
    eyes_open: bool = True
    eyes_closed_duration: float = 0.0  # seconds
    blink_rate: float = 0.0  # blinks per minute

    # Mouth Analysis
    mouth_aspect_ratio: float = 0.0
    mouth_open: bool = False
    mouth_open_wide: bool = False  # gasping indicator
    mouth_movement_rate: float = 0.0

    # Head Pose
    head_tilt_angle: float = 0.0
    head_drooped: bool = False
    head_movement_rate: float = 0.0

    # Expression Classification
    expression: str = "neutral"  # neutral, distress, crying, gasping, pain, unconscious
    expression_confidence: float = 0.0

    # Distress Indicators
    is_crying: bool = False
    crying_confidence: float = 0.0
    is_gasping: bool = False
    gasping_confidence: float = 0.0
    is_in_pain: bool = False
    pain_confidence: float = 0.0
    is_struggling: bool = False
    struggling_confidence: float = 0.0
    is_unconscious: bool = False
    unconscious_confidence: float = 0.0

    # Overall
    distress_level: float = 0.0  # 0-100
    distress_description: str = ""

    def __post_init__(self):
        if self.face_bbox is None:
            self.face_bbox = []
        if self.right_eye is None:
            self.right_eye = []
        if self.left_eye is None:
            self.left_eye = []
        if self.nose_tip is None:
            self.nose_tip = []
        if self.right_mouth is None:
            self.right_mouth = []
        if self.left_mouth is None:
            self.left_mouth = []

    def to_dict(self):
        return asdict(self)


class FaceAnalyzer:
    """
    Advanced facial analysis using YuNet detection + geometric expression analysis.
    Detects: crying, gasping for air, pain, struggling, unconsciousness.
    """

    # Thresholds calibrated for distress detection
    MOUTH_OPEN_THRESHOLD = 0.35
    MOUTH_WIDE_THRESHOLD = 0.55  # gasping
    EYE_CLOSED_THRESHOLD = 0.2
    HEAD_DROOP_ANGLE = 25  # degrees
    UNCONSCIOUS_EYES_CLOSED_SEC = 5.0
    GASPING_MOUTH_FREQUENCY = 8  # times per minute rapid open/close

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = str(Path(__file__).parent.parent / "models")

        yunet_path = str(Path(model_dir) / "face_detection_yunet.onnx")
        self._detector = None
        self._input_size = (320, 320)

        try:
            self._detector = cv2.FaceDetectorYN.create(
                yunet_path, "", self._input_size,
                score_threshold=0.5,
                nms_threshold=0.3,
                top_k=5000
            )
        except Exception as e:
            print(f"[FaceAnalyzer] YuNet load failed: {e}, falling back to Haar")
            self._detector = None

        # Haar cascade fallback
        self._haar_face = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self._haar_eye = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml')
        self._haar_cat = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalcatface_extended.xml')

        # Temporal tracking
        self._eye_state_history = deque(maxlen=300)  # ~10 sec at 30fps
        self._mouth_state_history = deque(maxlen=300)
        self._head_pos_history = deque(maxlen=300)
        self._blink_times = deque(maxlen=100)
        self._mouth_change_times = deque(maxlen=100)
        self._expression_history = deque(maxlen=60)

        self._eyes_closed_since = None
        self._prev_mouth_open = False
        self._prev_eyes_open = True

    def analyze(self, frame, occupant_type="unknown"):
        """
        Analyze a frame for facial expression and distress signals.
        Returns FaceAnalysisResult.
        """
        result = FaceAnalysisResult()

        if frame is None:
            return result

        h, w = frame.shape[:2]

        if occupant_type == "pet":
            return self._analyze_pet(frame, result)

        # --- Face Detection ---
        faces = self._detect_faces(frame, w, h)

        if faces is None or len(faces) == 0:
            result.face_detected = False
            # Track as potential unconscious (no face visible = face down)
            self._eye_state_history.append(0)
            self._mouth_state_history.append(0)
            return result

        result.face_detected = True
        result.face_count = len(faces)

        # Use the largest/most confident face
        face = faces[0]
        self._parse_face_data(face, result, w, h)

        # --- Geometric Expression Analysis ---
        if result.right_eye and result.left_eye and result.nose_tip:
            self._analyze_eyes(result)
            self._analyze_mouth(result)
            self._analyze_head_pose(result, w, h)

        # --- Temporal Pattern Analysis ---
        self._analyze_temporal_patterns(result)

        # --- Classify Expression ---
        self._classify_expression(result)

        # --- Calculate Distress Level ---
        self._calculate_distress(result)

        self._expression_history.append(result.expression)

        return result

    def _detect_faces(self, frame, w, h):
        """Detect faces using YuNet or Haar fallback."""
        if self._detector is not None:
            try:
                self._detector.setInputSize((w, h))
                _, faces = self._detector.detect(frame)
                if faces is not None and len(faces) > 0:
                    return faces
            except Exception:
                pass

        # Haar fallback
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        haar_faces = self._haar_face.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))

        if len(haar_faces) == 0:
            return None

        # Convert Haar results to YuNet-like format with estimated landmarks
        results = []
        for (x, y, fw, fh) in haar_faces:
            face_data = np.zeros(15)
            face_data[0:4] = [x, y, fw, fh]
            # Estimate landmarks from bounding box
            face_data[4] = x + fw * 0.3   # right eye x
            face_data[5] = y + fh * 0.35  # right eye y
            face_data[6] = x + fw * 0.7   # left eye x
            face_data[7] = y + fh * 0.35  # left eye y
            face_data[8] = x + fw * 0.5   # nose x
            face_data[9] = y + fh * 0.55  # nose y
            face_data[10] = x + fw * 0.35  # right mouth x
            face_data[11] = y + fh * 0.75  # right mouth y
            face_data[12] = x + fw * 0.65  # left mouth x
            face_data[13] = y + fh * 0.75  # left mouth y
            face_data[14] = 0.7  # confidence estimate

            # Try to detect eyes within face ROI for better accuracy
            face_roi = gray[y:y+fh, x:x+fw]
            eyes = self._haar_eye.detectMultiScale(
                face_roi, scaleFactor=1.1, minNeighbors=5,
                minSize=(20, 20), maxSize=(fw//3, fh//3))
            if len(eyes) >= 2:
                # Sort by x to get right and left
                eyes = sorted(eyes, key=lambda e: e[0])
                ex1, ey1, ew1, eh1 = eyes[0]
                ex2, ey2, ew2, eh2 = eyes[-1]
                face_data[4] = x + ex1 + ew1 / 2
                face_data[5] = y + ey1 + eh1 / 2
                face_data[6] = x + ex2 + ew2 / 2
                face_data[7] = y + ey2 + eh2 / 2
                face_data[14] = 0.85  # higher confidence with eye detection

            results.append(face_data)

        return np.array(results) if results else None

    def _parse_face_data(self, face, result, w, h):
        """Parse YuNet face detection output into result."""
        result.face_bbox = [int(face[0]), int(face[1]), int(face[2]), int(face[3])]
        result.face_confidence = float(face[14])
        result.right_eye = [float(face[4]), float(face[5])]
        result.left_eye = [float(face[6]), float(face[7])]
        result.nose_tip = [float(face[8]), float(face[9])]
        result.right_mouth = [float(face[10]), float(face[11])]
        result.left_mouth = [float(face[12]), float(face[13])]

    def _analyze_eyes(self, result):
        """Analyze eye state from landmarks."""
        re = result.right_eye
        le = result.left_eye
        nose = result.nose_tip

        # Eye distance (inter-ocular distance for normalization)
        eye_dist = math.dist(re, le)
        if eye_dist < 1:
            return

        # Estimate eye openness from vertical position relative to face geometry
        # When eyes close, the eye landmarks move slightly toward each other vertically
        face_h = result.face_bbox[3] if result.face_bbox else 100

        # Eye aspect ratio approximation from landmark positions
        # Use distance from eye to nose-eye midpoint as proxy
        re_nose_dist = math.dist(re, nose)
        le_nose_dist = math.dist(le, nose)
        expected_dist = eye_dist * 0.7  # expected distance from eye to nose

        # Normalized eye "openness" - when eyes close, face geometry changes subtly
        ear = (re_nose_dist + le_nose_dist) / (2 * expected_dist) if expected_dist > 0 else 1.0
        result.eye_aspect_ratio = round(ear, 3)

        # Track eye state over time for better detection
        result.eyes_open = ear > self.EYE_CLOSED_THRESHOLD

        self._eye_state_history.append(1 if result.eyes_open else 0)

        # Track eyes closed duration
        now = time.time()
        if not result.eyes_open:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
            result.eyes_closed_duration = now - self._eyes_closed_since
        else:
            if self._eyes_closed_since is not None and self._prev_eyes_open is False:
                # Blink detected
                self._blink_times.append(now)
            self._eyes_closed_since = None
            result.eyes_closed_duration = 0

        self._prev_eyes_open = result.eyes_open

        # Blink rate (per minute)
        cutoff = now - 60
        recent_blinks = sum(1 for t in self._blink_times if t > cutoff)
        result.blink_rate = recent_blinks

    def _analyze_mouth(self, result):
        """Analyze mouth state for gasping/crying detection."""
        rm = result.right_mouth
        lm = result.left_mouth
        nose = result.nose_tip

        if not rm or not lm or not nose:
            return

        # Mouth width
        mouth_width = math.dist(rm, lm)
        if mouth_width < 1:
            return

        # Mouth center
        mouth_center_y = (rm[1] + lm[1]) / 2

        # Distance from nose to mouth (vertical gap indicates mouth openness)
        nose_to_mouth = mouth_center_y - nose[1]

        # Normalize by face height
        face_h = result.face_bbox[3] if result.face_bbox and result.face_bbox[3] > 0 else 100

        # Mouth aspect ratio (mouth opening relative to face)
        mar = nose_to_mouth / face_h if face_h > 0 else 0
        result.mouth_aspect_ratio = round(max(0, mar), 3)

        result.mouth_open = mar > self.MOUTH_OPEN_THRESHOLD
        result.mouth_open_wide = mar > self.MOUTH_WIDE_THRESHOLD

        # Track mouth state changes
        now = time.time()
        self._mouth_state_history.append(1 if result.mouth_open else 0)

        if result.mouth_open != self._prev_mouth_open:
            self._mouth_change_times.append(now)
        self._prev_mouth_open = result.mouth_open

        # Mouth movement rate (changes per minute)
        cutoff = now - 60
        recent_changes = sum(1 for t in self._mouth_change_times if t > cutoff)
        result.mouth_movement_rate = recent_changes

    def _analyze_head_pose(self, result, frame_w, frame_h):
        """Estimate head pose from landmark positions."""
        re = result.right_eye
        le = result.left_eye
        nose = result.nose_tip

        if not re or not le or not nose:
            return

        # Head tilt from eye angle
        dx = le[0] - re[0]
        dy = le[1] - re[1]
        tilt = math.degrees(math.atan2(dy, dx))
        result.head_tilt_angle = round(tilt, 1)

        # Head droop: nose drops below normal position relative to eyes
        eye_center_y = (re[1] + le[1]) / 2
        eye_dist = math.dist(re, le)
        nose_drop_ratio = (nose[1] - eye_center_y) / eye_dist if eye_dist > 0 else 0

        # Normal nose position is about 0.5-0.7x eye distance below eyes
        # If > 0.9, head is drooping forward
        result.head_drooped = nose_drop_ratio > 0.9 or abs(tilt) > self.HEAD_DROOP_ANGLE

        # Track head movement
        head_pos = [nose[0], nose[1]]
        self._head_pos_history.append(head_pos)

        if len(self._head_pos_history) >= 5:
            recent = list(self._head_pos_history)[-10:]
            movements = sum(math.dist(recent[i], recent[i-1]) for i in range(1, len(recent)))
            result.head_movement_rate = round(movements / len(recent), 1)

    def _analyze_temporal_patterns(self, result):
        """Detect distress patterns from temporal data."""

        # --- Crying Detection ---
        # Crying: rapid eye blinks + mouth open frequently + head movement
        crying_score = 0
        if result.blink_rate > 20:  # rapid blinking
            crying_score += 30
        if result.mouth_movement_rate > 10:  # frequent mouth opening
            crying_score += 30
        if result.head_movement_rate > 5:  # head shaking
            crying_score += 20
        if result.mouth_open:
            crying_score += 20

        result.crying_confidence = min(1.0, crying_score / 100)
        result.is_crying = crying_score > 50

        # --- Gasping Detection ---
        # Gasping: mouth wide open + rapid open/close + head tilted
        gasping_score = 0
        if result.mouth_open_wide:
            gasping_score += 40
        if result.mouth_movement_rate > self.GASPING_MOUTH_FREQUENCY:
            gasping_score += 30
        if result.head_drooped or abs(result.head_tilt_angle) > 15:
            gasping_score += 15
        # Rapid mouth state changes
        if len(self._mouth_state_history) >= 10:
            recent_mouth = list(self._mouth_state_history)[-20:]
            changes = sum(1 for i in range(1, len(recent_mouth))
                         if recent_mouth[i] != recent_mouth[i-1])
            if changes > 6:
                gasping_score += 15

        result.gasping_confidence = min(1.0, gasping_score / 100)
        result.is_gasping = gasping_score > 45

        # --- Pain Detection ---
        # Pain: mouth open (grimace) + eyes squinting + reduced movement
        pain_score = 0
        if result.mouth_open and not result.mouth_open_wide:
            pain_score += 25
        if result.eye_aspect_ratio < 0.35 and result.eyes_open:  # squinting
            pain_score += 30
        if result.head_movement_rate > 3 and result.head_movement_rate < 10:
            pain_score += 20
        if result.blink_rate > 25:  # pain causes rapid blinking
            pain_score += 25

        result.pain_confidence = min(1.0, pain_score / 100)
        result.is_in_pain = pain_score > 50

        # --- Struggling Detection ---
        # Struggling: high movement + head movement + mouth open
        struggling_score = 0
        if result.head_movement_rate > 8:
            struggling_score += 35
        if result.mouth_open:
            struggling_score += 20
        if result.blink_rate > 15:
            struggling_score += 15
        if result.mouth_movement_rate > 8:
            struggling_score += 15
        # Face position changing rapidly
        if len(self._head_pos_history) >= 10:
            recent = list(self._head_pos_history)[-10:]
            max_move = max(math.dist(recent[i], recent[i-1])
                          for i in range(1, len(recent)))
            if max_move > 20:
                struggling_score += 15

        result.struggling_confidence = min(1.0, struggling_score / 100)
        result.is_struggling = struggling_score > 45

        # --- Unconscious Detection ---
        # Unconscious: eyes closed for extended time + no movement + head drooped
        unconscious_score = 0
        if result.eyes_closed_duration > self.UNCONSCIOUS_EYES_CLOSED_SEC:
            unconscious_score += 40
        elif result.eyes_closed_duration > 2:
            unconscious_score += 20
        if result.head_drooped:
            unconscious_score += 25
        if result.head_movement_rate < 2:
            unconscious_score += 20
        if result.mouth_movement_rate < 2:
            unconscious_score += 15
        # No recent blinks
        if result.blink_rate < 3 and not result.eyes_open:
            unconscious_score += 15
        # Face not detected for a while (face down)
        if not result.face_detected:
            recent_detections = sum(1 for s in list(self._eye_state_history)[-30:])
            if recent_detections == 0:
                unconscious_score += 30

        result.unconscious_confidence = min(1.0, unconscious_score / 100)
        result.is_unconscious = unconscious_score > 50

    def _classify_expression(self, result):
        """Classify the dominant expression/state."""
        states = {
            "unconscious": result.unconscious_confidence,
            "gasping": result.gasping_confidence,
            "crying": result.crying_confidence,
            "pain": result.pain_confidence,
            "struggling": result.struggling_confidence,
        }

        # Find dominant state
        max_state = max(states, key=states.get)
        max_conf = states[max_state]

        if max_conf > 0.4:
            result.expression = max_state
            result.expression_confidence = max_conf
        elif result.face_detected:
            result.expression = "neutral"
            result.expression_confidence = 1.0 - max_conf
        else:
            result.expression = "unknown"
            result.expression_confidence = 0.0

    def _calculate_distress(self, result):
        """Calculate overall distress level 0-100."""
        distress = max(
            result.crying_confidence * 65,
            result.gasping_confidence * 90,
            result.pain_confidence * 70,
            result.struggling_confidence * 75,
            result.unconscious_confidence * 100
        )

        # Boost if multiple signals
        active_signals = sum(1 for v in [
            result.is_crying, result.is_gasping, result.is_in_pain,
            result.is_struggling, result.is_unconscious
        ] if v)
        if active_signals >= 2:
            distress = min(100, distress * 1.3)

        result.distress_level = round(distress, 1)

        # Generate description
        descriptions = []
        if result.is_unconscious:
            descriptions.append("UNRESPONSIVE - Eyes closed, no movement")
        if result.is_gasping:
            descriptions.append("GASPING FOR AIR - Rapid mouth movement, wide open")
        if result.is_crying:
            descriptions.append("CRYING - Distressed facial expression")
        if result.is_in_pain:
            descriptions.append("IN PAIN - Grimacing, squinting")
        if result.is_struggling:
            descriptions.append("STRUGGLING - Erratic head/body movement")

        result.distress_description = " | ".join(descriptions) if descriptions else "Normal"

    def _analyze_pet(self, frame, result):
        """Analyze pet distress from motion patterns and cat face detection."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Try cat face detection
        cat_faces = self._haar_cat.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))

        if len(cat_faces) > 0:
            result.face_detected = True
            result.face_count = len(cat_faces)
            x, y, w, h = cat_faces[0]
            result.face_bbox = [int(x), int(y), int(w), int(h)]
            result.face_confidence = 0.6

        # For pets, use motion-based analysis
        # (actual distress detection handled by video_processor motion analysis)
        result.expression = "unknown"
        result.distress_description = "Pet detected - motion-based analysis active"

        return result

    def draw_analysis(self, frame, result):
        """Draw facial analysis overlays on frame."""
        if not result.face_detected:
            return frame

        h, w = frame.shape[:2]
        annotated = frame.copy()

        # Draw face bounding box
        if result.face_bbox:
            bx, by, bw, bh = result.face_bbox
            # Color based on distress
            if result.distress_level > 70:
                box_color = (0, 0, 255)  # Red
            elif result.distress_level > 40:
                box_color = (0, 140, 255)  # Orange
            elif result.distress_level > 15:
                box_color = (0, 220, 255)  # Yellow
            else:
                box_color = (0, 255, 100)  # Green

            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), box_color, 2)

            # Label
            label = f"{result.expression.upper()} ({result.expression_confidence:.0%})"
            cv2.putText(annotated, label, (bx, by - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # Draw landmarks
        landmark_color = (255, 200, 0)
        for pt in [result.right_eye, result.left_eye, result.nose_tip,
                    result.right_mouth, result.left_mouth]:
            if pt and len(pt) == 2:
                cv2.circle(annotated, (int(pt[0]), int(pt[1])), 3, landmark_color, -1)

        # Distress indicators panel (top-right)
        panel_x = w - 250
        panel_y = 5
        cv2.rectangle(annotated, (panel_x - 5, panel_y),
                      (w - 5, panel_y + 140), (0, 0, 0), -1)
        cv2.rectangle(annotated, (panel_x - 5, panel_y),
                      (w - 5, panel_y + 140), box_color, 1)

        indicators = [
            ("Crying", result.is_crying, result.crying_confidence),
            ("Gasping", result.is_gasping, result.gasping_confidence),
            ("Pain", result.is_in_pain, result.pain_confidence),
            ("Struggling", result.is_struggling, result.struggling_confidence),
            ("Unconscious", result.is_unconscious, result.unconscious_confidence),
        ]

        for i, (name, active, conf) in enumerate(indicators):
            y_pos = panel_y + 15 + i * 24
            color = (0, 0, 255) if active else (100, 100, 100)
            bar_w = int(conf * 120)

            cv2.putText(annotated, name, (panel_x, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            cv2.rectangle(annotated, (panel_x + 90, y_pos - 10),
                          (panel_x + 90 + 120, y_pos - 2), (40, 40, 40), -1)
            if bar_w > 0:
                bar_color = (0, 0, 255) if active else (0, 180, 255)
                cv2.rectangle(annotated, (panel_x + 90, y_pos - 10),
                              (panel_x + 90 + bar_w, y_pos - 2), bar_color, -1)
            # Status dot
            dot_color = (0, 0, 255) if active else (0, 200, 0)
            cv2.circle(annotated, (panel_x + 220, y_pos - 6), 5, dot_color, -1)

        # Distress level bar at bottom
        distress_text = f"DISTRESS: {result.distress_level:.0f}%"
        dist_bar_w = int((result.distress_level / 100) * 200)
        cv2.rectangle(annotated, (panel_x, panel_y + 145),
                      (panel_x + 200, panel_y + 165), (40, 40, 40), -1)
        if dist_bar_w > 0:
            dist_color = (0, 255, 0) if result.distress_level < 30 else \
                         (0, 220, 255) if result.distress_level < 60 else (0, 0, 255)
            cv2.rectangle(annotated, (panel_x, panel_y + 145),
                          (panel_x + dist_bar_w, panel_y + 165), dist_color, -1)
        cv2.putText(annotated, distress_text, (panel_x + 5, panel_y + 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        return annotated

    def reset(self):
        """Reset temporal tracking state."""
        self._eye_state_history.clear()
        self._mouth_state_history.clear()
        self._head_pos_history.clear()
        self._blink_times.clear()
        self._mouth_change_times.clear()
        self._expression_history.clear()
        self._eyes_closed_since = None
        self._prev_mouth_open = False
        self._prev_eyes_open = True
