"""
Optimized Face & Expression Analyzer for AutoGuardian Grid.
Uses YuNet at low resolution + geometric analysis for distress detection.
Targets <30ms per frame on Raspberry Pi.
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
    face_detected: bool = False
    face_count: int = 0
    face_confidence: float = 0.0
    face_bbox: list = None
    right_eye: list = None
    left_eye: list = None
    nose_tip: list = None
    right_mouth: list = None
    left_mouth: list = None

    eye_aspect_ratio: float = 0.0
    eyes_open: bool = True
    eyes_closed_duration: float = 0.0
    blink_rate: float = 0.0

    mouth_aspect_ratio: float = 0.0
    mouth_open: bool = False
    mouth_open_wide: bool = False
    mouth_movement_rate: float = 0.0

    head_tilt_angle: float = 0.0
    head_drooped: bool = False
    head_movement_rate: float = 0.0

    expression: str = "neutral"
    expression_confidence: float = 0.0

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

    distress_level: float = 0.0
    distress_description: str = ""

    def __post_init__(self):
        for attr in ('face_bbox', 'right_eye', 'left_eye', 'nose_tip', 'right_mouth', 'left_mouth'):
            if getattr(self, attr) is None:
                setattr(self, attr, [])

    def to_dict(self):
        return asdict(self)


class FaceAnalyzer:
    # Detection resolution (low res for speed)
    DETECT_W = 320
    DETECT_H = 240

    MOUTH_OPEN_THRESHOLD = 0.30
    MOUTH_WIDE_THRESHOLD = 0.45
    HEAD_DROOP_ANGLE = 25
    UNCONSCIOUS_EYES_CLOSED_SEC = 4.0

    def __init__(self, model_dir=None):
        if model_dir is None:
            model_dir = str(Path(__file__).parent.parent / "models")

        yunet_path = str(Path(model_dir) / "face_detection_yunet.onnx")
        self._detector = None
        try:
            self._detector = cv2.FaceDetectorYN.create(
                yunet_path, "", (self.DETECT_W, self.DETECT_H),
                score_threshold=0.45, nms_threshold=0.3, top_k=5000)
        except Exception as e:
            print(f"[FaceAnalyzer] YuNet failed: {e}")

        self._haar_face = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self._haar_cat = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalcatface_extended.xml')

        # Temporal tracking (lightweight fixed-size)
        self._mouth_history = deque(maxlen=90)
        self._head_positions = deque(maxlen=60)
        self._blink_times = deque(maxlen=50)
        self._mouth_change_times = deque(maxlen=50)

        self._eyes_closed_since = None
        self._prev_mouth_open = False
        self._prev_eyes_open = True
        self._no_face_frames = 0

        # Cache: skip face detection on some frames
        self._cached_face = None
        self._frame_idx = 0
        self._detect_interval = 2  # detect every N frames

    def analyze(self, frame, occupant_type="unknown"):
        result = FaceAnalysisResult()
        if frame is None:
            return result

        self._frame_idx += 1
        h, w = frame.shape[:2]

        if occupant_type == "pet":
            return self._analyze_pet(frame, result, w, h)

        # Run face detection (at reduced resolution, every N frames)
        run_detection = (self._frame_idx % self._detect_interval == 0) or self._cached_face is None
        faces = None

        if run_detection:
            faces = self._detect_faces_fast(frame, w, h)
            self._cached_face = faces
        else:
            faces = self._cached_face

        if faces is None or len(faces) == 0:
            result.face_detected = False
            self._no_face_frames += 1
            self._mouth_history.append(0)
            # If no face for a long time while occupant expected, could be unconscious
            if self._no_face_frames > 30:
                result.unconscious_confidence = min(1.0, self._no_face_frames / 90)
                result.is_unconscious = self._no_face_frames > 60
                if result.is_unconscious:
                    result.expression = "unconscious"
                    result.distress_level = 80
                    result.distress_description = "UNRESPONSIVE - Face not visible (face down/collapsed)"
            return result

        self._no_face_frames = 0
        result.face_detected = True
        result.face_count = len(faces)

        face = faces[0]
        self._extract_landmarks(face, result, w, h)

        if result.right_eye and result.left_eye and result.nose_tip:
            self._analyze_eyes(result)
            self._analyze_mouth(result)
            self._analyze_head(result)

        self._detect_distress(result)
        self._classify(result)
        self._calc_distress_level(result)

        return result

    def _detect_faces_fast(self, frame, w, h):
        # Resize to detection resolution
        scale_x = w / self.DETECT_W
        scale_y = h / self.DETECT_H
        small = cv2.resize(frame, (self.DETECT_W, self.DETECT_H))

        if self._detector is not None:
            try:
                _, faces = self._detector.detect(small)
                if faces is not None and len(faces) > 0:
                    # Scale coordinates back to original resolution
                    for f in faces:
                        f[0] *= scale_x; f[2] *= scale_x; f[4] *= scale_x
                        f[6] *= scale_x; f[8] *= scale_x; f[10] *= scale_x; f[12] *= scale_x
                        f[1] *= scale_y; f[3] *= scale_y; f[5] *= scale_y
                        f[7] *= scale_y; f[9] *= scale_y; f[11] *= scale_y; f[13] *= scale_y
                    return faces
            except Exception:
                pass

        # Haar fallback at small resolution
        gray_sm = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        haar_faces = self._haar_face.detectMultiScale(gray_sm, 1.15, 3, minSize=(30, 30))
        if len(haar_faces) == 0:
            return None

        results = []
        for (x, y, fw, fh) in haar_faces:
            fd = np.zeros(15)
            # Scale back
            sx, sy = x * scale_x, y * scale_y
            sw, sh = fw * scale_x, fh * scale_y
            fd[0], fd[1], fd[2], fd[3] = sx, sy, sw, sh
            fd[4], fd[5] = sx + sw * 0.3, sy + sh * 0.35
            fd[6], fd[7] = sx + sw * 0.7, sy + sh * 0.35
            fd[8], fd[9] = sx + sw * 0.5, sy + sh * 0.55
            fd[10], fd[11] = sx + sw * 0.35, sy + sh * 0.75
            fd[12], fd[13] = sx + sw * 0.65, sy + sh * 0.75
            fd[14] = 0.7
            results.append(fd)

        return np.array(results)

    def _extract_landmarks(self, face, result, w, h):
        result.face_bbox = [max(0, int(face[0])), max(0, int(face[1])),
                            min(int(face[2]), w), min(int(face[3]), h)]
        result.face_confidence = float(face[14])
        result.right_eye = [float(face[4]), float(face[5])]
        result.left_eye = [float(face[6]), float(face[7])]
        result.nose_tip = [float(face[8]), float(face[9])]
        result.right_mouth = [float(face[10]), float(face[11])]
        result.left_mouth = [float(face[12]), float(face[13])]

    def _analyze_eyes(self, result):
        re, le, nose = result.right_eye, result.left_eye, result.nose_tip
        eye_dist = math.dist(re, le)
        if eye_dist < 1:
            return

        re_nose = math.dist(re, nose)
        le_nose = math.dist(le, nose)
        expected = eye_dist * 0.7
        ear = (re_nose + le_nose) / (2 * expected) if expected > 0 else 1.0
        result.eye_aspect_ratio = round(ear, 3)
        result.eyes_open = ear > 0.2

        now = time.time()
        if not result.eyes_open:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
            result.eyes_closed_duration = now - self._eyes_closed_since
        else:
            if self._eyes_closed_since and not self._prev_eyes_open:
                self._blink_times.append(now)
            self._eyes_closed_since = None
            result.eyes_closed_duration = 0

        self._prev_eyes_open = result.eyes_open
        cutoff = now - 60
        result.blink_rate = sum(1 for t in self._blink_times if t > cutoff)

    def _analyze_mouth(self, result):
        rm, lm, nose = result.right_mouth, result.left_mouth, result.nose_tip
        mouth_w = math.dist(rm, lm)
        if mouth_w < 1:
            return

        mouth_cy = (rm[1] + lm[1]) / 2
        nose_to_mouth = mouth_cy - nose[1]
        face_h = result.face_bbox[3] if result.face_bbox and result.face_bbox[3] > 0 else 100

        mar = max(0, nose_to_mouth / face_h)
        result.mouth_aspect_ratio = round(mar, 3)
        result.mouth_open = mar > self.MOUTH_OPEN_THRESHOLD
        result.mouth_open_wide = mar > self.MOUTH_WIDE_THRESHOLD

        now = time.time()
        self._mouth_history.append(1 if result.mouth_open else 0)
        if result.mouth_open != self._prev_mouth_open:
            self._mouth_change_times.append(now)
        self._prev_mouth_open = result.mouth_open

        cutoff = now - 60
        result.mouth_movement_rate = sum(1 for t in self._mouth_change_times if t > cutoff)

    def _analyze_head(self, result):
        re, le, nose = result.right_eye, result.left_eye, result.nose_tip
        dx = le[0] - re[0]
        dy = le[1] - re[1]
        result.head_tilt_angle = round(math.degrees(math.atan2(dy, dx)), 1)

        eye_cy = (re[1] + le[1]) / 2
        eye_dist = math.dist(re, le)
        nose_drop = (nose[1] - eye_cy) / eye_dist if eye_dist > 0 else 0
        result.head_drooped = nose_drop > 0.9 or abs(result.head_tilt_angle) > self.HEAD_DROOP_ANGLE

        self._head_positions.append((nose[0], nose[1]))
        if len(self._head_positions) >= 5:
            pts = list(self._head_positions)[-8:]
            moves = sum(math.dist(pts[i], pts[i-1]) for i in range(1, len(pts)))
            result.head_movement_rate = round(moves / len(pts), 1)

    def _detect_distress(self, result):
        # Crying: blinks + mouth movement + head movement
        cry = 0
        if result.blink_rate > 20: cry += 30
        if result.mouth_movement_rate > 10: cry += 30
        if result.head_movement_rate > 5: cry += 20
        if result.mouth_open: cry += 20
        result.crying_confidence = min(1.0, cry / 100)
        result.is_crying = cry > 50

        # Gasping: wide mouth + rapid open/close
        gasp = 0
        if result.mouth_open_wide: gasp += 45
        if result.mouth_movement_rate > 8: gasp += 30
        if result.head_drooped or abs(result.head_tilt_angle) > 15: gasp += 15
        if len(self._mouth_history) >= 10:
            recent = list(self._mouth_history)[-15:]
            changes = sum(1 for i in range(1, len(recent)) if recent[i] != recent[i-1])
            if changes > 5: gasp += 10
        result.gasping_confidence = min(1.0, gasp / 100)
        result.is_gasping = gasp > 45

        # Pain: mouth open + squinting
        pain = 0
        if result.mouth_open and not result.mouth_open_wide: pain += 25
        if 0.15 < result.eye_aspect_ratio < 0.35: pain += 30
        if 3 < result.head_movement_rate < 10: pain += 20
        if result.blink_rate > 25: pain += 25
        result.pain_confidence = min(1.0, pain / 100)
        result.is_in_pain = pain > 50

        # Struggling: high head movement
        strug = 0
        if result.head_movement_rate > 8: strug += 35
        if result.mouth_open: strug += 20
        if result.blink_rate > 15: strug += 15
        if result.mouth_movement_rate > 8: strug += 15
        if len(self._head_positions) >= 5:
            pts = list(self._head_positions)[-8:]
            maxm = max(math.dist(pts[i], pts[i-1]) for i in range(1, len(pts)))
            if maxm > 20: strug += 15
        result.struggling_confidence = min(1.0, strug / 100)
        result.is_struggling = strug > 45

        # Unconscious: eyes closed + no movement + head drooped
        uncon = 0
        if result.eyes_closed_duration > self.UNCONSCIOUS_EYES_CLOSED_SEC: uncon += 40
        elif result.eyes_closed_duration > 2: uncon += 20
        if result.head_drooped: uncon += 25
        if result.head_movement_rate < 2: uncon += 20
        if result.mouth_movement_rate < 2: uncon += 15
        result.unconscious_confidence = min(1.0, uncon / 100)
        result.is_unconscious = uncon > 50

    def _classify(self, result):
        states = {
            "unconscious": result.unconscious_confidence,
            "gasping": result.gasping_confidence,
            "crying": result.crying_confidence,
            "pain": result.pain_confidence,
            "struggling": result.struggling_confidence,
        }
        best = max(states, key=states.get)
        conf = states[best]
        if conf > 0.4:
            result.expression = best
            result.expression_confidence = conf
        elif result.face_detected:
            result.expression = "neutral"
            result.expression_confidence = 1.0 - conf

    def _calc_distress_level(self, result):
        distress = max(
            result.crying_confidence * 65,
            result.gasping_confidence * 90,
            result.pain_confidence * 70,
            result.struggling_confidence * 75,
            result.unconscious_confidence * 100)

        active = sum(1 for v in (result.is_crying, result.is_gasping,
                     result.is_in_pain, result.is_struggling, result.is_unconscious) if v)
        if active >= 2:
            distress = min(100, distress * 1.3)

        result.distress_level = round(distress, 1)

        descs = []
        if result.is_unconscious: descs.append("UNRESPONSIVE")
        if result.is_gasping: descs.append("GASPING FOR AIR")
        if result.is_crying: descs.append("CRYING")
        if result.is_in_pain: descs.append("IN PAIN")
        if result.is_struggling: descs.append("STRUGGLING")
        result.distress_description = " | ".join(descs) if descs else "Normal"

    def _analyze_pet(self, frame, result, w, h):
        # Cat face at low res
        small = cv2.resize(frame, (self.DETECT_W, self.DETECT_H))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sx, sy = w / self.DETECT_W, h / self.DETECT_H

        cats = self._haar_cat.detectMultiScale(gray, 1.15, 3, minSize=(25, 25))
        if len(cats) > 0:
            result.face_detected = True
            result.face_count = len(cats)
            x, y, cw, ch = cats[0]
            result.face_bbox = [int(x*sx), int(y*sy), int(cw*sx), int(ch*sy)]
            result.face_confidence = 0.6
        result.expression = "unknown"
        result.distress_description = "Pet - motion-based analysis"
        return result

    def draw_analysis(self, frame, result):
        if not result.face_detected:
            return frame

        h, w = frame.shape[:2]

        # Box color by distress
        dl = result.distress_level
        color = (0,0,255) if dl > 70 else (0,140,255) if dl > 40 else (0,220,255) if dl > 15 else (0,255,100)

        if result.face_bbox:
            bx, by, bw, bh = result.face_bbox
            cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), color, 2)
            label = "{} ({:.0f}%)".format(result.expression.upper(), result.expression_confidence * 100)
            cv2.putText(frame, label, (bx, by-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Landmarks
        for pt in (result.right_eye, result.left_eye, result.nose_tip, result.right_mouth, result.left_mouth):
            if pt and len(pt) == 2:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (255, 200, 0), -1)

        # Compact distress panel (top-right)
        px = w - 220
        py = 5
        cv2.rectangle(frame, (px-3, py), (w-3, py+125), (0,0,0), -1)
        cv2.rectangle(frame, (px-3, py), (w-3, py+125), color, 1)

        indicators = [
            ("Crying", result.is_crying, result.crying_confidence),
            ("Gasping", result.is_gasping, result.gasping_confidence),
            ("Pain", result.is_in_pain, result.pain_confidence),
            ("Struggling", result.is_struggling, result.struggling_confidence),
            ("Unconscious", result.is_unconscious, result.unconscious_confidence),
        ]
        for i, (name, active, conf) in enumerate(indicators):
            yp = py + 14 + i * 22
            c = (0,0,255) if active else (80,80,80)
            cv2.putText(frame, name, (px, yp), cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1)
            bw = int(conf * 100)
            cv2.rectangle(frame, (px+80, yp-9), (px+80+100, yp-1), (30,30,30), -1)
            if bw > 0:
                bc = (0,0,255) if active else (0,160,255)
                cv2.rectangle(frame, (px+80, yp-9), (px+80+bw, yp-1), bc, -1)
            dc = (0,0,255) if active else (0,180,0)
            cv2.circle(frame, (px+190, yp-5), 4, dc, -1)

        # Distress bar
        dw = int(dl / 100 * 170)
        cv2.rectangle(frame, (px, py+128), (px+170, py+143), (30,30,30), -1)
        if dw > 0:
            dbc = (0,255,0) if dl < 30 else (0,220,255) if dl < 60 else (0,0,255)
            cv2.rectangle(frame, (px, py+128), (px+dw, py+143), dbc, -1)
        cv2.putText(frame, "DISTRESS {:.0f}%".format(dl), (px+3, py+141),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)

        return frame

    def reset(self):
        self._mouth_history.clear()
        self._head_positions.clear()
        self._blink_times.clear()
        self._mouth_change_times.clear()
        self._eyes_closed_since = None
        self._prev_mouth_open = False
        self._prev_eyes_open = True
        self._no_face_frames = 0
        self._cached_face = None
        self._frame_idx = 0
