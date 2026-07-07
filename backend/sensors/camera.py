"""
Camera-based motion/distress detection simulator.
"""

import random
import time
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional


class OccupantState(str, Enum):
    NONE = "none"
    CALM = "calm"
    RESTLESS = "restless"
    DISTRESSED = "distressed"
    UNCONSCIOUS = "unconscious"


class OccupantType(str, Enum):
    NONE = "none"
    CHILD = "child"
    PET = "pet"
    UNKNOWN = "unknown"


@dataclass
class CameraDetection:
    timestamp: float = 0.0
    occupant_detected: bool = False
    occupant_type: str = "none"
    occupant_state: str = "none"
    motion_level: float = 0.0
    motion_frequency: float = 0.0
    face_visible: bool = False
    eyes_open: bool = False
    crying_detected: bool = False
    panting_detected: bool = False
    confidence: float = 0.0
    frame_analyzed: int = 0

    def to_dict(self):
        return asdict(self)


class CameraSimulator:
    def __init__(self):
        self._occupant_type = None
        self._scenario = "normal"
        self._tick = 0
        self._start_time = time.time()

    def configure(self, occupant_type=None, scenario="normal"):
        self._occupant_type = occupant_type
        self._scenario = scenario
        self._tick = 0
        self._start_time = time.time()

    def analyze_frame(self):
        self._tick += 1
        elapsed_min = self._tick * 2 / 60

        det = CameraDetection()
        det.timestamp = time.time()
        det.frame_analyzed = self._tick

        if not self._occupant_type or self._occupant_type == "none":
            det.occupant_detected = False
            det.confidence = random.uniform(0.0, 0.05)
            return det

        det.occupant_detected = True
        det.occupant_type = self._occupant_type
        det.confidence = random.uniform(0.85, 0.98)

        if self._occupant_type == "child":
            det.face_visible = random.random() > 0.2
            self._simulate_child_state(det, elapsed_min)
        elif self._occupant_type == "pet":
            det.face_visible = random.random() > 0.4
            self._simulate_pet_state(det, elapsed_min)

        return det

    def _simulate_child_state(self, det, elapsed_min):
        if self._scenario in ("normal", "occupied_safe"):
            det.occupant_state = "calm"
            det.motion_level = random.uniform(5, 25)
            det.motion_frequency = random.uniform(2, 8)
            det.eyes_open = True
            det.crying_detected = False
        elif self._scenario == "warming":
            if elapsed_min < 5:
                det.occupant_state = "calm"
                det.motion_level = random.uniform(10, 30)
                det.eyes_open = True
            elif elapsed_min < 15:
                det.occupant_state = "restless"
                det.motion_level = random.uniform(40, 70)
                det.motion_frequency = random.uniform(10, 20)
                det.eyes_open = True
                det.crying_detected = random.random() > 0.3
            else:
                det.occupant_state = "distressed"
                det.motion_level = random.uniform(60, 90)
                det.motion_frequency = random.uniform(15, 30)
                det.eyes_open = True
                det.crying_detected = True
        elif self._scenario == "critical":
            if elapsed_min < 3:
                det.occupant_state = "distressed"
                det.motion_level = random.uniform(70, 95)
                det.crying_detected = True
                det.eyes_open = True
            elif elapsed_min < 10:
                det.occupant_state = "distressed"
                det.motion_level = random.uniform(50, 80)
                det.crying_detected = True
                det.eyes_open = random.random() > 0.3
            else:
                det.occupant_state = "unconscious"
                det.motion_level = random.uniform(0, 10)
                det.motion_frequency = random.uniform(0, 2)
                det.crying_detected = False
                det.eyes_open = False
                det.confidence = random.uniform(0.7, 0.9)

    def _simulate_pet_state(self, det, elapsed_min):
        if self._scenario in ("normal", "occupied_safe"):
            det.occupant_state = "calm"
            det.motion_level = random.uniform(5, 20)
            det.panting_detected = False
        elif self._scenario == "warming":
            if elapsed_min < 5:
                det.occupant_state = "calm"
                det.motion_level = random.uniform(10, 30)
                det.panting_detected = random.random() > 0.5
            elif elapsed_min < 12:
                det.occupant_state = "restless"
                det.motion_level = random.uniform(40, 75)
                det.panting_detected = True
            else:
                det.occupant_state = "distressed"
                det.motion_level = random.uniform(60, 90)
                det.panting_detected = True
        elif self._scenario == "critical":
            if elapsed_min < 5:
                det.occupant_state = "distressed"
                det.motion_level = random.uniform(60, 90)
                det.panting_detected = True
            else:
                det.occupant_state = "unconscious"
                det.motion_level = random.uniform(0, 8)
                det.panting_detected = False
