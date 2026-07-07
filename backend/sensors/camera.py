"""
Camera-based motion/distress detection simulator.
Supports child/pet safety plus driver-safety and personal (women) safety modes.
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
    DRIVER = "driver"
    PERSON = "person"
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

    # Extended signals for driver / personal-safety analysis
    eyes_closed_duration: float = 0.0
    head_drooped: bool = False
    yawning: bool = False
    mouth_open_wide: bool = False
    blink_rate: float = 0.0
    is_struggling: bool = False
    struggling_confidence: float = 0.0
    distress_level: float = 0.0
    multiple_occupants: bool = False
    aggression_level: float = 0.0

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

        # Driver-safety and women-safety scenarios are driven by scenario name
        if self._scenario.startswith("driver"):
            return self._simulate_driver(det, elapsed_min)
        if self._scenario.startswith("women"):
            return self._simulate_women(det, elapsed_min)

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

    def _simulate_driver(self, det, elapsed_min):
        det.occupant_type = "driver"
        sc = self._scenario

        if sc == "driver_unattended":
            det.occupant_detected = False
            det.face_visible = False
            det.occupant_state = "none"
            det.confidence = random.uniform(0.0, 0.05)
            return det

        det.occupant_detected = True
        det.face_visible = True
        det.confidence = random.uniform(0.85, 0.98)

        if sc == "driver_alert":
            det.occupant_state = "calm"
            det.motion_level = random.uniform(10, 30)
            det.blink_rate = random.uniform(8, 18)
            det.eyes_open = True
            det.eyes_closed_duration = 0.0
            det.head_drooped = False
            det.yawning = random.random() > 0.92
        elif sc == "driver_drowsy":
            det.occupant_state = "restless"
            det.motion_level = random.uniform(5, 20)
            det.blink_rate = random.uniform(24, 40)
            det.eyes_closed_duration = round(random.uniform(0.8, 2.2), 1)
            det.eyes_open = det.eyes_closed_duration < 1.0
            det.yawning = random.random() > 0.45
            det.head_drooped = random.random() > 0.6
        elif sc == "driver_sleeping":
            det.occupant_state = "unconscious"
            det.motion_level = random.uniform(0, 6)
            det.blink_rate = random.uniform(0, 3)
            det.eyes_open = False
            det.eyes_closed_duration = round(3.0 + min(elapsed_min * 4, 20) + random.uniform(0, 0.5), 1)
            det.head_drooped = True
            det.yawning = False

        return det

    def _simulate_women(self, det, elapsed_min):
        det.occupant_type = "person"
        det.occupant_detected = True
        det.face_visible = True
        det.confidence = random.uniform(0.8, 0.97)
        sc = self._scenario

        if sc == "women_safe":
            det.occupant_state = "calm"
            det.motion_level = random.uniform(5, 25)
            det.distress_level = random.uniform(0, 10)
            det.multiple_occupants = False
            det.aggression_level = random.uniform(0, 5)
            det.is_struggling = False
            det.mouth_open_wide = False
            det.crying_detected = False
        elif sc == "women_distress":
            if elapsed_min < 1:
                det.occupant_state = "restless"
                det.motion_level = random.uniform(40, 60)
                det.distress_level = random.uniform(35, 55)
                det.multiple_occupants = True
                det.aggression_level = random.uniform(30, 50)
                det.is_struggling = random.random() > 0.4
                det.struggling_confidence = random.uniform(0.4, 0.7)
                det.mouth_open_wide = random.random() > 0.6
                det.crying_detected = random.random() > 0.5
            else:
                det.occupant_state = "distressed"
                det.motion_level = random.uniform(70, 95)
                det.distress_level = random.uniform(70, 95)
                det.multiple_occupants = True
                det.aggression_level = random.uniform(60, 90)
                det.is_struggling = True
                det.struggling_confidence = random.uniform(0.7, 0.95)
                det.mouth_open_wide = random.random() > 0.3
                det.crying_detected = True

        return det
