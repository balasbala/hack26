"""
Additional safety analyzers for AutoGuardian Grid.

DriverSafetyAnalyzer  -> driver drowsiness / sleeping / unattended detection.
WomenSafetyAnalyzer   -> personal-safety (harassment / molestation) detection.

Both consume the same camera/video analysis dict produced by either the
CameraSimulator (simulator mode) or the VideoProcessor/FaceAnalyzer (video mode),
so they work in both modes. All reads use .get() with defaults for tolerance.
"""

from dataclasses import dataclass, asdict


@dataclass
class DriverSafetyResult:
    driver_detected: bool = False
    drowsiness_level: float = 0.0
    is_drowsy: bool = False
    is_sleeping: bool = False
    is_unattended: bool = False
    eyes_closed_duration: float = 0.0
    yawning: bool = False
    head_drooped: bool = False
    blink_rate: float = 0.0
    overall_risk_score: float = 0.0
    risk_level: str = "safe"
    action_required: str = "none"
    status_text: str = "Driver alert and attentive"
    risk_factors: list = None
    recommendations: list = None

    def __post_init__(self):
        if self.risk_factors is None:
            self.risk_factors = []
        if self.recommendations is None:
            self.recommendations = []

    def to_dict(self):
        return asdict(self)


@dataclass
class WomenSafetyResult:
    person_detected: bool = False
    threat_level: float = 0.0
    struggle_detected: bool = False
    screaming_detected: bool = False
    crying_detected: bool = False
    aggression_level: float = 0.0
    multiple_occupants: bool = False
    harassment_suspected: bool = False
    sos_triggered: bool = False
    overall_risk_score: float = 0.0
    risk_level: str = "safe"
    action_required: str = "none"
    status_text: str = "No safety concern detected"
    risk_factors: list = None
    recommendations: list = None

    def __post_init__(self):
        if self.risk_factors is None:
            self.risk_factors = []
        if self.recommendations is None:
            self.recommendations = []

    def to_dict(self):
        return asdict(self)


class DriverSafetyAnalyzer:
    """Detects driver drowsiness, sleeping and an unattended driver seat."""

    def __init__(self):
        self._no_driver_frames = 0

    def reset(self):
        self._no_driver_frames = 0

    def assess(self, camera, sensor):
        res = DriverSafetyResult()
        detected = bool(camera.get("occupant_detected", False))
        res.driver_detected = detected

        eyes_closed = float(camera.get("eyes_closed_duration", 0) or 0)
        head_drooped = bool(camera.get("head_drooped", False))
        yawning = bool(camera.get("yawning", False) or camera.get("mouth_open_wide", False))
        blink = float(camera.get("blink_rate", 0) or 0)
        motion = float(camera.get("motion_level", 0) or 0)

        res.eyes_closed_duration = round(eyes_closed, 1)
        res.yawning = yawning
        res.head_drooped = head_drooped
        res.blink_rate = round(blink, 1)

        if detected:
            self._no_driver_frames = 0
        else:
            self._no_driver_frames += 1

        # Drowsiness score (PERCLOS-style heuristic)
        drows = 0
        if eyes_closed > 3:
            drows += 55
        elif eyes_closed > 1.5:
            drows += 35
        elif eyes_closed > 0.8:
            drows += 18
        if head_drooped:
            drows += 25
        if yawning:
            drows += 18
        if blink > 26:
            drows += 12
        drows = min(100, drows)

        res.drowsiness_level = round(drows, 1)
        res.is_drowsy = detected and drows >= 40
        res.is_sleeping = detected and eyes_closed > 3 and (head_drooped or motion < 6)
        res.is_unattended = (not detected) and self._no_driver_frames > 3

        score = drows
        if res.is_sleeping:
            score = max(score, 90)
        if res.is_unattended:
            score = max(score, 85)
        res.overall_risk_score = round(min(100, score), 1)

        res.risk_level, res.action_required = self._classify(res)
        res.status_text = self._status(res)
        res.risk_factors = self._factors(res)
        res.recommendations = self._recommend(res)
        return res

    def _classify(self, res):
        if res.is_unattended or res.is_sleeping:
            return "critical", "emergency"
        s = res.overall_risk_score
        if s < 20:
            return "safe", "none"
        elif s < 40:
            return "low", "monitor"
        elif s < 60:
            return "moderate", "alert_driver"
        elif s < 80:
            return "high", "alert_contacts"
        return "critical", "emergency"

    def _status(self, res):
        if res.is_unattended:
            return "DRIVER UNATTENDED - No driver at the wheel"
        if res.is_sleeping:
            return "DRIVER ASLEEP - Wake the driver immediately"
        if res.is_drowsy:
            return "DROWSINESS DETECTED - Driver should rest"
        if not res.driver_detected:
            return "No driver in frame"
        return "Driver alert and attentive"

    def _factors(self, res):
        f = []
        if res.is_unattended:
            f.append("No driver detected at the wheel")
        if res.eyes_closed_duration > 3:
            f.append("Eyes closed for {:.0f}s".format(res.eyes_closed_duration))
        elif res.eyes_closed_duration > 1.5:
            f.append("Prolonged eye closure detected")
        if res.head_drooped:
            f.append("Head drooping - loss of alertness")
        if res.yawning:
            f.append("Yawning detected")
        if res.blink_rate > 26:
            f.append("Elevated blink rate: {:.0f}/min".format(res.blink_rate))
        return f

    def _recommend(self, res):
        if res.is_unattended:
            return ["No driver detected - engage safe-stop / notify owner.",
                    "Alert nearby vehicles if the car is in motion."]
        if res.is_sleeping:
            return ["CRITICAL: Sound cabin alarm to wake driver.",
                    "Activate lane-keep / auto-slow if available.",
                    "Notify emergency contacts."]
        if res.is_drowsy:
            return ["Play alertness chime and suggest a rest stop.",
                    "Recommend fresh air / lower cabin temperature."]
        return ["Driver attentive. Continue monitoring."]


class WomenSafetyAnalyzer:
    """Detects personal-safety threats (harassment / molestation / assault)."""

    def __init__(self):
        pass

    def reset(self):
        pass

    def assess(self, camera, sensor):
        res = WomenSafetyResult()
        detected = bool(camera.get("occupant_detected", False))
        res.person_detected = detected

        struggling = bool(camera.get("is_struggling") or camera.get("struggling_detected"))
        crying = bool(camera.get("is_crying") or camera.get("crying_detected"))
        screaming = bool(camera.get("mouth_open_wide", False))
        motion = float(camera.get("motion_level", 0) or 0)
        distress = float(camera.get("distress_level", 0) or 0)
        multiple = bool(camera.get("multiple_occupants", False)) or int(camera.get("face_count", 0) or 0) > 1
        aggression = float(camera.get("aggression_level", 0) or 0)

        threat = 0
        if struggling:
            threat += 35
        if screaming:
            threat += 20
        if crying:
            threat += 12
        if motion > 80:
            threat += 20
        elif motion > 60:
            threat += 10
        if multiple:
            threat += 10
        threat = max(threat, aggression, distress * 0.6)
        threat = min(100, threat)

        res.struggle_detected = struggling
        res.screaming_detected = screaming
        res.crying_detected = crying
        res.multiple_occupants = multiple
        res.aggression_level = round(aggression, 1)
        res.threat_level = round(threat, 1)
        res.overall_risk_score = round(threat, 1)
        res.sos_triggered = threat >= 60 or (struggling and screaming)
        res.harassment_suspected = threat >= 55 and (multiple or struggling)

        res.risk_level, res.action_required = self._classify(res)
        res.status_text = self._status(res)
        res.risk_factors = self._factors(res)
        res.recommendations = self._recommend(res)
        return res

    def _classify(self, res):
        s = res.overall_risk_score
        if s < 20:
            return "safe", "none"
        elif s < 40:
            return "low", "monitor"
        elif s < 60:
            return "moderate", "alert_driver"
        elif s < 80:
            return "high", "alert_contacts"
        return "critical", "emergency"

    def _status(self, res):
        if res.sos_triggered:
            return "SOS - Possible assault / harassment in progress"
        if res.harassment_suspected:
            return "WARNING - Suspicious struggle detected"
        if res.threat_level >= 40:
            return "Elevated distress - monitoring closely"
        if res.person_detected:
            return "Occupant safe"
        return "No safety concern detected"

    def _factors(self, res):
        f = []
        if res.struggle_detected:
            f.append("Physical struggle detected")
        if res.screaming_detected:
            f.append("Screaming / distress vocalisation detected")
        if res.crying_detected:
            f.append("Crying detected")
        if res.multiple_occupants:
            f.append("Multiple occupants in close contact")
        if res.aggression_level > 50:
            f.append("Aggressive movement: {:.0f}%".format(res.aggression_level))
        return f

    def _recommend(self, res):
        if res.sos_triggered:
            return ["SOS: Contact emergency services (112 / 911).",
                    "Share live GPS location with trusted contacts.",
                    "Activate cabin alarm and record evidence.",
                    "Alert nearby connected vehicles and authorities."]
        if res.harassment_suspected:
            return ["Notify emergency contacts and monitor closely.",
                    "Prepare one-touch SOS and start recording."]
        if res.threat_level >= 40:
            return ["Heightened monitoring active.",
                    "Keep SOS ready for one-touch activation."]
        return ["Occupant safe. Continue monitoring."]
