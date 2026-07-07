"""
AI Sensor Fusion Engine for AutoGuardian Grid.
Combines all sensor data into a unified risk assessment.
"""

from dataclasses import dataclass, asdict
from enum import Enum


class RiskLevel(str, Enum):
    SAFE = "safe"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class ActionRequired(str, Enum):
    NONE = "none"
    MONITOR = "monitor"
    ALERT_DRIVER = "alert_driver"
    ALERT_CONTACTS = "alert_contacts"
    EMERGENCY = "emergency"
    AUTO_VENTILATE = "auto_ventilate"


@dataclass
class RiskAssessment:
    occupant_detected: bool = False
    occupant_type: str = "none"
    occupancy_confidence: float = 0.0
    thermal_risk: float = 0.0
    air_quality_risk: float = 0.0
    cabin_temp_risk: float = 0.0
    behavioral_risk: float = 0.0
    overall_risk_score: float = 0.0
    risk_level: str = "safe"
    action_required: str = "none"
    estimated_danger_minutes: float = 999.0
    time_in_vehicle_seconds: float = 0.0
    risk_factors: list = None
    recommendations: list = None

    def __post_init__(self):
        if self.risk_factors is None:
            self.risk_factors = []
        if self.recommendations is None:
            self.recommendations = []

    def to_dict(self):
        return asdict(self)


class SensorFusionEngine:
    TEMP_WARN = 30.0
    TEMP_DANGER = 37.0
    TEMP_CRITICAL = 42.0
    CO2_WARN = 800
    CO2_DANGER = 1500
    CO2_CRITICAL = 2500
    O2_WARN = 19.5
    O2_DANGER = 18.0
    O2_CRITICAL = 16.0

    def __init__(self):
        self._start_time = None

    def assess(self, sensor_data, camera_data):
        result = RiskAssessment()
        result.occupant_detected, result.occupant_type, result.occupancy_confidence = \
            self._fuse_occupancy(sensor_data, camera_data)

        if not result.occupant_detected:
            result.risk_level = "safe"
            result.action_required = "none"
            result.recommendations = ["No occupant detected. Vehicle is safe."]
            return result

        result.cabin_temp_risk = self._assess_temperature_risk(sensor_data)
        result.air_quality_risk = self._assess_air_quality_risk(sensor_data)
        result.thermal_risk = self._assess_thermal_risk(sensor_data)
        result.behavioral_risk = self._assess_behavioral_risk(camera_data)

        weights = {'cabin_temp': 0.30, 'air_quality': 0.25, 'thermal': 0.20, 'behavioral': 0.25}
        result.overall_risk_score = round(
            result.cabin_temp_risk * weights['cabin_temp'] +
            result.air_quality_risk * weights['air_quality'] +
            result.thermal_risk * weights['thermal'] +
            result.behavioral_risk * weights['behavioral'], 1)

        high_count = sum(1 for r in [result.cabin_temp_risk, result.air_quality_risk,
                                      result.thermal_risk, result.behavioral_risk] if r > 70)
        if high_count >= 3:
            result.overall_risk_score = min(100, result.overall_risk_score * 1.2)

        result.risk_level, result.action_required = self._classify_risk(result.overall_risk_score)
        result.risk_factors = self._identify_risk_factors(sensor_data, camera_data)
        result.recommendations = self._generate_recommendations(result)
        result.estimated_danger_minutes = self._estimate_danger_time(sensor_data, result)

        return result

    def _fuse_occupancy(self, sensor_data, camera_data):
        scores = []
        occupant_type = "unknown"

        if camera_data.get("occupant_detected"):
            scores.append(camera_data.get("confidence", 0.5) * 1.0)
            occupant_type = camera_data.get("occupant_type", "unknown")

        if sensor_data.get("thermal_hotspot_detected"):
            thermal_temp = sensor_data.get("thermal_max_temp_c", 25)
            if 35 < thermal_temp < 42:
                scores.append(0.85)
            elif thermal_temp >= 42:
                scores.append(0.7)

        seat_keys = ["seat_front_left", "seat_front_right", "seat_rear_left", "seat_rear_right"]
        max_pressure = max(sensor_data.get(k, 0) for k in seat_keys)
        if max_pressure > 10:
            scores.append(min(max_pressure / 60, 1.0) * 0.8)

        co2 = sensor_data.get("co2_ppm", 400)
        if co2 > 500:
            scores.append(min((co2 - 400) / 1000, 1.0) * 0.6)

        if not scores:
            return False, "none", 0.0

        confidence = round(sum(scores) / len(scores), 3)
        detected = confidence > 0.3
        return detected, occupant_type if detected else "none", confidence

    def _assess_temperature_risk(self, data):
        temp = data.get("cabin_temp_c", 25)
        heat_index = data.get("heat_index", temp)

        if heat_index < self.TEMP_WARN:
            return max(0, (temp - 22) / (self.TEMP_WARN - 22) * 20)
        elif heat_index < self.TEMP_DANGER:
            return 20 + (heat_index - self.TEMP_WARN) / (self.TEMP_DANGER - self.TEMP_WARN) * 40
        elif heat_index < self.TEMP_CRITICAL:
            return 60 + (heat_index - self.TEMP_DANGER) / (self.TEMP_CRITICAL - self.TEMP_DANGER) * 30
        else:
            return min(100, 90 + (heat_index - self.TEMP_CRITICAL) * 2)

    def _assess_air_quality_risk(self, data):
        co2 = data.get("co2_ppm", 400)
        o2 = data.get("o2_pct", 20.9)

        co2_risk = 0
        if co2 < self.CO2_WARN:
            co2_risk = max(0, (co2 - 400) / (self.CO2_WARN - 400) * 15)
        elif co2 < self.CO2_DANGER:
            co2_risk = 15 + (co2 - self.CO2_WARN) / (self.CO2_DANGER - self.CO2_WARN) * 40
        elif co2 < self.CO2_CRITICAL:
            co2_risk = 55 + (co2 - self.CO2_DANGER) / (self.CO2_CRITICAL - self.CO2_DANGER) * 30
        else:
            co2_risk = min(100, 85 + (co2 - self.CO2_CRITICAL) / 500 * 15)

        o2_risk = 0
        if o2 > self.O2_WARN:
            o2_risk = 0
        elif o2 > self.O2_DANGER:
            o2_risk = (self.O2_WARN - o2) / (self.O2_WARN - self.O2_DANGER) * 50
        elif o2 > self.O2_CRITICAL:
            o2_risk = 50 + (self.O2_DANGER - o2) / (self.O2_DANGER - self.O2_CRITICAL) * 40
        else:
            o2_risk = min(100, 90 + (self.O2_CRITICAL - o2) * 10)

        return round(max(co2_risk, o2_risk), 1)

    def _assess_thermal_risk(self, data):
        if not data.get("thermal_hotspot_detected"):
            return 0
        body_temp = data.get("thermal_max_temp_c", 37)
        if body_temp < 37.5:
            return 10
        elif body_temp < 38.5:
            return 30
        elif body_temp < 39.5:
            return 60
        elif body_temp < 40.5:
            return 85
        else:
            return 100

    def _assess_behavioral_risk(self, camera_data):
        state = camera_data.get("occupant_state", "none")
        state_scores = {"none": 0, "calm": 5, "restless": 40, "distressed": 75, "unconscious": 100}
        base = state_scores.get(state, 0)
        if camera_data.get("crying_detected"):
            base = max(base, 60)
        if camera_data.get("panting_detected"):
            base = max(base, 55)
        motion = camera_data.get("motion_level", 0)
        if state == "unconscious" and motion < 5:
            base = 100
        return float(base)

    def _classify_risk(self, score):
        if score < 15:
            return "safe", "none"
        elif score < 30:
            return "low", "monitor"
        elif score < 50:
            return "moderate", "alert_driver"
        elif score < 75:
            return "high", "alert_contacts"
        else:
            return "critical", "emergency"

    def _identify_risk_factors(self, sensor_data, camera_data):
        factors = []
        temp = sensor_data.get("cabin_temp_c", 25)
        co2 = sensor_data.get("co2_ppm", 400)
        o2 = sensor_data.get("o2_pct", 20.9)

        if temp > self.TEMP_DANGER:
            factors.append("Cabin temperature dangerously high: {:.1f} C".format(temp))
        elif temp > self.TEMP_WARN:
            factors.append("Cabin temperature elevated: {:.1f} C".format(temp))
        if co2 > self.CO2_DANGER:
            factors.append("CO2 levels dangerous: {:.0f} ppm".format(co2))
        elif co2 > self.CO2_WARN:
            factors.append("CO2 levels elevated: {:.0f} ppm".format(co2))
        if o2 < self.O2_DANGER:
            factors.append("Oxygen level critically low: {:.1f}%".format(o2))
        elif o2 < self.O2_WARN:
            factors.append("Oxygen level declining: {:.1f}%".format(o2))
        if sensor_data.get("doors_locked") and sensor_data.get("windows_closed"):
            factors.append("Vehicle sealed: doors locked, windows closed")
        if not sensor_data.get("ac_running") and temp > 28:
            factors.append("AC not running in warm conditions")

        state = camera_data.get("occupant_state", "none")
        if state == "distressed":
            factors.append("Occupant showing signs of distress")
        elif state == "unconscious":
            factors.append("Occupant appears unresponsive")
        if camera_data.get("crying_detected"):
            factors.append("Crying detected")
        if camera_data.get("panting_detected"):
            factors.append("Heavy panting detected")
        return factors

    def _generate_recommendations(self, result):
        recs = []
        level = result.risk_level
        if level == "safe":
            recs.append("Continue monitoring. No immediate action needed.")
        elif level == "low":
            recs.append("Occupant detected. Monitor conditions closely.")
            recs.append("Consider returning to vehicle soon.")
        elif level == "moderate":
            recs.append("WARNING: Return to vehicle immediately.")
            recs.append("Activate remote AC if available.")
            recs.append("Alert sent to driver phone.")
        elif level == "high":
            recs.append("URGENT: Occupant in danger!")
            recs.append("Emergency contacts notified.")
            recs.append("Nearby connected vehicles alerted.")
            recs.append("Initiating auto-ventilation if available.")
        elif level == "critical":
            recs.append("CRITICAL EMERGENCY!")
            recs.append("Emergency services contacted (911).")
            recs.append("All nearby vehicles and bystanders alerted.")
            recs.append("Auto-unlock and ventilation activated.")
            recs.append("GPS location shared with responders.")
        return recs

    def _estimate_danger_time(self, sensor_data, result):
        temp = sensor_data.get("cabin_temp_c", 25)
        if temp >= self.TEMP_CRITICAL:
            return 0
        if result.overall_risk_score < 15:
            return 999
        temp_to_critical = self.TEMP_CRITICAL - temp
        estimated = max(0, temp_to_critical * 2)
        co2 = sensor_data.get("co2_ppm", 400)
        if co2 > self.CO2_DANGER:
            estimated *= 0.5
        return round(estimated, 1)
