"""
Alert / Notification system for AutoGuardian Grid.
Supports multiple safety subjects (Occupant / Driver / Person).
"""

import time
from dataclasses import dataclass, asdict
from collections import deque


@dataclass
class Alert:
    timestamp: float
    level: str
    title: str
    message: str
    action: str
    acknowledged: bool = False

    def to_dict(self):
        return asdict(self)


class AlertManager:
    def __init__(self, max_history=100):
        self.history = deque(maxlen=max_history)
        self._last_alert_level = "safe"
        self._cooldown = {}

    def process_risk(self, risk_assessment, subject="Occupant"):
        new_alerts = []
        level = risk_assessment.get("risk_level", "safe")
        action = risk_assessment.get("action_required", "none")
        score = risk_assessment.get("overall_risk_score", 0)
        now = time.time()

        cooldown_key = level
        last_time = self._cooldown.get(cooldown_key, 0)
        cooldown_sec = 60 if level in ("safe", "low") else 30 if level == "moderate" else 10

        if level == self._last_alert_level and (now - last_time) < cooldown_sec:
            return []

        self._cooldown[cooldown_key] = now
        self._last_alert_level = level

        if level == "low":
            alert = Alert(timestamp=now, level="low",
                title="{} Detected".format(subject),
                message="{} detected. Risk score: {:.0f}/100.".format(subject, score),
                action=action)
            new_alerts.append(alert)
        elif level == "moderate":
            alert = Alert(timestamp=now, level="moderate",
                title="Warning: {} Needs Attention".format(subject),
                message="Conditions worsening for {}. Risk score: {:.0f}/100. Take action.".format(subject.lower(), score),
                action=action)
            new_alerts.append(alert)
        elif level == "high":
            alert = Alert(timestamp=now, level="high",
                title="DANGER: {} at Risk".format(subject),
                message="{} is in danger! Risk score: {:.0f}/100. Emergency contacts notified.".format(subject, score),
                action=action)
            new_alerts.append(alert)
        elif level == "critical":
            alert = Alert(timestamp=now, level="critical",
                title="CRITICAL: {} Emergency".format(subject),
                message="CRITICAL EMERGENCY! Risk score: {:.0f}/100. Emergency services dispatched.".format(score),
                action=action)
            new_alerts.append(alert)

        for a in new_alerts:
            self.history.appendleft(a)
        return new_alerts

    def get_history(self, limit=20):
        return [a.to_dict() for a in list(self.history)[:limit]]

    def clear(self):
        self.history.clear()
        self._last_alert_level = "safe"
        self._cooldown.clear()
