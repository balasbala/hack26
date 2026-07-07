"""
Sensor Simulator for AutoGuardian Grid
Simulates: Temperature, Humidity, CO2/Oxygen, Seat Pressure, Thermal Imaging
Supports child/pet, driver-safety and personal (women) safety scenarios.
"""

import random
import math
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional


class Scenario(str, Enum):
    NORMAL = "normal"
    WARMING = "warming"
    CRITICAL = "critical"
    OCCUPIED_SAFE = "occupied_safe"
    # Driver safety
    DRIVER_ALERT = "driver_alert"
    DRIVER_DROWSY = "driver_drowsy"
    DRIVER_SLEEPING = "driver_sleeping"
    DRIVER_UNATTENDED = "driver_unattended"
    # Personal (women) safety
    WOMEN_SAFE = "women_safe"
    WOMEN_DISTRESS = "women_distress"


@dataclass
class SensorData:
    timestamp: float = 0.0
    cabin_temp_c: float = 25.0
    outside_temp_c: float = 30.0
    humidity_pct: float = 45.0
    co2_ppm: float = 400.0
    o2_pct: float = 20.9
    seat_front_left: float = 0.0
    seat_front_right: float = 0.0
    seat_rear_left: float = 0.0
    seat_rear_right: float = 0.0
    thermal_max_temp_c: float = 25.0
    thermal_hotspot_detected: bool = False
    thermal_hotspot_count: int = 0
    engine_running: bool = False
    doors_locked: bool = True
    windows_closed: bool = True
    ac_running: bool = False
    heat_index: float = 25.0

    def to_dict(self):
        return asdict(self)


class SensorSimulator:
    def __init__(self):
        self.scenario = Scenario.NORMAL
        self.start_time = time.time()
        self.tick = 0
        self._base_temp = 28.0
        self._base_humidity = 50.0
        self._base_co2 = 400.0
        self._occupant_present = False
        self._occupant_type = None
        self._occupant_weight = 0.0
        self._occupant_seat = "rear_left"

    def set_scenario(self, scenario, occupant_type=None, occupant_seat="rear_left"):
        self.scenario = Scenario(scenario)
        self._occupant_type = occupant_type
        self._occupant_seat = occupant_seat
        self.tick = 0
        self.start_time = time.time()

        sc = self.scenario.value

        if occupant_type == "child":
            self._occupant_present = True
            self._occupant_weight = random.uniform(10, 25)
        elif occupant_type == "pet":
            self._occupant_present = True
            self._occupant_weight = random.uniform(3, 15)
        else:
            self._occupant_present = False
            self._occupant_weight = 0.0

        # Driver / personal-safety scenarios override occupant + environment
        if sc.startswith("driver"):
            self._occupant_type = "driver"
            if self.scenario == Scenario.DRIVER_UNATTENDED:
                self._occupant_present = False
                self._occupant_weight = 0.0
            else:
                self._occupant_present = True
                self._occupant_weight = random.uniform(65, 85)
                self._occupant_seat = "front_left"
        elif sc.startswith("women"):
            self._occupant_type = "person"
            self._occupant_present = True
            self._occupant_weight = random.uniform(50, 70)
            if self._occupant_seat not in ("rear_left", "rear_right", "front_right"):
                self._occupant_seat = "rear_left"

        # Environment baselines
        if self.scenario == Scenario.NORMAL:
            self._base_temp = random.uniform(22, 28)
            self._base_humidity = random.uniform(40, 55)
            self._base_co2 = 400
        elif self.scenario == Scenario.WARMING:
            self._base_temp = random.uniform(28, 33)
            self._base_humidity = random.uniform(50, 65)
            self._base_co2 = 400
        elif self.scenario == Scenario.CRITICAL:
            self._base_temp = random.uniform(35, 42)
            self._base_humidity = random.uniform(60, 80)
            self._base_co2 = 600
        elif self.scenario == Scenario.OCCUPIED_SAFE:
            self._base_temp = random.uniform(22, 26)
            self._base_humidity = random.uniform(40, 50)
            self._base_co2 = 400
        else:
            # Driver / women scenarios: normal cabin environment
            self._base_temp = random.uniform(22, 28)
            self._base_humidity = random.uniform(40, 55)
            self._base_co2 = 400

    def _noise(self, amplitude=1.0):
        return random.gauss(0, amplitude)

    def _calc_heat_index(self, temp_c, humidity):
        t = temp_c * 9 / 5 + 32
        rh = humidity
        hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh
              - 0.22475541 * t * rh - 0.00683783 * t * t
              - 0.05481717 * rh * rh + 0.00122874 * t * t * rh
              + 0.00085282 * t * rh * rh - 0.00000199 * t * t * rh * rh)
        return round((hi - 32) * 5 / 9, 1)

    def read(self):
        self.tick += 1
        elapsed = self.tick * 2

        data = SensorData()
        data.timestamp = time.time()

        if self.scenario == Scenario.WARMING:
            temp_rise = min(elapsed * 0.008, 20)
            data.cabin_temp_c = round(self._base_temp + temp_rise + self._noise(0.3), 1)
        elif self.scenario == Scenario.CRITICAL:
            temp_rise = min(elapsed * 0.015, 25)
            data.cabin_temp_c = round(self._base_temp + temp_rise + self._noise(0.5), 1)
        elif self.scenario == Scenario.OCCUPIED_SAFE:
            data.cabin_temp_c = round(self._base_temp + self._noise(0.5), 1)
            data.ac_running = True
        else:
            data.cabin_temp_c = round(self._base_temp + self._noise(0.5), 1)

        data.outside_temp_c = round(data.cabin_temp_c - random.uniform(-3, 8), 1)

        if self._occupant_present:
            humidity_rise = min(elapsed * 0.02, 15)
            data.humidity_pct = round(self._base_humidity + humidity_rise + self._noise(1), 1)
        else:
            data.humidity_pct = round(self._base_humidity + self._noise(1.5), 1)
        data.humidity_pct = max(20, min(95, data.humidity_pct))

        if self._occupant_present and not data.ac_running:
            co2_rise = min(elapsed * 0.5, 2000)
            data.co2_ppm = round(self._base_co2 + co2_rise + self._noise(10), 0)
            o2_drop = min(elapsed * 0.002, 3)
            data.o2_pct = round(20.9 - o2_drop + self._noise(0.05), 2)
        else:
            data.co2_ppm = round(self._base_co2 + self._noise(15), 0)
            data.o2_pct = round(20.9 + self._noise(0.05), 2)
        data.co2_ppm = max(350, data.co2_ppm)
        data.o2_pct = max(16, min(21, data.o2_pct))

        data.seat_front_left = 0.0
        data.seat_front_right = 0.0
        data.seat_rear_left = 0.0
        data.seat_rear_right = 0.0
        if self._occupant_present:
            pressure = self._occupant_weight * 2.5 + self._noise(2)
            movement = math.sin(self.tick * 0.3) * 3 + self._noise(1.5)
            setattr(data, "seat_" + self._occupant_seat, round(pressure + movement, 1))

        if self._occupant_present:
            body_temp = 37.0 if self._occupant_type == "child" else 38.5
            if self.scenario == Scenario.CRITICAL:
                body_temp += min(elapsed * 0.01, 3)
            data.thermal_max_temp_c = round(body_temp + self._noise(0.3), 1)
            data.thermal_hotspot_detected = True
            data.thermal_hotspot_count = 1
        else:
            data.thermal_max_temp_c = round(data.cabin_temp_c + self._noise(0.5), 1)
            data.thermal_hotspot_detected = False
            data.thermal_hotspot_count = 0

        sc = self.scenario.value
        driver_mode = sc.startswith("driver")
        women_mode = sc.startswith("women")

        # Driver scenarios: engine running (vehicle in use); women rides too
        data.engine_running = driver_mode or women_mode
        data.doors_locked = self.scenario != Scenario.OCCUPIED_SAFE
        data.windows_closed = self.scenario != Scenario.OCCUPIED_SAFE
        data.ac_running = (self.scenario == Scenario.OCCUPIED_SAFE) or driver_mode or women_mode

        if data.cabin_temp_c > 26:
            data.heat_index = self._calc_heat_index(data.cabin_temp_c, data.humidity_pct)
        else:
            data.heat_index = data.cabin_temp_c

        return data
