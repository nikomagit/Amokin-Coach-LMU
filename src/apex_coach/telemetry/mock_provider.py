"""Simulador determinista de telemetria en Monza (GT3) para modo Demo y pruebas."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from .base import TelemetryProvider
from .models import TelemetryFrame

MONZA_TRACK_LENGTH_M = 5780.64
MONZA_TRACK_NAME = "Autodromo Nazionale Monza"
MONZA_VEHICLE_NAME = "Demo GT3 (Ferrari 296 GT3)"


@dataclass(frozen=True)
class _CornerSegment:
    name: str
    brake_start_m: float
    peak_end_m: float
    trail_end_m: float
    apex_m: float
    exit_m: float
    entry_speed_kmh: float
    apex_speed_kmh: float
    peak_brake: float
    min_gear: int
    steer_sign: float  # -1 izquierda, +1 derecha
    entry_lat: float
    apex_lat: float
    exit_lat: float


# Zonas de frenada y trazado realista calibradas a LMU en Monza (5780.64 m)
_MONZA_SEGMENTS: tuple[_CornerSegment, ...] = (
    _CornerSegment(
        name="Variante del Rettifilo (T1-T2)",
        brake_start_m=766.0,
        peak_end_m=840.0,
        trail_end_m=910.0,
        apex_m=925.0,
        exit_m=1025.0,
        entry_speed_kmh=264.0,
        apex_speed_kmh=64.0,
        peak_brake=0.96,
        min_gear=1,
        steer_sign=1.0,
        entry_lat=-0.75,
        apex_lat=0.82,
        exit_lat=-0.70,
    ),
    _CornerSegment(
        name="Variante della Roggia (T4-T5)",
        brake_start_m=1986.0,
        peak_end_m=2050.0,
        trail_end_m=2115.0,
        apex_m=2130.0,
        exit_m=2220.0,
        entry_speed_kmh=252.0,
        apex_speed_kmh=84.0,
        peak_brake=0.94,
        min_gear=2,
        steer_sign=-1.0,
        entry_lat=0.75,
        apex_lat=-0.78,
        exit_lat=0.70,
    ),
    _CornerSegment(
        name="Curva di Lesmo 1 (T6)",
        brake_start_m=2440.0,
        peak_end_m=2480.0,
        trail_end_m=2540.0,
        apex_m=2555.0,
        exit_m=2625.0,
        entry_speed_kmh=188.0,
        apex_speed_kmh=130.0,
        peak_brake=0.78,
        min_gear=3,
        steer_sign=1.0,
        entry_lat=-0.75,
        apex_lat=0.60,
        exit_lat=-0.80,
    ),
    _CornerSegment(
        name="Curva di Lesmo 2 (T7)",
        brake_start_m=2790.0,
        peak_end_m=2835.0,
        trail_end_m=2895.0,
        apex_m=2910.0,
        exit_m=2965.0,
        entry_speed_kmh=186.0,
        apex_speed_kmh=116.0,
        peak_brake=0.84,
        min_gear=3,
        steer_sign=1.0,
        entry_lat=-0.75,
        apex_lat=0.65,
        exit_lat=-0.80,
    ),
    _CornerSegment(
        name="Variante Ascari (T8-T10)",
        brake_start_m=3802.0,
        peak_end_m=3870.0,
        trail_end_m=3935.0,
        apex_m=3955.0,
        exit_m=4175.0,
        entry_speed_kmh=252.0,
        apex_speed_kmh=132.0,
        peak_brake=0.90,
        min_gear=3,
        steer_sign=-1.0,
        entry_lat=0.75,
        apex_lat=-0.75,
        exit_lat=-0.65,
    ),
    _CornerSegment(
        name="Curva Alboreto / Parabolica (T11)",
        brake_start_m=5008.0,
        peak_end_m=5070.0,
        trail_end_m=5145.0,
        apex_m=5175.0,
        exit_m=5340.0,
        entry_speed_kmh=254.0,
        apex_speed_kmh=126.0,
        peak_brake=0.88,
        min_gear=3,
        steer_sign=1.0,
        entry_lat=-0.75,
        apex_lat=0.75,
        exit_lat=-0.80,
    ),
)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def evaluate_monza_profile(
    dist_m: float,
    brake_shift_m: float = 0.0,
    abrupt_release: bool = False,
) -> tuple[float, float, float, float, int, float]:
    """Calcula (speed_ms, throttle, brake, steering, gear, lateral_norm) a una distancia."""
    d = dist_m % MONZA_TRACK_LENGTH_M
    top_speed_kmh = 276.0

    for seg in _MONZA_SEGMENTS:
        b_start = seg.brake_start_m + brake_shift_m
        p_end = seg.peak_end_m + brake_shift_m * 0.7
        t_end = seg.trail_end_m + brake_shift_m * 0.4

        if b_start - 80.0 <= d <= seg.exit_m:
            # Acercamiento previo al punto de frenada
            if d < b_start:
                lat = seg.entry_lat * _smoothstep(b_start - 80.0, b_start, d)
                speed_kmh = seg.entry_speed_kmh
                return speed_kmh / 3.6, 1.0, 0.0, 0.0, 6, lat

            # Fase de frenada fuerte
            if d <= p_end:
                t = (d - b_start) / max(1.0, p_end - b_start)
                ramp = min(1.0, t / 0.18)
                brake = seg.peak_brake * ramp
                speed_kmh = seg.entry_speed_kmh - (seg.entry_speed_kmh - seg.apex_speed_kmh) * (0.68 * t)
                gear = max(seg.min_gear, int(round(6 - (6 - seg.min_gear) * (0.75 * t))))
                lat = seg.entry_lat
                steer = seg.steer_sign * 0.08 * t
                return speed_kmh / 3.6, 0.0, brake, steer, gear, lat

            # Fase de trail braking hacia el vertice
            if d <= t_end:
                t = (d - p_end) / max(1.0, t_end - p_end)
                if abrupt_release:
                    brake = seg.peak_brake * max(0.0, 1.0 - t * 3.5)
                else:
                    brake = seg.peak_brake * (1.0 - t) ** 1.25
                speed_kmh = seg.entry_speed_kmh - (seg.entry_speed_kmh - seg.apex_speed_kmh) * (0.68 + 0.32 * t)
                steer = seg.steer_sign * (0.12 + 0.45 * math.sin(math.pi * 0.5 * t))
                lat = seg.entry_lat + (seg.apex_lat - seg.entry_lat) * _smoothstep(p_end, t_end, d)
                return speed_kmh / 3.6, 0.0, brake, steer, seg.min_gear, lat

            # Vertice a salida de curva
            if d <= seg.exit_m:
                t = (d - t_end) / max(1.0, seg.exit_m - t_end)
                throttle = _smoothstep(t_end, t_end + 35.0, d)
                speed_kmh = seg.apex_speed_kmh + (min(220.0, seg.entry_speed_kmh) - seg.apex_speed_kmh) * (t ** 0.85)
                steer = seg.steer_sign * max(0.0, 0.55 * (1.0 - t))
                lat = seg.apex_lat + (seg.exit_lat - seg.apex_lat) * _smoothstep(seg.apex_m, seg.exit_m, d)
                gear = min(6, seg.min_gear + int(t * 2.4))
                return speed_kmh / 3.6, throttle, 0.0, steer, gear, lat

    # Rectas entre curvas: aceleracion progresiva hacia velocidad punta
    if d < 766.0:
        speed_kmh = 225.0 + 40.0 * _smoothstep(0.0, 680.0, d)
        lat = -0.68 * _smoothstep(480.0, 700.0, d)
    elif d < 1986.0:
        # Curva Grande hacia Roggia
        speed_kmh = 185.0 + 67.0 * _smoothstep(1025.0, 1900.0, d)
        lat = 0.72 * math.sin(_smoothstep(1150.0, 1750.0, d) * math.pi)
    elif d < 2440.0:
        speed_kmh = 155.0 + 33.0 * _smoothstep(2220.0, 2380.0, d)
        lat = 0.65 - 1.40 * _smoothstep(2240.0, 2390.0, d)
    elif d < 2790.0:
        speed_kmh = 150.0 + 36.0 * _smoothstep(2625.0, 2740.0, d)
        lat = -0.75
    elif d < 3802.0:
        speed_kmh = 175.0 + 77.0 * _smoothstep(2965.0, 3720.0, d)
        lat = -0.72 + 1.45 * _smoothstep(3280.0, 3720.0, d)
    elif d < 5008.0:
        speed_kmh = 195.0 + 59.0 * _smoothstep(4175.0, 4920.0, d)
        lat = -0.72
    else:
        speed_kmh = 190.0 + 42.0 * _smoothstep(5340.0, MONZA_TRACK_LENGTH_M, d)
        lat = -0.70 * (1.0 - 0.6 * _smoothstep(5340.0, MONZA_TRACK_LENGTH_M, d))

    gear = 4 if speed_kmh < 195 else (5 if speed_kmh < 238 else 6)
    return speed_kmh / 3.6, 1.0, 0.0, 0.0, gear, lat


class MockMonzaProvider(TelemetryProvider):
    """Emite telemetria sintetica a 60 Hz simulando vueltas GT3 en Monza."""

    def __init__(self, start_dist_m: float = 450.0, simulate_errors: bool = True) -> None:
        self._connected = False
        self._dist_m = start_dist_m % MONZA_TRACK_LENGTH_M
        self._lap_number = 1
        self._lap_time_s = 0.0
        self._last_tick = time.monotonic()
        self._simulate_errors = simulate_errors

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        self._connected = True
        self._last_tick = time.monotonic()
        return True

    def read(self) -> TelemetryFrame | None:
        if not self._connected:
            return None

        now = time.monotonic()
        dt = min(0.05, max(0.005, now - self._last_tick))
        self._last_tick = now

        # En vueltas pares simula frenar algo tarde en la primera mitad para mostrar correcciones
        brake_shift_m = 0.0
        abrupt_release = False
        if self._simulate_errors and self._lap_number % 2 == 0:
            brake_shift_m = 16.0
            abrupt_release = True

        speed_ms, throttle, brake, steering, gear, lat = evaluate_monza_profile(
            self._dist_m,
            brake_shift_m=brake_shift_m,
            abrupt_release=abrupt_release,
        )

        self._dist_m += speed_ms * dt
        self._lap_time_s += dt
        if self._dist_m >= MONZA_TRACK_LENGTH_M:
            self._dist_m -= MONZA_TRACK_LENGTH_M
            self._lap_number += 1
            self._lap_time_s = 0.0

        rpm = 4200.0 + (speed_ms * 3.6 / 280.0) * 3900.0 + (gear * 120.0)
        rpm = min(8400.0, rpm)

        return TelemetryFrame(
            timestamp=now,
            sim_name="DEMO",
            connected=True,
            in_realtime=True,
            track_name=MONZA_TRACK_NAME,
            vehicle_name=MONZA_VEHICLE_NAME,
            track_length_m=MONZA_TRACK_LENGTH_M,
            lap_number=self._lap_number,
            lap_dist_m=self._dist_m,
            lap_time_s=self._lap_time_s,
            lap_invalidated=False,
            in_pits=False,
            speed_ms=speed_ms,
            speed_kmh=speed_ms * 3.6,
            gear=gear,
            rpm=rpm,
            max_rpm=8500.0,
            throttle=throttle,
            brake=brake,
            steering=steering,
            clutch=0.0,
            abs_active=brake > 0.90,
            tc_active=False,
            wheel_lock_front=False,
            path_lateral_m=lat * 6.0,
            track_edge_m=6.0,
            lateral_norm=lat,
            delta_best_s=0.18 * (self._lap_number % 2),
        )

    def close(self) -> None:
        self._connected = False
