"""Modelos de telemetria unificados independientes del simulador."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TelemetryFrame:
    """Instantanea normalizada de telemetria para cualquier simulador."""

    timestamp: float
    sim_name: str
    connected: bool
    in_realtime: bool

    track_name: str
    vehicle_name: str
    track_length_m: float

    lap_number: int
    lap_dist_m: float
    lap_time_s: float
    lap_invalidated: bool
    in_pits: bool

    speed_ms: float
    speed_kmh: float
    gear: int
    rpm: float
    max_rpm: float

    throttle: float
    brake: float
    steering: float
    clutch: float

    abs_active: bool
    tc_active: bool
    wheel_lock_front: bool

    path_lateral_m: float
    track_edge_m: float
    lateral_norm: float

    delta_best_s: float
