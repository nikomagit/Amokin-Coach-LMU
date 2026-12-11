"""Capturador en sesion de vueltas rapidas de rivales e IA en Le Mans Ultimate."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..config import COMMUNITY_LAPS_DIR
from ..telemetry.models import TelemetryFrame
from .analyzer import detect_braking_zones
from .lap_data import LapSample, ReferenceLap, has_continuous_lap_coverage, slugify_name


@dataclass
class _SlotTrackBuffer:
    lap_number: int | None = None
    last_dist: float | None = None
    invalidated: bool = False
    touched_pits: bool = False
    track_name: str = ""
    vehicle_name: str = ""
    track_len: float = 0.0
    samples: list[LapSample] = field(default_factory=list)


class SessionRivalRecorder:
    """Graba vueltas limpias de la IA/rivales para cubrir cualquier pista y auto de LMU."""

    def __init__(self, output_dir: Path = COMMUNITY_LAPS_DIR) -> None:
        self._output_dir = output_dir
        self._slots: dict[int, _SlotTrackBuffer] = {}
        self._best_times: dict[tuple[str, str], float] = {}

    def process_vehicles_all(self, vehicles: list[tuple[int, TelemetryFrame]]) -> list[ReferenceLap]:
        """Procesa frames de rivales/IA y devuelve todas las vueltas record guardadas en este tick."""
        saved_laps: list[ReferenceLap] = []
        for slot_id, frame in vehicles:
            if not frame.connected or not frame.in_realtime or frame.track_length_m < 100.0:
                continue

            buf = self._slots.get(slot_id)
            if buf is None:
                buf = _SlotTrackBuffer()
                self._slots[slot_id] = buf

            if frame.in_pits:
                buf.touched_pits = True
                continue

            if buf.track_name and (
                frame.track_name != buf.track_name or frame.vehicle_name != buf.vehicle_name
            ):
                buf = _SlotTrackBuffer()
                self._slots[slot_id] = buf

            buf.track_name = frame.track_name
            buf.vehicle_name = frame.vehicle_name
            buf.track_len = frame.track_length_m

            crossed = False
            if buf.lap_number is not None and frame.lap_number > buf.lap_number:
                crossed = True
            elif (
                buf.last_dist is not None
                and buf.last_dist > frame.track_length_m * 0.75
                and frame.lap_dist_m < frame.track_length_m * 0.25
            ):
                crossed = True

            if crossed:
                if len(buf.samples) >= 50:
                    saved = self._finalize_slot(buf)
                    if saved is not None:
                        saved_laps.append(saved)
                buf.samples.clear()
                buf.invalidated = False
                buf.touched_pits = False

            buf.lap_number = frame.lap_number
            buf.last_dist = frame.lap_dist_m
            if frame.lap_invalidated:
                buf.invalidated = True

            buf.samples.append(
                LapSample(
                    lap_dist_m=frame.lap_dist_m,
                    speed_ms=frame.speed_ms,
                    throttle=frame.throttle,
                    brake=frame.brake,
                    steering=frame.steering,
                    gear=frame.gear,
                    lateral_norm=frame.lateral_norm,
                    lap_time_s=frame.lap_time_s,
                )
            )
        return saved_laps

    def process_vehicles(self, vehicles: list[tuple[int, TelemetryFrame]]) -> ReferenceLap | None:
        """Procesa frames de rivales/IA; devuelve un ReferenceLap si alguno marco nuevo record."""
        saved_laps = self.process_vehicles_all(vehicles)
        if not saved_laps:
            return None
        return min(saved_laps, key=lambda r: r.lap_time_s)

    def _finalize_slot(self, buf: _SlotTrackBuffer) -> ReferenceLap | None:
        if buf.invalidated or buf.touched_pits or not buf.samples:
            return None
        if (buf.lap_number or 0) < 1:
            return None

        if not has_continuous_lap_coverage(buf.samples, buf.track_len):
            return None

        # Descarta vehiculos cuya telemetria remota no incluya datos reales de freno
        if max(s.brake for s in buf.samples) < 0.25:
            return None

        start_times = [s.lap_time_s for s in buf.samples if s.lap_dist_m <= buf.track_len * 0.25]
        if start_times and min(start_times) > 25.0:
            return None

        tail_times = [s.lap_time_s for s in buf.samples if s.lap_dist_m >= buf.track_len * 0.75]
        lap_time_s = max(tail_times) if tail_times else max(s.lap_time_s for s in buf.samples)
        if lap_time_s <= 15.0 or lap_time_s > 600.0:
            return None

        key = (slugify_name(buf.track_name), slugify_name(buf.vehicle_name))
        out_path = self._output_dir / f"{key[0]}__{key[1]}__session_fast.json"
        if key not in self._best_times and out_path.exists():
            try:
                self._best_times[key] = ReferenceLap.load(out_path).lap_time_s
            except (OSError, KeyError, ValueError):
                pass

        prev_best = self._best_times.get(key)
        if prev_best is not None and lap_time_s >= prev_best:
            return None

        ref = ReferenceLap.from_samples(
            track_name=buf.track_name,
            vehicle_name=buf.vehicle_name,
            track_length_m=buf.track_len,
            lap_time_s=lap_time_s,
            samples=buf.samples,
            source_label=f"IA LMU ({buf.vehicle_name})",
        )
        if len(detect_braking_zones(ref)) < 2:
            return None
        self._best_times[key] = lap_time_s
        ref.save(out_path)
        return ref
