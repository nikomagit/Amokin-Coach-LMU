"""Grabador automatico de vueltas y gestion de Personal Best (con bloqueo de referencia Pro)."""

from __future__ import annotations

from pathlib import Path

from ..config import REFERENCE_LAPS_DIR
from ..telemetry.models import TelemetryFrame
from .lap_data import LapSample, ReferenceLap, has_continuous_lap_coverage, slugify_name


class LapRecorder:
    """Acumula muestras en pista y actualiza el PB local si la referencia no esta bloqueada."""

    def __init__(
        self,
        output_dir: Path = REFERENCE_LAPS_DIR,
        lock_reference: bool = False,
    ) -> None:
        self._output_dir = output_dir
        self.lock_reference = lock_reference
        self._samples: list[LapSample] = []
        self._current_lap: int | None = None
        self._last_dist: float | None = None
        self._lap_invalidated = False
        self._touched_pits = False
        self._best_lap_time_s: float | None = None
        self._last_track = ""
        self._last_vehicle = ""
        self._last_track_len = 0.0

    def reset(self) -> None:
        self._samples.clear()
        self._current_lap = None
        self._last_dist = None
        self._lap_invalidated = False
        self._touched_pits = False

    def set_best_time(self, lap_time_s: float | None) -> None:
        self._best_lap_time_s = lap_time_s

    def process_frame(self, frame: TelemetryFrame) -> ReferenceLap | None:
        """Procesa un frame; devuelve un nuevo ReferenceLap si se batio el PB y no esta bloqueado."""
        if not frame.connected or not frame.in_realtime:
            return None
        if frame.in_pits:
            self._touched_pits = True
            return None
        if frame.track_length_m < 100.0:
            return None

        # Reinicia si cambio de circuito o auto
        if self._last_track and (
            frame.track_name != self._last_track or frame.vehicle_name != self._last_vehicle
        ):
            self.reset()
            self._best_lap_time_s = None

        self._last_track = frame.track_name
        self._last_vehicle = frame.vehicle_name
        self._last_track_len = frame.track_length_m

        crossed_finish = False
        if self._current_lap is not None and frame.lap_number > self._current_lap:
            crossed_finish = True
        elif (
            self._last_dist is not None
            and self._last_dist > frame.track_length_m * 0.75
            and frame.lap_dist_m < frame.track_length_m * 0.25
        ):
            crossed_finish = True

        new_reference: ReferenceLap | None = None
        if crossed_finish:
            if len(self._samples) >= 50:
                new_reference = self._finalize_lap()
            self._samples.clear()
            self._lap_invalidated = False
            self._touched_pits = False

        self._current_lap = frame.lap_number
        self._last_dist = frame.lap_dist_m
        if frame.lap_invalidated:
            self._lap_invalidated = True

        self._samples.append(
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
        return new_reference

    def _finalize_lap(self) -> ReferenceLap | None:
        if self._lap_invalidated or self._touched_pits or not self._samples:
            return None

        # Exige vuelta lanzada completa y continua desde meta hasta meta (descarta salidas de boxes o huecos de wrap)
        if not has_continuous_lap_coverage(self._samples, self._last_track_len):
            return None

        lap_time_s = max(s.lap_time_s for s in self._samples)
        if lap_time_s <= 10.0:
            return None

        # Si hay una referencia Pro bloqueada, no sobrescribir ni guardar PB sobre ella
        if self.lock_reference:
            return None

        if self._best_lap_time_s is not None and lap_time_s >= self._best_lap_time_s:
            return None

        ref = ReferenceLap.from_samples(
            track_name=self._last_track,
            vehicle_name=self._last_vehicle,
            track_length_m=self._last_track_len,
            lap_time_s=lap_time_s,
            samples=self._samples,
            source_label="PB",
        )
        self._best_lap_time_s = lap_time_s

        filename = f"{slugify_name(self._last_track)}_{slugify_name(self._last_vehicle)}_best.json"
        ref.save(self._output_dir / filename)
        return ref
