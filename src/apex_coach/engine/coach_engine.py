"""Motor en tiempo real que sincroniza telemetria, referencia, beeps y voz."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..audio.beeps import BrakingBeeper
from ..audio.voice_coach import VoiceCoach
from ..config import REFERENCE_LAPS_DIR, TRACKS_DIR, AppConfig
from ..guides.loader import find_guide_for_track
from ..guides.schema import TrackCue, TrackGuide
from ..laps.analyzer import BrakingZone, detect_braking_zones, evaluate_corner_execution
from ..laps.lap_data import LapSample, ReferenceLap, slugify_name
from ..laps.recorder import LapRecorder
from ..laps.vehicle_classes import (
    CAR_CLASSES,
    CLASS_FALLBACK_ORDER,
    classify_vehicle_class,
    find_best_class_lap,
    track_matches_name,
)
from ..telemetry.models import TelemetryFrame


@dataclass(frozen=True)
class OverlaySnapshot:
    """Instantanea lista para dibujar en el overlay a 60 FPS."""

    sim_name: str
    connected: bool
    in_realtime: bool
    track_name: str
    vehicle_name: str
    speed_kmh: float
    gear: int
    lap_number: int
    lap_dist_m: float
    delta_best_s: float

    reference_label: str
    reference_lap_time_s: float | None
    reference_locked: bool

    history_actual_brake: np.ndarray
    history_actual_throttle: np.ndarray
    history_ref_brake: np.ndarray
    history_ref_throttle: np.ndarray

    lookahead_ref_brake: np.ndarray
    lookahead_ref_throttle: np.ndarray
    lookahead_trail_mask: np.ndarray

    next_zone_dist_m: float | None
    time_to_brake_s: float | None
    target_gear: int | None
    countdown_step: int  # -1 = sin cuenta, 0..3 = pasos activos
    in_trail_braking_zone: bool
    braking_phase: str  # "idle" | "approach" | "brake" | "trail"

    corner_name: str
    hud_cue_text: str
    last_corner_feedback_text: str

    actual_lateral_norm: float
    ref_lateral_norm: float
    target_lateral_hint: str | None


class CoachEngine:
    """Orquesta deteccion de puntos de frenada, trail braking y posicionamiento."""

    _HISTORY_POINTS = 90
    _LOOKAHEAD_POINTS = 80
    _BEEP_THRESHOLDS = (1.50, 1.00, 0.50, 0.08)

    def __init__(
        self,
        config: AppConfig,
        beeper: BrakingBeeper | None = None,
        voice_coach: VoiceCoach | None = None,
        tracks_dir: Path = TRACKS_DIR,
        reference_dir: Path = REFERENCE_LAPS_DIR,
    ) -> None:
        self.config = config
        self.beeper = beeper or BrakingBeeper(enabled=config.enable_beeps, volume=config.beep_volume)
        self.voice = voice_coach or VoiceCoach(
            enabled=config.enable_voice,
            volume=config.voice_volume,
            voice_name=config.voice_name,
        )
        self._tracks_dir = tracks_dir
        self._reference_dir = reference_dir

        self.recorder = LapRecorder(
            output_dir=reference_dir,
            lock_reference=config.lock_reference,
        )
        self.reference_lap: ReferenceLap | None = None
        self._explicit_reference = False
        self.braking_zones: list[BrakingZone] = []
        self.track_guide: TrackGuide | None = None

        self._loaded_track_key = ""
        self._history: deque[tuple[float, float, float, float]] = deque(maxlen=240)
        self._fired_beeps: set[tuple[int, int, int]] = set()
        self._fired_cues: set[tuple[int, str]] = set()
        self._evaluated_zones: set[tuple[int, int]] = set()
        self._corner_samples: deque[LapSample] = deque(maxlen=450)
        self._last_lap_seen: int | None = None

        self._active_hud_cue = "Esperando telemetria..."
        self._active_corner_name = ""
        self._last_feedback_text = ""
        self._active_target_lateral: str | None = None

    def set_reference_locked(self, locked: bool) -> None:
        self.config.lock_reference = locked
        self.recorder.lock_reference = locked

    def resolved_target_class(self, vehicle_name: str) -> str:
        """Devuelve la clase configurada manualmente o la detectada del auto actual."""
        pref = (self.config.preferred_class or "auto").strip()
        if pref in CAR_CLASSES:
            return pref
        return classify_vehicle_class(vehicle_name)

    def set_preferred_class(self, car_class: str) -> None:
        """Cambia la preferencia de clase ('auto', 'GT3', 'LMP2', 'LMP3', 'Hypercar')."""
        self.config.preferred_class = car_class if car_class in CAR_CLASSES else "auto"
        self._loaded_track_key = ""
        if not self.config.lock_reference:
            self._explicit_reference = False

    def load_class_reference(
        self,
        track_name: str,
        car_class: str,
        lock_reference: bool = False,
    ) -> ReferenceLap | None:
        """Carga manualmente la mejor referencia IA de una pista para la clase indicada."""
        found = find_best_class_lap(
            track_name,
            car_class,
            reference_dir=self._reference_dir,
            tracks_dir=self._tracks_dir,
        )
        if found is None:
            return None
        ref, _ = found
        guide = find_guide_for_track(track_name, self._tracks_dir)
        self.track_guide = guide
        if guide is not None:
            self.voice.prewarm([c.spoken_text for c in guide.cues])
        self.config.preferred_class = car_class
        self._loaded_track_key = f"{track_name.lower()}|{car_class}"
        self.load_reference_lap(ref, lock_reference=lock_reference, explicit=True)
        return ref

    def load_reference_lap(
        self,
        ref: ReferenceLap,
        lock_reference: bool | None = None,
        explicit: bool = True,
    ) -> None:
        """Carga una vuelta de referencia (Pro o PB) y recalcula zonas de frenada."""
        self.reference_lap = ref
        self._explicit_reference = explicit
        self.braking_zones = detect_braking_zones(ref)
        if lock_reference is not None:
            self.set_reference_locked(lock_reference)
        if not self.config.lock_reference and ref.source_label == "PB":
            self.recorder.set_best_time(ref.lap_time_s)
        self._fired_beeps.clear()
        self._evaluated_zones.clear()

    def _auto_load_for_track(self, track_name: str, vehicle_name: str) -> None:
        if not track_name:
            return
        target_class = self.resolved_target_class(vehicle_name)
        key = f"{track_name.lower()}|{target_class}"
        if key == self._loaded_track_key:
            return
        self._loaded_track_key = key

        guide = find_guide_for_track(track_name, self._tracks_dir)
        self.track_guide = guide
        if guide is not None:
            self.voice.prewarm([c.spoken_text for c in guide.cues])

        # Si ya hay una referencia cargada explicitamente o bloqueada para este circuito, se conserva
        if self.reference_lap is not None and (self.config.lock_reference or self._explicit_reference):
            if track_matches_name(self.reference_lap.track_name, track_name, tracks_dir=self._tracks_dir):
                return

        if not self._reference_dir.exists():
            return

        # 1) Referencia IA de la misma pista y misma clase (ej. GT3 / LMP2 / LMP3 / Hypercar)
        exact_class = find_best_class_lap(
            track_name,
            target_class,
            reference_dir=self._reference_dir,
            tracks_dir=self._tracks_dir,
        )
        if exact_class is not None:
            self.load_reference_lap(exact_class[0], explicit=False)
            return

        # 2) PB del piloto para esta pista y modelo exacto (o misma clase)
        track_slug = slugify_name(track_name)
        veh_slug = slugify_name(vehicle_name)
        exact_pb = self._reference_dir / f"{track_slug}_{veh_slug}_best.json"
        if exact_pb.exists():
            try:
                self.load_reference_lap(ReferenceLap.load(exact_pb), explicit=False)
                return
            except (OSError, KeyError, ValueError):
                pass

        # 3) Fallback ordenado por clase dentro de la misma pista
        for fb_class in CLASS_FALLBACK_ORDER.get(target_class, CAR_CLASSES):
            if fb_class == target_class:
                continue
            fb = find_best_class_lap(
                track_name,
                fb_class,
                reference_dir=self._reference_dir,
                tracks_dir=self._tracks_dir,
            )
            if fb is not None:
                self.load_reference_lap(fb[0], explicit=False)
                return

        # 4) Fallback local (ej. monza_demo_gt3.json o PB del mismo circuito)
        for p in sorted(self._reference_dir.glob("*.json")):
            if track_slug in p.stem or ("monza" in track_slug and "monza" in p.stem):
                try:
                    self.load_reference_lap(ReferenceLap.load(p), explicit=False)
                    return
                except (OSError, KeyError, ValueError):
                    continue

    def _forward_distance(self, from_m: float, to_m: float, track_len: float) -> float:
        if track_len <= 1.0:
            return max(0.0, to_m - from_m)
        return (to_m - from_m) % track_len

    def _find_next_zone(self, dist_m: float, track_len: float) -> tuple[BrakingZone | None, float | None]:
        if not self.braking_zones:
            return None, None
        best_zone: BrakingZone | None = None
        best_dist: float | None = None
        for z in self.braking_zones:
            # Si estamos dentro de la zona de frenada, dist = 0
            if z.start_dist_m <= dist_m <= z.end_dist_m:
                return z, 0.0
            fwd = self._forward_distance(dist_m, z.start_dist_m, track_len)
            if best_dist is None or fwd < best_dist:
                best_dist = fwd
                best_zone = z
        return best_zone, best_dist

    def _compute_trail_mask(self, lookahead_brake: np.ndarray) -> np.ndarray:
        """Marca los puntos futuros donde el freno referencia va soltandose progresivamente."""
        mask = np.zeros(len(lookahead_brake), dtype=bool)
        if len(lookahead_brake) < 4:
            return mask
        grad = np.gradient(lookahead_brake)
        for i in range(len(lookahead_brake)):
            b = float(lookahead_brake[i])
            if 0.08 <= b <= 0.78 and grad[i] < -0.004:
                mask[i] = True
        return mask

    def _matching_corner_name(self, dist_m: float, track_len: float) -> str:
        if self.track_guide is None:
            return ""
        best_name = ""
        best_delta = 1e9
        for cue in self.track_guide.cues:
            if cue.category in ("braking", "trail_braking"):
                fwd = self._forward_distance(dist_m, cue.anchor_dist_m, track_len)
                circ = min(fwd, track_len - fwd) if track_len > 1.0 else abs(cue.anchor_dist_m - dist_m)
                if circ < best_delta:
                    best_delta = circ
                    best_name = cue.corner_name
        return best_name

    def _process_cues_and_beeps(
        self,
        frame: TelemetryFrame,
        next_zone: BrakingZone | None,
        next_dist: float | None,
        ttb: float | None,
    ) -> int:
        countdown_step = -1
        if not frame.in_realtime or frame.in_pits:
            return countdown_step

        track_len = max(1.0, frame.track_length_m)
        if self._last_lap_seen is not None and frame.lap_number != self._last_lap_seen:
            # Limpia estado de la vuelta anterior para evitar crecer en memoria
            self._fired_beeps = {k for k in self._fired_beeps if k[0] == frame.lap_number}
            self._fired_cues = {k for k in self._fired_cues if k[0] == frame.lap_number}
            self._evaluated_zones = {k for k in self._evaluated_zones if k[0] == frame.lap_number}
        self._last_lap_seen = frame.lap_number

        # 1) Beeps de cuenta regresiva sobre la proxima zona de frenada
        if next_zone is not None and ttb is not None and frame.speed_kmh > 55.0:
            for step, threshold in enumerate(self._BEEP_THRESHOLDS):
                if ttb <= threshold:
                    countdown_step = step
            if 0 <= countdown_step <= 3 and ttb <= 1.55:
                key = (frame.lap_number, next_zone.zone_id, countdown_step)
                if key not in self._fired_beeps:
                    self._fired_beeps.add(key)
                    self.beeper.play_step(countdown_step)

        # 2) Cues de la guia de circuito (frenada, trail braking y posicionamiento)
        if self.track_guide is not None and frame.speed_kmh > 35.0:
            for cue in self.track_guide.cues:
                lead_m = (
                    cue.trigger_lead_m
                    if cue.trigger_lead_m is not None
                    else max(35.0, frame.speed_ms * self.config.cue_lead_seconds)
                )
                fwd = self._forward_distance(frame.lap_dist_m, cue.anchor_dist_m, track_len)
                if fwd <= lead_m:
                    cue_key = (frame.lap_number, cue.cue_id)
                    if cue_key not in self._fired_cues:
                        self._fired_cues.add(cue_key)
                        self._active_hud_cue = cue.hud_text
                        self._active_corner_name = cue.corner_name
                        self._active_target_lateral = cue.target_lateral
                        prio = 2 if cue.category == "braking" else 1
                        self.voice.speak(cue.spoken_text, priority=prio, cooldown_s=2.0)
        elif next_zone is not None and next_dist is not None and frame.speed_kmh > 45.0:
            # Fallback automatico desde telemetria cuando no hay guia JSON para el circuito
            lead_m = max(65.0, frame.speed_ms * self.config.cue_lead_seconds)
            if next_dist <= lead_m:
                auto_id = f"auto_z{next_zone.zone_id}"
                cue_key = (frame.lap_number, auto_id)
                if cue_key not in self._fired_cues:
                    self._fired_cues.add(cue_key)
                    side_txt = (
                        "izquierda"
                        if next_zone.entry_lateral_norm < -0.25
                        else ("derecha" if next_zone.entry_lateral_norm > 0.25 else "centro")
                    )
                    self._active_corner_name = f"Curva {next_zone.zone_id}"
                    self._active_hud_cue = (
                        f"Frena en {next_dist:.0f}m · {next_zone.min_gear}ª · Entrada {side_txt}"
                    )
                    if side_txt in ("izquierda", "derecha"):
                        spoken_auto = (
                            f"Apegate a la {side_txt}, frena en {int(round(next_dist, -1))} metros, "
                            f"marcha {next_zone.min_gear}."
                        )
                    else:
                        spoken_auto = (
                            f"Frena en {int(round(next_dist, -1))} metros, "
                            f"marcha {next_zone.min_gear}."
                        )
                    self.voice.speak(spoken_auto, priority=2, cooldown_s=2.0)

        # 3) Evaluacion post-curva solo visual en HUD (sin voz retrospectiva)
        self._corner_samples.append(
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
        for z in self.braking_zones:
            eval_key = (frame.lap_number, z.zone_id)
            if eval_key in self._evaluated_zones:
                continue
            dist_past_end = self._forward_distance(z.end_dist_m, frame.lap_dist_m, track_len)
            if 55.0 <= dist_past_end <= 140.0:
                self._evaluated_zones.add(eval_key)
                c_name = self._matching_corner_name(z.start_dist_m, track_len) or f"Curva {z.zone_id}"
                fb = evaluate_corner_execution(z, list(self._corner_samples), corner_label=c_name)
                if fb is not None:
                    self._last_feedback_text = fb.summary_text
        return countdown_step

    def update(self, frame: TelemetryFrame | None) -> OverlaySnapshot:
        """Procesa un tick de telemetria y devuelve la instantanea para el HUD."""
        if frame is None or not frame.connected:
            zeros_h = np.zeros(self._HISTORY_POINTS, dtype=np.float32)
            zeros_l = np.zeros(self._LOOKAHEAD_POINTS, dtype=np.float32)
            return OverlaySnapshot(
                sim_name="LMU",
                connected=False,
                in_realtime=False,
                track_name="Esperando a Le Mans Ultimate...",
                vehicle_name="",
                speed_kmh=0.0,
                gear=0,
                lap_number=0,
                lap_dist_m=0.0,
                delta_best_s=0.0,
                reference_label=self.reference_lap.source_label if self.reference_lap else "Sin ref",
                reference_lap_time_s=self.reference_lap.lap_time_s if self.reference_lap else None,
                reference_locked=self.config.lock_reference,
                history_actual_brake=zeros_h,
                history_actual_throttle=zeros_h,
                history_ref_brake=zeros_h,
                history_ref_throttle=zeros_h,
                lookahead_ref_brake=zeros_l,
                lookahead_ref_throttle=zeros_l,
                lookahead_trail_mask=np.zeros(self._LOOKAHEAD_POINTS, dtype=bool),
                next_zone_dist_m=None,
                time_to_brake_s=None,
                target_gear=None,
                countdown_step=-1,
                in_trail_braking_zone=False,
                braking_phase="idle",
                corner_name="",
                hud_cue_text="Abre Le Mans Ultimate (Ventana sin bordes) o usa Demo Monza",
                last_corner_feedback_text="",
                actual_lateral_norm=0.0,
                ref_lateral_norm=0.0,
                target_lateral_hint=None,
            )

        self._auto_load_for_track(frame.track_name, frame.vehicle_name)
        new_pb = self.recorder.process_frame(frame)
        if new_pb is not None:
            self.load_reference_lap(new_pb)

        if frame.in_realtime and not frame.in_pits:
            self._history.append((frame.timestamp, frame.lap_dist_m, frame.brake, frame.throttle))

        # Construye historial de los ultimos history_seconds
        cutoff = frame.timestamp - self.config.history_seconds
        hist_samples = [item for item in self._history if item[0] >= cutoff]
        n_hist = self._HISTORY_POINTS
        if len(hist_samples) >= 2:
            ts_arr = np.array([h[0] for h in hist_samples], dtype=np.float64)
            d_arr = np.array([h[1] for h in hist_samples], dtype=np.float64)
            b_arr = np.array([h[2] for h in hist_samples], dtype=np.float64)
            t_arr = np.array([h[3] for h in hist_samples], dtype=np.float64)
            grid_ts = np.linspace(cutoff, frame.timestamp, n_hist)
            hist_act_brk = np.interp(grid_ts, ts_arr, b_arr).astype(np.float32)
            hist_act_thr = np.interp(grid_ts, ts_arr, t_arr).astype(np.float32)
            # Evita interpolar saltos sobre linea de meta
            hist_dists = np.interp(grid_ts, ts_arr, d_arr)
            if self.reference_lap is not None:
                idx = np.rint(hist_dists).astype(np.int32) % self.reference_lap.grid_len
                hist_ref_brk = self.reference_lap.brake[idx]
                hist_ref_thr = self.reference_lap.throttle[idx]
            else:
                hist_ref_brk = np.zeros(n_hist, dtype=np.float32)
                hist_ref_thr = np.zeros(n_hist, dtype=np.float32)
        else:
            hist_act_brk = np.zeros(n_hist, dtype=np.float32)
            hist_act_thr = np.zeros(n_hist, dtype=np.float32)
            hist_ref_brk = np.zeros(n_hist, dtype=np.float32)
            hist_ref_thr = np.zeros(n_hist, dtype=np.float32)

        # Lookahead y referencia en posicion actual
        if self.reference_lap is not None:
            look_brk, look_thr, _ = self.reference_lap.slice_ahead(
                frame.lap_dist_m,
                frame.speed_ms,
                self.config.lookahead_seconds,
                num_points=self._LOOKAHEAD_POINTS,
            )
            trail_mask = self._compute_trail_mask(look_brk)
            _, _, ref_brk_now, ref_gear_now, ref_lat_now = self.reference_lap.sample_at(frame.lap_dist_m)
        else:
            look_brk = np.zeros(self._LOOKAHEAD_POINTS, dtype=np.float32)
            look_thr = np.zeros(self._LOOKAHEAD_POINTS, dtype=np.float32)
            trail_mask = np.zeros(self._LOOKAHEAD_POINTS, dtype=bool)
            ref_brk_now = 0.0
            ref_gear_now = frame.gear
            ref_lat_now = 0.0

        track_len = max(1.0, frame.track_length_m)
        next_zone, next_dist = self._find_next_zone(frame.lap_dist_m, track_len)
        ttb = (
            next_dist / max(frame.speed_ms, 8.0)
            if next_dist is not None and frame.speed_ms > 2.0
            else None
        )
        countdown_step = self._process_cues_and_beeps(frame, next_zone, next_dist, ttb)

        in_trail = False
        phase = "idle"
        if next_zone is not None:
            if next_zone.trail_start_m <= frame.lap_dist_m <= next_zone.trail_end_m:
                in_trail = True
                phase = "trail"
            elif next_dist == 0.0 or ref_brk_now >= 0.25:
                phase = "brake"
            elif ttb is not None and ttb <= 2.5:
                phase = "approach"

        target_gear = next_zone.min_gear if next_zone is not None else ref_gear_now
        corner_name = self._active_corner_name or self._matching_corner_name(frame.lap_dist_m, track_len)

        return OverlaySnapshot(
            sim_name=frame.sim_name,
            connected=True,
            in_realtime=frame.in_realtime,
            track_name=frame.track_name or "Circuito",
            vehicle_name=frame.vehicle_name or "",
            speed_kmh=frame.speed_kmh,
            gear=frame.gear,
            lap_number=frame.lap_number,
            lap_dist_m=frame.lap_dist_m,
            delta_best_s=frame.delta_best_s,
            reference_label=self.reference_lap.source_label if self.reference_lap else "Sin referencia",
            reference_lap_time_s=self.reference_lap.lap_time_s if self.reference_lap else None,
            reference_locked=self.config.lock_reference,
            history_actual_brake=hist_act_brk,
            history_actual_throttle=hist_act_thr,
            history_ref_brake=hist_ref_brk,
            history_ref_throttle=hist_ref_thr,
            lookahead_ref_brake=look_brk,
            lookahead_ref_throttle=look_thr,
            lookahead_trail_mask=trail_mask,
            next_zone_dist_m=next_dist,
            time_to_brake_s=ttb,
            target_gear=target_gear,
            countdown_step=countdown_step,
            in_trail_braking_zone=in_trail,
            braking_phase=phase,
            corner_name=corner_name,
            hud_cue_text=self._active_hud_cue,
            last_corner_feedback_text=self._last_feedback_text,
            actual_lateral_norm=frame.lateral_norm,
            ref_lateral_norm=ref_lat_now,
            target_lateral_hint=self._active_target_lateral,
        )

    def close(self) -> None:
        self.voice.close()
