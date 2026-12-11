"""Deteccion de zonas de frenada, trail braking y evaluacion por curva."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lap_data import LapSample, ReferenceLap


@dataclass(frozen=True, slots=True)
class BrakingZone:
    """Zona de frenada extraida de una vuelta de referencia."""

    zone_id: int
    start_dist_m: float
    peak_dist_m: float
    end_dist_m: float
    peak_brake: float
    entry_speed_kmh: float
    min_speed_kmh: float
    min_gear: int
    trail_start_m: float
    trail_end_m: float
    entry_lateral_norm: float
    exit_lateral_norm: float


@dataclass(frozen=True, slots=True)
class CornerFeedback:
    """Diagnostico de ejecucion del piloto respecto a una zona de referencia."""

    zone_id: int
    delta_brake_m: float  # >0 = freno tarde, <0 = freno temprano
    peak_brake_diff: float
    abrupt_release: bool
    exit_lateral_diff: float
    summary_text: str


def detect_braking_zones(
    ref_lap: ReferenceLap,
    min_peak_brake: float = 0.25,
    min_length_m: int = 25,
    merge_gap_m: int = 18,
) -> list[BrakingZone]:
    """Escanea la curva de freno de 1 m y detecta todas las zonas de frenada."""
    brake = ref_lap.brake
    n = len(brake)
    if n < 50:
        return []

    active = brake >= 0.08
    raw_spans: list[tuple[int, int]] = []
    in_span = False
    span_start = 0

    for i in range(n):
        if active[i] and not in_span:
            in_span = True
            span_start = i
        elif not active[i] and in_span:
            in_span = False
            raw_spans.append((span_start, i - 1))
    if in_span:
        raw_spans.append((span_start, n - 1))

    if not raw_spans:
        return []

    # Une micro-cortes cercanos en la misma frenada
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        prev_s, prev_e = merged[-1]
        if s - prev_e <= merge_gap_m:
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    zones: list[BrakingZone] = []
    zone_idx = 1
    for s, e in merged:
        length = e - s + 1
        seg_brake = brake[s : e + 1]
        peak_val = float(np.max(seg_brake))
        if peak_val < min_peak_brake or length < min_length_m:
            continue
        # Descarta zonas corruptas/interpoladas anormalmente largas (ninguna frenada real supera ~650 m)
        if length > max(650.0, ref_lap.track_length_m * 0.25):
            continue

        peak_rel = int(np.argmax(seg_brake))
        peak_m = s + peak_rel

        # Ventana de trail braking: despues del pico cuando cae entre 70% del pico y 8%
        trail_start = float(peak_m)
        trail_end = float(e)
        threshold_high = peak_val * 0.70
        found_trail_start = False
        for k in range(peak_m, e + 1):
            if not found_trail_start and brake[k] <= threshold_high:
                trail_start = float(k)
                found_trail_start = True
            if brake[k] < 0.08:
                trail_end = float(k)
                break
        if trail_end <= trail_start:
            trail_start = float(min(e, peak_m + max(1, (e - peak_m) // 3)))
            trail_end = float(e)

        entry_speed_kmh = float(ref_lap.speed_ms[s] * 3.6)
        post_end = min(n, e + 45)
        spd_win = ref_lap.speed_ms[s:post_end]
        min_idx = s + int(np.argmin(spd_win))
        min_speed_kmh = float(spd_win[min_idx - s] * 3.6)
        gear_w0 = max(s, min_idx - 12)
        gear_w1 = min(n, min_idx + 13)
        gears_win = ref_lap.gear[gear_w0:gear_w1]
        pos_gears = gears_win[gears_win > 0]
        if len(pos_gears) > 0:
            min_gear = int(round(float(np.median(pos_gears))))
        else:
            fallback_win = ref_lap.gear[s:post_end]
            fb_pos = fallback_win[fallback_win > 0]
            min_gear = int(np.min(fb_pos)) if len(fb_pos) > 0 else int(np.min(fallback_win))
        exit_idx = min(n - 1, e + 65)

        zones.append(
            BrakingZone(
                zone_id=zone_idx,
                start_dist_m=float(s),
                peak_dist_m=float(peak_m),
                end_dist_m=float(e),
                peak_brake=peak_val,
                entry_speed_kmh=entry_speed_kmh,
                min_speed_kmh=min_speed_kmh,
                min_gear=min_gear,
                trail_start_m=trail_start,
                trail_end_m=trail_end,
                entry_lateral_norm=float(ref_lap.lateral_norm[s]),
                exit_lateral_norm=float(ref_lap.lateral_norm[exit_idx]),
            )
        )
        zone_idx += 1

    return zones


def evaluate_corner_execution(
    zone: BrakingZone,
    actual_samples: list[LapSample],
    corner_label: str | None = None,
) -> CornerFeedback | None:
    """Compara las muestras recientes del piloto contra una zona de frenada."""
    label = corner_label or f"Curva {zone.zone_id}"
    window_start = zone.start_dist_m - 60.0
    window_end = zone.end_dist_m + 70.0
    relevant = [s for s in actual_samples if window_start <= s.lap_dist_m <= window_end]
    if len(relevant) < 8:
        return None
    speeds = [s.speed_ms for s in relevant]
    if min(speeds) < 5.0 or max(speeds) < 15.0:
        return None

    relevant.sort(key=lambda s: s.lap_dist_m)
    actual_brake_samples = [s for s in relevant if s.brake >= 0.12]
    if not actual_brake_samples:
        return None

    actual_start_m = actual_brake_samples[0].lap_dist_m
    delta_brake_m = actual_start_m - zone.start_dist_m
    if abs(delta_brake_m) > 250.0:
        return None
    actual_peak = max(s.brake for s in relevant)
    peak_diff = actual_peak - zone.peak_brake

    # Detecta suelta brusca: mide desde el final de la meseta de frenada maxima hasta <0.08
    peak_sample = max(relevant, key=lambda s: s.brake)
    high_samples = [s for s in relevant if s.brake >= peak_sample.brake * 0.85]
    release_start = high_samples[-1] if high_samples else peak_sample
    post_peak = [s for s in relevant if s.lap_dist_m >= release_start.lap_dist_m]
    abrupt_release = False
    if peak_sample.brake >= 0.50 and len(post_peak) >= 2:
        for s in post_peak:
            if s.brake < 0.08:
                drop_dist = s.lap_dist_m - release_start.lap_dist_m
                ref_trail_len = max(12.0, zone.trail_end_m - zone.peak_dist_m)
                if drop_dist < min(20.0, ref_trail_len * 0.42):
                    abrupt_release = True
                break

    exit_samples = [s for s in relevant if s.lap_dist_m >= zone.end_dist_m + 20.0]
    exit_lat_diff = (
        float(np.mean([s.lateral_norm for s in exit_samples])) - zone.exit_lateral_norm
        if exit_samples
        else 0.0
    )

    parts: list[str] = []
    if delta_brake_m >= 10.0:
        parts.append(f"+{delta_brake_m:.0f}m tarde en {label}")
    elif delta_brake_m <= -10.0:
        parts.append(f"{abs(delta_brake_m):.0f}m temprano en {label}")
    else:
        parts.append(f"Buen punto en {label}")

    if abrupt_release:
        parts.append("soltaste el freno de golpe; manten trail braking")
    elif peak_diff < -0.18:
        parts.append("falta presion inicial de freno")
    elif abs(exit_lat_diff) > 0.45:
        side = "izquierda" if zone.exit_lateral_norm < -0.2 else "derecha"
        parts.append(f"aprovecha mas la salida hacia la {side}")

    return CornerFeedback(
        zone_id=zone.zone_id,
        delta_brake_m=delta_brake_m,
        peak_brake_diff=peak_diff,
        abrupt_release=abrupt_release,
        exit_lateral_diff=exit_lat_diff,
        summary_text=" — ".join(parts),
    )
