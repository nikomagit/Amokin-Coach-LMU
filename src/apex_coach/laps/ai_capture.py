"""Capturador headless en paralelo de vueltas ideales de la IA de Le Mans Ultimate."""

from __future__ import annotations

import time
from pathlib import Path

from ..config import COMMUNITY_LAPS_DIR
from ..telemetry.lmu_provider import LMUProvider
from .analyzer import detect_braking_zones
from .lap_data import ReferenceLap, slugify_name
from .rival_recorder import SessionRivalRecorder


def capture_ai_session(
    timeout_s: float = 360.0,
    grace_after_all_s: float = 12.0,
    output_dir: Path = COMMUNITY_LAPS_DIR,
) -> list[tuple[str, str, float, int, Path]]:
    """Graba en paralelo las vueltas limpias de todos los autos IA (y jugador) en LMU."""
    output_dir.mkdir(parents=True, exist_ok=True)
    provider = LMUProvider()
    recorder = SessionRivalRecorder(output_dir=output_dir)

    wall_start_t = time.monotonic()
    active_start_t: float | None = None
    last_progress_t = wall_start_t - 12.0
    all_done_at: float | None = None

    track_name = ""
    all_models: set[str] = set()
    on_track_models: set[str] = set()
    captured_this_run: dict[str, tuple[float, int, Path]] = {}
    max_lap = 0

    print(
        f"Iniciando captura IA de LMU (timeout={timeout_s:.0f}s, salida={output_dir})...",
        flush=True,
    )

    try:
        while (time.monotonic() - wall_start_t) < (timeout_s + 180.0):
            now = time.monotonic()
            if active_start_t is not None and (now - active_start_t) >= timeout_s:
                break

            player_frame = provider.read()
            if player_frame is None or not player_frame.connected:
                time.sleep(0.5)
                continue

            if not player_frame.in_realtime:
                if (now - last_progress_t) >= 15.0:
                    last_progress_t = now
                    print(
                        f"[PROGRESS] esperando pista en tiempo real (inRT=False) | "
                        f"pista={player_frame.track_name or '-'}",
                        flush=True,
                    )
                time.sleep(0.25)
                continue

            if player_frame.track_name and player_frame.track_length_m >= 100.0:
                if player_frame.track_name != track_name:
                    track_name = player_frame.track_name
                    active_start_t = now
                    all_models.clear()
                    on_track_models.clear()
                    captured_this_run.clear()
                    max_lap = 0
                    all_done_at = None
                    recorder = SessionRivalRecorder(output_dir=output_dir)
                    print(
                        f"[TRACK] Cambiado a: {track_name} ({player_frame.track_length_m:.1f} m)",
                        flush=True,
                    )

            vehicles = [
                item
                for item in provider.read_all_vehicles(include_player=True)
                if not track_name or item[1].track_name == track_name
            ]
            for _slot_id, vf in vehicles:
                if vf.vehicle_name:
                    all_models.add(vf.vehicle_name)
                    if not vf.in_pits and vf.speed_kmh > 30.0:
                        on_track_models.add(vf.vehicle_name)
                if vf.lap_number > max_lap:
                    max_lap = vf.lap_number

            saved_laps = recorder.process_vehicles_all(vehicles)
            for ref in saved_laps:
                zones = detect_braking_zones(ref)
                out_path = (
                    output_dir
                    / f"{slugify_name(ref.track_name)}__{slugify_name(ref.vehicle_name)}__session_fast.json"
                )
                captured_this_run[ref.vehicle_name] = (ref.lap_time_s, len(zones), out_path)
                print(
                    f"[CAPTURED] {ref.vehicle_name} | {ref.lap_time_s:.2f}s | zones={len(zones)} | {out_path.name}",
                    flush=True,
                )

            elapsed = now - (active_start_t or wall_start_t)
            if now - last_progress_t >= 15.0:
                last_progress_t = now
                target_count = len(on_track_models) or len(all_models)
                print(
                    f"[PROGRESS] t={elapsed:.0f}s | pista={track_name or '-'} | "
                    f"modelos={len(captured_this_run)}/{target_count} (tot={len(all_models)}) | "
                    f"max_lap={max_lap}",
                    flush=True,
                )

            if (
                on_track_models
                and on_track_models.issubset(captured_this_run.keys())
                and (elapsed >= 90.0 or (all_models and all_models.issubset(captured_this_run.keys())))
            ):
                if all_done_at is None:
                    all_done_at = now
                elif (now - all_done_at) >= grace_after_all_s:
                    print(
                        f"Todos los modelos en pista capturados ({len(captured_this_run)}). Finalizando tras gracia de {grace_after_all_s:.0f}s.",
                        flush=True,
                    )
                    break
            else:
                all_done_at = None

            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Captura interrumpida por usuario.", flush=True)
    finally:
        provider.close()

    results: list[tuple[str, str, float, int, Path]] = []
    if track_name:
        prefix = f"{slugify_name(track_name)}__"
        for p in sorted(output_dir.glob(f"{prefix}*__session_fast.json")):
            try:
                ref = ReferenceLap.load(p)
                zones = detect_braking_zones(ref)
                results.append((ref.track_name, ref.vehicle_name, ref.lap_time_s, len(zones), p))
            except (OSError, KeyError, ValueError):
                continue
    else:
        for veh, (lt, zc, p) in sorted(captured_this_run.items()):
            results.append((track_name or "-", veh, lt, zc, p))

    results.sort(key=lambda r: r[2])
    print(f"=== RESUMEN CAPTURA ({track_name or '-'}) : {len(results)} modelos ===", flush=True)
    for t_name, v_name, lt, zc, p in results:
        print(f"  - {v_name} | {lt:.2f}s | zonas={zc} | {p.name}", flush=True)

    return results
