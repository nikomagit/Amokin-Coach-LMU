"""Punto de entrada CLI y grafico para Apex Coach."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from apex_coach.audio.beeps import BrakingBeeper
from apex_coach.audio.voice_coach import VoiceCoach
from apex_coach.config import DEFAULT_CONFIG_PATH, AppConfig
from apex_coach.engine.coach_engine import CoachEngine
from apex_coach.guides.gemini_generator import generate_track_guide_with_gemini
from apex_coach.laps.ai_capture import capture_ai_session
from apex_coach.laps.importers import import_reference_lap
from apex_coach.laps.lapvault_sync import sync_lapvault
from apex_coach.telemetry.lmu_provider import LMUProvider


def _check_lmu() -> int:
    provider = LMUProvider()
    if not provider.connect():
        print("LMU no detectado (bloque de memoria compartida 'LMU_Data' no activo).")
        print("Abre Le Mans Ultimate e ingresa a una sesion en pista para probar la telemetria en vivo.")
        return 0

    frame = provider.read()
    provider.close()
    if frame is None:
        print("LMU conectado pero aun sin datos de telemetria validos.")
        return 0

    print(
        f"LMU OK | Pista: {frame.track_name or '-'} | Auto: {frame.vehicle_name or '-'} | "
        f"En pista: {frame.in_realtime} | Vel: {frame.speed_kmh:.1f} km/h | "
        f"Freno: {frame.brake:.2f} | Dist: {frame.lap_dist_m:.1f} m"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apex Coach para Le Mans Ultimate")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--demo", action="store_true", help="Iniciar en modo Demo Monza")
    mode_group.add_argument("--lmu", action="store_true", help="Iniciar conectado a Le Mans Ultimate")
    parser.add_argument("--check-lmu", action="store_true", help="Verificar conexion con LMU Shared Memory")
    parser.add_argument("--import-lap", type=Path, help="Importar vuelta rapida (.duckdb, .ld, .zip, .csv, .json)")
    parser.add_argument("--sync-lapvault", action="store_true", help="Descargar vueltas comunitarias desde LapVault")
    parser.add_argument("--generate-guide", type=str, help="Generar guia de circuito con Gemini API")
    parser.add_argument("--capture-ai", action="store_true", help="Capturar en paralelo vueltas de la IA desde LMU")
    parser.add_argument("--capture-timeout", type=float, default=360.0, help="Tiempo maximo en segundos para --capture-ai")
    parser.add_argument("--log-file", type=Path, help="Guardar log de monitoreo en vivo")
    parser.add_argument("--no-audio", action="store_true", help="Desactivar beeps y voz")

    args = parser.parse_args(argv)

    if args.check_lmu:
        return _check_lmu()

    if args.sync_lapvault:
        res = sync_lapvault()
        print(
            f"LapVault OK | Descargadas: {res.downloaded} | Ya existentes: {res.skipped} | "
            f"Fallidas: {res.failed} | Circuitos: {', '.join(res.circuits_covered)}"
        )
        for err in res.errors:
            print("  ERROR:", err)
        return 0 if res.failed == 0 else 1

    if args.generate_guide:
        guide, out_path = generate_track_guide_with_gemini(args.generate_guide)
        print(f"Guia generada: {out_path} ({len(guide.cues)} cues)")
        return 0

    if args.capture_ai:
        capture_ai_session(timeout_s=args.capture_timeout)
        return 0

    from PySide6.QtWidgets import QApplication

    config = AppConfig.load(DEFAULT_CONFIG_PATH)
    if args.no_audio:
        config.enable_beeps = False
        config.enable_voice = False

    app = QApplication(sys.argv)
    beeper = BrakingBeeper(enabled=config.enable_beeps, volume=config.beep_volume)
    voice = VoiceCoach(
        enabled=config.enable_voice,
        volume=config.voice_volume,
        voice_name=config.voice_name,
    )
    engine = CoachEngine(config=config, beeper=beeper, voice_coach=voice)

    if args.import_lap:
        ref = import_reference_lap(args.import_lap)
        engine.load_reference_lap(ref, lock_reference=True)
        config.reference_lap_path = str(args.import_lap.resolve())
    elif config.reference_lap_path and Path(config.reference_lap_path).exists():
        try:
            ref = import_reference_lap(Path(config.reference_lap_path))
            engine.load_reference_lap(ref, lock_reference=config.lock_reference)
        except Exception:
            pass

    overlay = None
    from apex_coach.ui.control_panel import ControlPanelWindow
    from apex_coach.ui.overlay import ApexOverlayWindow

    overlay = ApexOverlayWindow(
        config=config,
        on_position_changed=lambda _x, _y: config.save(DEFAULT_CONFIG_PATH),
    )
    initial_mode = "demo" if args.demo else "lmu"
    panel = ControlPanelWindow(
        config=config,
        engine=engine,
        overlay=overlay,
        initial_mode=initial_mode,
        log_file=args.log_file,
    )
    panel.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
