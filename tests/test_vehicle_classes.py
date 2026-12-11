"""Pruebas de clasificacion por clase, catalogo de pistas y carga automatica por clase."""

from __future__ import annotations

from pathlib import Path

from apex_coach.config import AppConfig
from apex_coach.engine.coach_engine import CoachEngine
from apex_coach.laps.vehicle_classes import classify_vehicle_class, scan_loaded_tracks
from apex_coach.telemetry.models import TelemetryFrame


class _SilentBeeper:
    def set_enabled(self, enabled: bool) -> None:
        pass

    def set_volume(self, volume: float) -> None:
        pass

    def play_step(self, step: int) -> bool:
        return True


class _SilentVoice:
    def set_enabled(self, enabled: bool) -> None:
        pass

    def set_volume(self, volume: float) -> None:
        pass

    def prewarm(self, phrases: list[str]) -> None:
        pass

    def speak(self, text: str, priority: int = 1, cooldown_s: float = 2.5) -> bool:
        return True

    def close(self) -> None:
        pass


def test_classify_vehicle_class_all_categories() -> None:
    assert classify_vehicle_class("BMW M4 LMGT3") == "GT3"
    assert classify_vehicle_class("Ferrari 296 LMGT3 Evo") == "GT3"
    assert classify_vehicle_class("Aston Martin Vantage AMR LMGT") == "GT3"
    assert classify_vehicle_class("Chevrolet Camaro ZL1") == "GT3"
    assert classify_vehicle_class("Oreca 07") == "LMP2"
    assert classify_vehicle_class("Ligier JS P325") == "LMP3"
    assert classify_vehicle_class("Duqueine D09 P3") == "LMP3"
    assert classify_vehicle_class("Ginetta G61-LT-P325 Evo") == "LMP3"
    assert classify_vehicle_class("Porsche 963") == "Hypercar"
    assert classify_vehicle_class("BMW M Hybrid V8") == "Hypercar"
    assert classify_vehicle_class("Aston Martin Valkyrie LMH") == "Hypercar"
    assert classify_vehicle_class("Cadillac V-Series.R") == "Hypercar"
    assert classify_vehicle_class("Lamborghini SC63") == "Hypercar"


def test_scan_loaded_tracks_discovers_captured_tracks() -> None:
    entries = scan_loaded_tracks()
    assert len(entries) >= 7
    monza = next((e for e in entries if "monza" in e.track_slug), None)
    assert monza is not None
    assert "GT3" in monza.classes
    assert "LMP2" in monza.classes
    assert "LMP3" in monza.classes
    assert monza.has_guide is True


def test_coach_engine_loads_reference_by_car_class_not_model() -> None:
    cfg = AppConfig(enable_beeps=False, enable_voice=False)
    engine = CoachEngine(config=cfg, beeper=_SilentBeeper(), voice_coach=_SilentVoice())  # type: ignore[arg-type]

    # En Monza no hay captura directa del BMW M4 LMGT3, pero SI hay referencias GT3:
    # debe cargar la mejor referencia de clase GT3, nunca LMP2/Oreca aunque sea mas rapido.
    frame = TelemetryFrame(
        timestamp=1.0,
        sim_name="LMU",
        connected=True,
        in_realtime=True,
        track_name="Autodromo Nazionale Monza",
        vehicle_name="BMW M4 LMGT3",
        track_length_m=5780.64,
        lap_number=1,
        lap_dist_m=400.0,
        lap_time_s=5.0,
        lap_invalidated=False,
        in_pits=False,
        speed_ms=65.0,
        speed_kmh=234.0,
        gear=5,
        rpm=7000.0,
        max_rpm=8500.0,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        clutch=0.0,
        abs_active=False,
        tc_active=False,
        wheel_lock_front=False,
        path_lateral_m=-4.0,
        track_edge_m=6.0,
        lateral_norm=-0.65,
        delta_best_s=0.0,
    )
    snap = engine.update(frame)
    assert engine.reference_lap is not None
    assert classify_vehicle_class(engine.reference_lap.vehicle_name) == "GT3"
    assert snap.reference_label == "IA LMU · GT3"
    assert engine.reference_lap.lap_time_s > 108.0  # No es Oreca 07 (97.87s)

    # Cambiar manualmente a clase LMP2 carga Oreca 07 (~97.87s)
    engine.set_preferred_class("LMP2")
    snap2 = engine.update(frame)
    assert snap2.reference_label == "IA LMU · LMP2"
    assert engine.reference_lap is not None
    assert classify_vehicle_class(engine.reference_lap.vehicle_name) == "LMP2"
    engine.close()
