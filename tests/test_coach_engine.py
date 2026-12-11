"""Pruebas del motor de coaching: beeps, cues por voz y buffers adelantados."""

from __future__ import annotations

from pathlib import Path

from apex_coach.config import AppConfig
from apex_coach.engine.coach_engine import CoachEngine
from apex_coach.laps.lap_data import ReferenceLap
from apex_coach.telemetry.models import TelemetryFrame


class _FakeBeeper:
    def __init__(self) -> None:
        self.steps: list[int] = []

    def set_enabled(self, enabled: bool) -> None:
        pass

    def set_volume(self, volume: float) -> None:
        pass

    def play_step(self, step: int) -> bool:
        self.steps.append(step)
        return True


class _FakeVoice:
    def __init__(self) -> None:
        self.phrases: list[str] = []

    def set_enabled(self, enabled: bool) -> None:
        pass

    def set_volume(self, volume: float) -> None:
        pass

    def prewarm(self, phrases: list[str]) -> None:
        pass

    def speak(self, text: str, priority: int = 1, cooldown_s: float = 2.5) -> bool:
        self.phrases.append(text)
        return True

    def close(self) -> None:
        pass


def _make_frame(dist_m: float, speed_ms: float = 70.0, lap: int = 1, ts: float = 0.0) -> TelemetryFrame:
    return TelemetryFrame(
        timestamp=ts,
        sim_name="DEMO",
        connected=True,
        in_realtime=True,
        track_name="Autodromo Nazionale Monza",
        vehicle_name="Demo GT3",
        track_length_m=5780.64,
        lap_number=lap,
        lap_dist_m=dist_m,
        lap_time_s=ts,
        lap_invalidated=False,
        in_pits=False,
        speed_ms=speed_ms,
        speed_kmh=speed_ms * 3.6,
        gear=6,
        rpm=7500.0,
        max_rpm=8500.0,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        clutch=0.0,
        abs_active=False,
        tc_active=False,
        wheel_lock_front=False,
        path_lateral_m=-4.5,
        track_edge_m=6.0,
        lateral_norm=-0.75,
        delta_best_s=0.0,
    )


def test_coach_engine_fires_beeps_and_voice_cues_once_per_lap() -> None:
    cfg = AppConfig(enable_beeps=True, enable_voice=True)
    beeper = _FakeBeeper()
    voice = _FakeVoice()
    engine = CoachEngine(config=cfg, beeper=beeper, voice_coach=voice)  # type: ignore[arg-type]

    ref = ReferenceLap.load(Path("data/reference_laps/monza_demo_gt3.json"))
    engine.load_reference_lap(ref)

    # Acercamiento desde 580m hasta 775m hacia Rettifilo (~766m) a 70 m/s
    t = 0.0
    snap = None
    for d in range(580, 776, 4):
        snap = engine.update(_make_frame(float(d), speed_ms=70.0, lap=1, ts=t))
        t += 4.0 / 70.0

    assert snap is not None
    assert len(snap.lookahead_ref_brake) == 80
    assert len(snap.history_actual_brake) == 90
    # Debe disparar los 4 pasos de beep (0, 1, 2, 3) exactamente una vez cada uno
    assert sorted(beeper.steps) == [0, 1, 2, 3]
    # Debe haber disparado las indicaciones de voz de Rettifilo
    assert len(voice.phrases) >= 1
    assert any("150" in p or "izquierda" in p.lower() for p in voice.phrases)

    # Verifica coincidencia circular de nombre de curva (797m esta despues de 766m -> sigue siendo Rettifilo)
    assert engine._matching_corner_name(797.0, 5780.64) == "Variante del Rettifilo (T1-T2)"
    engine.close()


def test_coach_engine_speaks_only_forward_cues_no_spoken_post_corner_feedback() -> None:
    cfg = AppConfig(enable_beeps=False, enable_voice=True)
    beeper = _FakeBeeper()
    voice = _FakeVoice()
    engine = CoachEngine(config=cfg, beeper=beeper, voice_coach=voice)  # type: ignore[arg-type]

    ref = ReferenceLap.load(Path("data/reference_laps/monza_demo_gt3.json"))
    engine.load_reference_lap(ref)

    # Desactiva guia para probar tambien el fallback automatico, pasando zona 1 frenando tarde y soltando brusco
    engine.track_guide = None
    engine._loaded_track_key = "autodromo nazionale monza|GT3"

    t = 0.0
    snap = None
    for d in range(740, 1020, 4):
        f = _make_frame(float(d), speed_ms=55.0, lap=1, ts=t)
        if 790 <= d < 810:
            f.brake = 0.90
            f.throttle = 0.0
        else:
            f.brake = 0.0
            f.throttle = 1.0
        snap = engine.update(f)
        t += 4.0 / 55.0

    assert snap is not None
    # El HUD si registra el diagnostico visual, pero la voz NO debe hablar en pasado ("soltaste", "en ")
    assert snap.last_corner_feedback_text
    assert all("soltaste" not in p.lower() for p in voice.phrases)
    assert all(not p.lower().startswith("en ") for p in voice.phrases)
    assert any("apegate" in p.lower() or "frena" in p.lower() for p in voice.phrases)
    engine.close()
