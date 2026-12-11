"""Pruebas de ReferenceLap, deteccion de zonas de frenada, comparacion y LapRecorder."""

from __future__ import annotations

from pathlib import Path

from apex_coach.laps.analyzer import detect_braking_zones, evaluate_corner_execution
from apex_coach.laps.lap_data import LapSample, ReferenceLap
from apex_coach.laps.recorder import LapRecorder
from apex_coach.laps.rival_recorder import SessionRivalRecorder
from apex_coach.telemetry.mock_provider import MONZA_TRACK_LENGTH_M, evaluate_monza_profile
from apex_coach.telemetry.models import TelemetryFrame


def test_reference_lap_slice_wraparound_and_monza_zones() -> None:
    ref = ReferenceLap.load(Path("data/reference_laps/monza_demo_gt3.json"))
    assert ref.grid_len == 5781

    # Wrap-around sobre meta (5700m -> cruza 5781 -> 0+)
    look_brk, look_thr, dists = ref.slice_ahead(
        current_dist_m=5700.0,
        current_speed_ms=70.0,
        lookahead_seconds=2.5,
        num_points=50,
    )
    assert len(look_brk) == 50
    assert len(look_thr) == 50
    assert dists[0] > 5690.0
    assert dists[-1] < 200.0  # cruzo la meta

    zones = detect_braking_zones(ref)
    # Monza demo tiene 6 zonas fuertes (Rettifilo, Roggia, Lesmo 1, Lesmo 2, Ascari, Parabolica)
    assert len(zones) == 6
    assert 745.0 <= zones[0].start_dist_m <= 785.0
    assert zones[0].min_gear == 1
    assert zones[0].trail_end_m > zones[0].trail_start_m


def test_evaluate_corner_late_braking_and_abrupt_release() -> None:
    ref = ReferenceLap.load(Path("data/reference_laps/monza_demo_gt3.json"))
    zones = detect_braking_zones(ref)
    z0 = zones[0]

    # Simula piloto frenando 20m tarde y soltando el freno de golpe
    samples: list[LapSample] = []
    for d in range(int(z0.start_dist_m - 40), int(z0.end_dist_m + 60), 2):
        if d < z0.start_dist_m + 20:
            brk = 0.0
        elif d < z0.start_dist_m + 36:
            brk = 0.90
        elif d < z0.start_dist_m + 44:
            brk = 0.40
        else:
            brk = 0.0
        samples.append(
            LapSample(
                lap_dist_m=float(d),
                speed_ms=45.0,
                throttle=0.0 if brk > 0 else 0.7,
                brake=brk,
                steering=0.2,
                gear=2,
                lateral_norm=0.0,
                lap_time_s=float(d) / 45.0,
            )
        )

    fb = evaluate_corner_execution(z0, samples, corner_label="Rettifilo")
    assert fb is not None
    assert fb.delta_brake_m >= 15.0
    assert fb.abrupt_release is True
    assert "tarde" in fb.summary_text.lower()
    assert "trail braking" in fb.summary_text.lower()


def test_lap_recorder_respects_lock_reference(tmp_path: Path) -> None:
    recorder = LapRecorder(output_dir=tmp_path, lock_reference=True)

    # Alimenta vuelta 1 completa + cruce a vuelta 2
    for i in range(120):
        dist = (i / 119.0) * 5700.0
        frame = TelemetryFrame(
            timestamp=float(i) * 0.9,
            sim_name="LMU",
            connected=True,
            in_realtime=True,
            track_name="Autodromo Nazionale Monza",
            vehicle_name="GT3 Test",
            track_length_m=5793.0,
            lap_number=1,
            lap_dist_m=dist,
            lap_time_s=float(i) * 0.9,
            lap_invalidated=False,
            in_pits=False,
            speed_ms=60.0,
            speed_kmh=216.0,
            gear=5,
            rpm=6500.0,
            max_rpm=8500.0,
            throttle=1.0,
            brake=0.0,
            steering=0.0,
            clutch=0.0,
            abs_active=False,
            tc_active=False,
            wheel_lock_front=False,
            path_lateral_m=0.0,
            track_edge_m=6.0,
            lateral_norm=0.0,
            delta_best_s=0.0,
        )
        assert recorder.process_frame(frame) is None

    # Cruce de meta en vuelta 2 con referencia bloqueada: NO debe sobrescribir
    cross_frame = TelemetryFrame(
        timestamp=110.0,
        sim_name="LMU",
        connected=True,
        in_realtime=True,
        track_name="Autodromo Nazionale Monza",
        vehicle_name="GT3 Test",
        track_length_m=5793.0,
        lap_number=2,
        lap_dist_m=15.0,
        lap_time_s=0.2,
        lap_invalidated=False,
        in_pits=False,
        speed_ms=60.0,
        speed_kmh=216.0,
        gear=5,
        rpm=6500.0,
        max_rpm=8500.0,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        clutch=0.0,
        abs_active=False,
        tc_active=False,
        wheel_lock_front=False,
        path_lateral_m=0.0,
        track_edge_m=6.0,
        lateral_norm=0.0,
        delta_best_s=0.0,
    )
    assert recorder.process_frame(cross_frame) is None
    assert list(tmp_path.glob("*.json")) == []

    # Desbloquea y verifica que en el siguiente cruce si guarde PB
    recorder.lock_reference = False
    for i in range(120):
        dist = 20.0 + (i / 119.0) * 5700.0
        f = TelemetryFrame(
            timestamp=111.0 + float(i) * 0.9,
            sim_name="LMU",
            connected=True,
            in_realtime=True,
            track_name="Autodromo Nazionale Monza",
            vehicle_name="GT3 Test",
            track_length_m=5793.0,
            lap_number=2,
            lap_dist_m=dist,
            lap_time_s=float(i) * 0.9 + 0.5,
            lap_invalidated=False,
            in_pits=False,
            speed_ms=60.0,
            speed_kmh=216.0,
            gear=5,
            rpm=6500.0,
            max_rpm=8500.0,
            throttle=1.0,
            brake=0.0,
            steering=0.0,
            clutch=0.0,
            abs_active=False,
            tc_active=False,
            wheel_lock_front=False,
            path_lateral_m=0.0,
            track_edge_m=6.0,
            lateral_norm=0.0,
            delta_best_s=0.0,
        )
        recorder.process_frame(f)

    cross_3 = TelemetryFrame(
        timestamp=220.0,
        sim_name="LMU",
        connected=True,
        in_realtime=True,
        track_name="Autodromo Nazionale Monza",
        vehicle_name="GT3 Test",
        track_length_m=5793.0,
        lap_number=3,
        lap_dist_m=10.0,
        lap_time_s=0.1,
        lap_invalidated=False,
        in_pits=False,
        speed_ms=60.0,
        speed_kmh=216.0,
        gear=5,
        rpm=6500.0,
        max_rpm=8500.0,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        clutch=0.0,
        abs_active=False,
        tc_active=False,
        wheel_lock_front=False,
        path_lateral_m=0.0,
        track_edge_m=6.0,
        lateral_norm=0.0,
        delta_best_s=0.0,
    )
    saved_ref = recorder.process_frame(cross_3)
    assert saved_ref is not None
    assert saved_ref.source_label == "PB"
    assert len(list(tmp_path.glob("*_best.json"))) == 1


def test_lap_recorder_rejects_pit_out_lap_and_stopped_corner(tmp_path: Path) -> None:
    recorder = LapRecorder(output_dir=tmp_path, lock_reference=False)

    # Vuelta que sale de boxes (in_pits=True al inicio, luego cubre 338m -> 5700m)
    pit_frame = TelemetryFrame(
        timestamp=0.0,
        sim_name="LMU",
        connected=True,
        in_realtime=True,
        track_name="Autodromo Nazionale Monza",
        vehicle_name="BMW M4 LMGT3",
        track_length_m=MONZA_TRACK_LENGTH_M,
        lap_number=0,
        lap_dist_m=150.0,
        lap_time_s=5.0,
        lap_invalidated=False,
        in_pits=True,
        speed_ms=16.5,
        speed_kmh=59.4,
        gear=1,
        rpm=4500.0,
        max_rpm=7500.0,
        throttle=0.5,
        brake=0.0,
        steering=0.0,
        clutch=0.0,
        abs_active=False,
        tc_active=False,
        wheel_lock_front=False,
        path_lateral_m=0.0,
        track_edge_m=6.0,
        lateral_norm=0.0,
        delta_best_s=0.0,
    )
    assert recorder.process_frame(pit_frame) is None

    for i in range(80):
        dist = 340.0 + (i / 79.0) * (MONZA_TRACK_LENGTH_M - 350.0)
        f = TelemetryFrame(
            timestamp=10.0 + float(i),
            sim_name="LMU",
            connected=True,
            in_realtime=True,
            track_name="Autodromo Nazionale Monza",
            vehicle_name="BMW M4 LMGT3",
            track_length_m=MONZA_TRACK_LENGTH_M,
            lap_number=0,
            lap_dist_m=dist,
            lap_time_s=10.0 + float(i),
            lap_invalidated=False,
            in_pits=False,
            speed_ms=55.0,
            speed_kmh=198.0,
            gear=5,
            rpm=6500.0,
            max_rpm=7500.0,
            throttle=1.0,
            brake=0.0,
            steering=0.0,
            clutch=0.0,
            abs_active=False,
            tc_active=False,
            wheel_lock_front=False,
            path_lateral_m=0.0,
            track_edge_m=6.0,
            lateral_norm=0.0,
            delta_best_s=0.0,
        )
        assert recorder.process_frame(f) is None

    cross_1 = TelemetryFrame(
        timestamp=95.0,
        sim_name="LMU",
        connected=True,
        in_realtime=True,
        track_name="Autodromo Nazionale Monza",
        vehicle_name="BMW M4 LMGT3",
        track_length_m=MONZA_TRACK_LENGTH_M,
        lap_number=1,
        lap_dist_m=15.0,
        lap_time_s=0.2,
        lap_invalidated=False,
        in_pits=False,
        speed_ms=65.0,
        speed_kmh=234.0,
        gear=5,
        rpm=7000.0,
        max_rpm=7500.0,
        throttle=1.0,
        brake=0.0,
        steering=0.0,
        clutch=0.0,
        abs_active=False,
        tc_active=False,
        wheel_lock_front=False,
        path_lateral_m=0.0,
        track_edge_m=6.0,
        lateral_norm=0.0,
        delta_best_s=0.0,
    )
    assert recorder.process_frame(cross_1) is None
    assert list(tmp_path.glob("*.json")) == []

    # Evaluacion con auto detenido en pista (< 5 m/s) debe devolver None
    ref = ReferenceLap.load(Path("data/reference_laps/monza_demo_gt3.json"))
    z0 = detect_braking_zones(ref)[0]
    stopped = [
        LapSample(
            lap_dist_m=float(d),
            speed_ms=0.5,
            throttle=0.0,
            brake=1.0,
            steering=0.0,
            gear=0,
            lateral_norm=0.0,
            lap_time_s=1.0,
        )
        for d in range(int(z0.start_dist_m), int(z0.start_dist_m) + 30, 2)
    ]
    assert evaluate_corner_execution(z0, stopped) is None


def test_session_rival_recorder_captures_fast_lap(tmp_path: Path) -> None:
    rival_rec = SessionRivalRecorder(output_dir=tmp_path)
    t = 0.0
    for lap_num in (1, 2):
        for step in range(120):
            dist = (step / 119.0) * (MONZA_TRACK_LENGTH_M - 10.0)
            spd, thr, brk, st, gear, lat = evaluate_monza_profile(dist)
            frame = TelemetryFrame(
                timestamp=t,
                sim_name="LMU",
                connected=True,
                in_realtime=True,
                track_name="Autodromo Nazionale Monza",
                vehicle_name="Ferrari 296 GT3",
                track_length_m=MONZA_TRACK_LENGTH_M,
                lap_number=lap_num,
                lap_dist_m=dist,
                lap_time_s=step * 0.9,
                lap_invalidated=False,
                in_pits=False,
                speed_ms=spd,
                speed_kmh=spd * 3.6,
                gear=gear,
                rpm=6500.0,
                max_rpm=8500.0,
                throttle=thr,
                brake=brk,
                steering=st,
                clutch=0.0,
                abs_active=False,
                tc_active=False,
                wheel_lock_front=False,
                path_lateral_m=lat * 6.0,
                track_edge_m=6.0,
                lateral_norm=lat,
                delta_best_s=0.0,
            )
            saved = rival_rec.process_vehicles([(7, frame)])
            if lap_num == 2 and step == 0:
                assert saved is not None
                assert "Ferrari 296 GT3" in saved.source_label
            t += 0.9

    assert len(list(tmp_path.glob("*__session_fast.json"))) == 1


def test_lap_recorder_rejects_wraparound_gap_corrupted_lap(tmp_path: Path) -> None:
    """Reproduce el glitch de wrap S/F (muestras solo en 0..150m y 5775..5780m): NO debe guardarse."""
    recorder = LapRecorder(output_dir=tmp_path, lock_reference=False)

    def _frame(lap: int, dist: float, lap_time: float, brk: float = 0.0) -> TelemetryFrame:
        return TelemetryFrame(
            timestamp=lap_time,
            sim_name="LMU",
            connected=True,
            in_realtime=True,
            track_name="Autodromo Nazionale Monza",
            vehicle_name="BMW M4 LMGT3",
            track_length_m=MONZA_TRACK_LENGTH_M,
            lap_number=lap,
            lap_dist_m=dist,
            lap_time_s=lap_time,
            lap_invalidated=False,
            in_pits=False,
            speed_ms=55.0,
            speed_kmh=198.0,
            gear=4,
            rpm=6500.0,
            max_rpm=8500.0,
            throttle=1.0 - brk,
            brake=brk,
            steering=0.0,
            clutch=0.0,
            abs_active=False,
            tc_active=False,
            wheel_lock_front=False,
            path_lateral_m=0.0,
            track_edge_m=6.0,
            lateral_norm=0.0,
            delta_best_s=0.0,
        )

    # 5 muestras residuales antes de meta + 60 muestras en los primeros 150 m (hueco de 5.6 km)
    for d in (5770.0, 5773.0, 5776.0, 5778.0, 5779.5):
        assert recorder.process_frame(_frame(6, d, 112.4)) is None
    for i in range(60):
        assert recorder.process_frame(_frame(6, 2.5 * i, 0.05 * i, brk=1.0 if i > 45 else 0.0)) is None

    # Salto a vuelta 7: no debe guardar un PB corrupto interpolado
    assert recorder.process_frame(_frame(7, 239.0, 4.0, brk=1.0)) is None
    assert list(tmp_path.glob("*.json")) == []
