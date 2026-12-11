"""Pruebas de importacion de telemetria Pro desde LMU DuckDB y MoTeC CSV."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

from apex_coach.laps.analyzer import detect_braking_zones
from apex_coach.laps.importers import import_reference_lap
from apex_coach.telemetry.mock_provider import MONZA_TRACK_LENGTH_M, evaluate_monza_profile


def _build_synthetic_lmu_duckdb(db_path: Path) -> None:
    """Crea un archivo .duckdb con el esquema multi-tabla nativo de LMU (2 vueltas)."""
    con = duckdb.connect(str(db_path))
    try:
        meta = json.dumps(
            {
                "trackName": "Autodromo Nazionale Monza",
                "vehicleName": "Porsche 911 GT3 R",
                "trackLength": MONZA_TRACK_LENGTH_M,
            }
        )
        con.execute("CREATE TABLE metadata (data VARCHAR)")
        con.execute("INSERT INTO metadata VALUES (?)", [meta])

        con.execute("CREATE TABLE channelsList (name VARCHAR, frequency DOUBLE)")
        con.executemany(
            "INSERT INTO channelsList VALUES (?, ?)",
            [
                ("Lap Dist", 10.0),
                ("Brake Pos Unfiltered", 50.0),
                ("Throttle Pos Unfiltered", 50.0),
                ("Ground Speed", 50.0),
                ("Gear", 50.0),
                ("Path Lateral", 10.0),
                ("Track Edge", 10.0),
                ("Lap", 50.0),
            ],
        )

        # Vuelta 1: lenta (factor 0.85 en velocidad -> ~125s)
        # Vuelta 2: rapida Pro (velocidad completa -> ~107s)
        lap1_rows: list[tuple[float, float, float, float, float, int, float, int]] = []
        lap2_rows: list[tuple[float, float, float, float, float, int, float, int]] = []

        t = 0.0
        dt = 0.02  # 50 Hz
        for lap_num, speed_factor in ((1, 0.85), (2, 1.0)):
            dist = 0.0
            while dist < MONZA_TRACK_LENGTH_M - 5.0:
                spd, thr, brk, _str, gear, lat = evaluate_monza_profile(dist)
                spd_adj = spd * speed_factor
                row = (t, dist, brk * 100.0, thr * 100.0, spd_adj, gear, lat * 6.0, lap_num)
                if lap_num == 1:
                    lap1_rows.append(row)
                else:
                    lap2_rows.append(row)
                dist += spd_adj * dt
                t += dt

        all_50hz = lap1_rows + lap2_rows
        all_10hz = all_50hz[::5]

        con.execute('CREATE TABLE "Lap Dist" (ts DOUBLE, val DOUBLE)')
        con.executemany('INSERT INTO "Lap Dist" VALUES (?, ?)', [(r[0], r[1]) for r in all_10hz])

        con.execute('CREATE TABLE "Path Lateral" (ts DOUBLE, val DOUBLE)')
        con.executemany('INSERT INTO "Path Lateral" VALUES (?, ?)', [(r[0], r[6]) for r in all_10hz])

        con.execute('CREATE TABLE "Track Edge" (ts DOUBLE, val DOUBLE)')
        con.executemany('INSERT INTO "Track Edge" VALUES (?, ?)', [(r[0], 6.0) for r in all_10hz])

        con.execute('CREATE TABLE "Brake Pos Unfiltered" (ts DOUBLE, val DOUBLE)')
        con.executemany('INSERT INTO "Brake Pos Unfiltered" VALUES (?, ?)', [(r[0], r[2]) for r in all_50hz])

        con.execute('CREATE TABLE "Throttle Pos Unfiltered" (ts DOUBLE, val DOUBLE)')
        con.executemany('INSERT INTO "Throttle Pos Unfiltered" VALUES (?, ?)', [(r[0], r[3]) for r in all_50hz])

        con.execute('CREATE TABLE "Ground Speed" (ts DOUBLE, val DOUBLE)')
        con.executemany('INSERT INTO "Ground Speed" VALUES (?, ?)', [(r[0], r[4]) for r in all_50hz])

        con.execute('CREATE TABLE "Gear" (ts DOUBLE, val INT)')
        con.executemany('INSERT INTO "Gear" VALUES (?, ?)', [(r[0], r[5]) for r in all_50hz])

        con.execute('CREATE TABLE "Lap" (ts DOUBLE, val INT)')
        con.executemany('INSERT INTO "Lap" VALUES (?, ?)', [(r[0], r[7]) for r in all_50hz])
    finally:
        con.close()


def test_import_lmu_duckdb_selects_fastest_lap(tmp_path: Path) -> None:
    db_path = tmp_path / "monza_pro.duckdb"
    _build_synthetic_lmu_duckdb(db_path)

    ref = import_reference_lap(db_path)
    assert "Monza" in ref.track_name
    assert "Porsche" in ref.vehicle_name
    assert "DuckDB" in ref.source_label
    # La vuelta 2 (~107s) debe ser elegida sobre la vuelta 1 (~125s)
    assert ref.lap_time_s < 115.0

    zones = detect_braking_zones(ref)
    assert len(zones) == 6
    assert 745.0 <= zones[0].start_dist_m <= 790.0


def test_import_motec_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "monza_motec.csv"
    lines = [
        '"Format","MoTeC CSV File"',
        '"Venue","Autodromo Nazionale Monza"',
        '"Vehicle","BMW M4 GT3"',
        '"Time","Lap Dist","Brake Pos","Throttle Pos","Ground Speed","Gear","Path Lateral"',
        '"s","m","%","%","km/h","","m"',
    ]
    t = 0.0
    for d in range(0, int(MONZA_TRACK_LENGTH_M), 12):
        spd, thr, brk, _str, gear, lat = evaluate_monza_profile(float(d))
        lines.append(
            f"{t:.3f},{d:.1f},{brk * 100.0:.2f},{thr * 100.0:.2f},{spd * 3.6:.2f},{gear},{lat * 6.0:.3f}"
        )
        t += 12.0 / max(15.0, spd)

    csv_path.write_text("\n".join(lines), encoding="utf-8")
    ref = import_reference_lap(csv_path)
    assert "Monza" in ref.track_name
    assert "BMW" in ref.vehicle_name
    assert "CSV" in ref.source_label

    zones = detect_braking_zones(ref)
    assert len(zones) >= 5


def test_import_zip_with_synthetic_duckdb_and_sf_boundary(tmp_path: Path) -> None:
    import zipfile

    db_path = tmp_path / "inner_monza.duckdb"
    _build_synthetic_lmu_duckdb(db_path)

    zip_path = tmp_path / "monza_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(db_path, arcname="inner_monza.duckdb")

    ref = import_reference_lap(zip_path)
    assert "Monza" in ref.track_name
    assert len(detect_braking_zones(ref)) == 6


def test_import_synced_community_json_if_present() -> None:
    comm_dir = Path("data/reference_laps/community")
    jsons = [p for p in comm_dir.glob("*.json") if p.name != "index.json"] if comm_dir.exists() else []
    for p in jsons:
        ref = import_reference_lap(p)
        assert ref.grid_len > 1000
        assert ref.lap_time_s > 30.0
