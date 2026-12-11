"""Importadores de telemetria rapida/Pro desde DuckDB (LMU/LapVault), CSV (MoTeC) y JSON."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np

from .lap_data import LapSample, ReferenceLap
from .motec_ld import MoTeCChannel, parse_motec_ld

# Frecuencias por defecto en Le Mans Ultimate (UserData/Telemetry/config.json)
_LMU_DEFAULT_FREQS: dict[str, float] = {
    "Lap Dist": 10.0,
    "Path Lateral": 10.0,
    "Track Edge": 10.0,
    "Brake Pos Unfiltered": 50.0,
    "Brake Pos": 50.0,
    "Throttle Pos Unfiltered": 50.0,
    "Throttle Pos": 50.0,
    "Steering Pos Unfiltered": 100.0,
    "Steering Pos": 100.0,
    "Ground Speed": 100.0,
    "GPS Speed": 10.0,
    "Gear": 50.0,
    "Lap": 50.0,
    "Lap Time": 50.0,
}


def import_reference_lap(
    path: Path,
    lap_index: int | None = None,
    track_override: str | None = None,
    vehicle_override: str | None = None,
    lap_time_override_s: float | None = None,
) -> ReferenceLap:
    """Importa una vuelta rapida desde .json, .duckdb, .csv, .ld o .zip."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return ReferenceLap.load(path)
    if suffix == ".duckdb":
        return import_from_duckdb(path, lap_index=lap_index)
    if suffix == ".csv":
        return import_from_csv(path, lap_index=lap_index)
    if suffix == ".ld":
        return import_from_ld(
            path,
            lap_index=lap_index,
            track_override=track_override,
            vehicle_override=vehicle_override,
            lap_time_override_s=lap_time_override_s,
        )
    if suffix == ".zip":
        return import_from_zip(
            path,
            lap_index=lap_index,
            track_override=track_override,
            vehicle_override=vehicle_override,
            lap_time_override_s=lap_time_override_s,
        )
    raise ValueError(f"Formato no soportado: {suffix}. Usa .duckdb, .ld, .zip, .csv o .json")


def _extract_numeric_series(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    default_freq: float = 50.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Lee (timestamps, values) de una tabla de canal DuckDB."""
    quoted = '"' + table_name.replace('"', '""') + '"'
    cols = [r[0] for r in con.execute(f"DESCRIBE {quoted}").fetchall()]
    rows = con.execute(f"SELECT * FROM {quoted}").fetchall()
    if not rows:
        return None

    lower_cols = [c.lower() for c in cols]
    ts_idx: int | None = None
    val_idx: int | None = None

    for i, name in enumerate(lower_cols):
        if any(k in name for k in ("time", "ts", "timestamp", "et")) and ts_idx is None:
            ts_idx = i
        elif name in ("value", "val", "data") or name == table_name.lower():
            val_idx = i

    if val_idx is None:
        # Si hay 2 columnas y una parece tiempo, la otra es el valor; si hay 1 columna, es el valor
        if len(cols) == 1:
            val_idx = 0
        elif ts_idx is not None and len(cols) >= 2:
            val_idx = 1 if ts_idx == 0 else 0
        else:
            val_idx = len(cols) - 1

    vals = np.array([float(r[val_idx]) for r in rows], dtype=np.float64)
    if ts_idx is not None and ts_idx != val_idx:
        ts = np.array([float(r[ts_idx]) for r in rows], dtype=np.float64)
        # Asegura orden monotono
        if len(ts) > 1 and np.any(np.diff(ts) < 0):
            order = np.argsort(ts)
            ts = ts[order]
            vals = vals[order]
    else:
        freq = max(1.0, float(default_freq))
        ts = np.arange(len(vals), dtype=np.float64) / freq

    return ts, vals


def _pick_first_table(existing: set[str], candidates: Iterable[str]) -> str | None:
    lower_map = {t.lower(): t for t in existing}
    for cand in candidates:
        if cand in existing:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _normalize_pedal(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    if float(np.nanmax(arr)) > 1.5:
        arr = arr / 100.0
    return np.clip(arr, 0.0, 1.0)


def _normalize_speed_ms(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    # En LMU Ground Speed suele venir en m/s (~80 max) o km/h (~300 max)
    if float(np.nanmax(arr)) > 125.0:
        return arr / 3.6
    return np.maximum(arr, 0.0)


def _unwrap_and_interp_dist(
    ts_target: np.ndarray,
    ts_src: np.ndarray,
    raw_dist: np.ndarray,
    est_len: float,
) -> np.ndarray:
    """Desenvuelve saltos de meta en Lap Dist antes de interpolar para evitar falsos puntos medios."""
    if len(raw_dist) < 2:
        return np.interp(ts_target, ts_src, raw_dist)
    span = est_len if est_len > 100.0 else max(100.0, float(np.nanmax(raw_dist)))
    unwrapped = raw_dist.astype(np.float64).copy()
    diffs = np.diff(raw_dist)
    wraps = np.where(diffs < -(span * 0.4))[0] + 1
    for w_idx in wraps:
        unwrapped[w_idx:] += span
    interp_vals = np.interp(ts_target, ts_src, unwrapped)
    return interp_vals % span


def _split_and_select_best_lap(
    track_name: str,
    vehicle_name: str,
    track_length_m: float,
    dists: np.ndarray,
    speeds_ms: np.ndarray,
    throttles: np.ndarray,
    brakes: np.ndarray,
    steerings: np.ndarray,
    gears: np.ndarray,
    laterals: np.ndarray,
    times_s: np.ndarray,
    lap_numbers: np.ndarray | None,
    source_label: str,
    lap_index: int | None = None,
) -> ReferenceLap:
    """Segmenta un stream multi-vuelta y selecciona la vuelta completa mas rapida."""
    n = len(dists)
    if n < 30:
        raise ValueError("El archivo no contiene suficientes muestras de telemetria")

    if track_length_m <= 100.0:
        track_length_m = float(np.nanmax(dists))

    # Determina indices de inicio/fin de cada vuelta
    segments: list[tuple[int, int]] = []
    if lap_numbers is not None and len(np.unique(lap_numbers)) > 1:
        changes = np.where(np.diff(lap_numbers) != 0)[0] + 1
        bounds = [0, *changes.tolist(), n]
        segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    else:
        # Deteccion por cruce de meta (caida fuerte de Lap Dist)
        drops = np.where(np.diff(dists) < -(track_length_m * 0.4))[0] + 1
        bounds = [0, *drops.tolist(), n]
        segments = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

    total_time_span = float(times_s[-1] - times_s[0]) if len(times_s) >= 2 else 0.0
    valid_laps: list[tuple[float, list[LapSample]]] = []
    for start, end in segments:
        if end - start < 25:
            continue
        seg_dist = dists[start:end]
        ds = np.diff(seg_dist)
        path_covered = float(np.sum(ds[(ds > 0.0) & (ds < 300.0)]))
        coverage = float(np.nanmax(seg_dist) - np.nanmin(seg_dist))
        if max(path_covered, 0.0) < track_length_m * 0.80 and (
            coverage < track_length_m * 0.80 or (end - start) < 120
        ):
            continue

        seg_time = times_s[start:end]
        lap_duration = float(seg_time[-1] - seg_time[0])
        if total_time_span >= 30.0 and lap_duration < 25.0:
            continue
        if lap_duration <= 15.0:
            avg_v = max(15.0, float(np.nanmean(speeds_ms[start:end])))
            lap_duration = float(track_length_m / avg_v)

        samples = [
            LapSample(
                lap_dist_m=float(dists[i] % track_length_m),
                speed_ms=float(speeds_ms[i]),
                throttle=float(throttles[i]),
                brake=float(brakes[i]),
                steering=float(steerings[i]),
                gear=int(round(gears[i])),
                lateral_norm=float(laterals[i]),
                lap_time_s=float(times_s[i] - seg_time[0]),
            )
            for i in range(start, end)
        ]
        valid_laps.append((lap_duration, samples))

    if not valid_laps:
        # Ultimo recurso: si es una unica vuelta exportada casi completa
        ds_all = np.diff(dists)
        path_all = float(np.sum(ds_all[(ds_all > 0.0) & (ds_all < 300.0)]))
        coverage = float(np.nanmax(dists) - np.nanmin(dists))
        if path_all >= track_length_m * 0.65 or coverage >= track_length_m * 0.65:
            lap_duration = float(times_s[-1] - times_s[0])
            if lap_duration <= 15.0:
                lap_duration = float(track_length_m / max(15.0, float(np.nanmean(speeds_ms))))
            samples = [
                LapSample(
                    lap_dist_m=float(dists[i] % track_length_m),
                    speed_ms=float(speeds_ms[i]),
                    throttle=float(throttles[i]),
                    brake=float(brakes[i]),
                    steering=float(steerings[i]),
                    gear=int(round(gears[i])),
                    lateral_norm=float(laterals[i]),
                    lap_time_s=float(times_s[i] - times_s[0]),
                )
                for i in range(n)
            ]
            valid_laps.append((lap_duration, samples))
        else:
            raise ValueError("No se encontraron vueltas completas validas en la telemetria")

    if lap_index is not None and 0 <= lap_index < len(valid_laps):
        chosen_time, chosen_samples = valid_laps[lap_index]
    else:
        chosen_time, chosen_samples = min(valid_laps, key=lambda item: item[0])

    return ReferenceLap.from_samples(
        track_name=track_name,
        vehicle_name=vehicle_name,
        track_length_m=track_length_m,
        lap_time_s=chosen_time,
        samples=chosen_samples,
        source_label=source_label,
    )


def import_from_duckdb(path: Path, lap_index: int | None = None) -> ReferenceLap:
    """Importa telemetria nativa .duckdb de Le Mans Ultimate (LapVault / UserData)."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo DuckDB: {path}")

    con = duckdb.connect(str(path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if not tables:
            raise ValueError("El archivo DuckDB no contiene tablas")

        track_name = path.stem
        vehicle_name = "LMU Car"
        track_length_m = 0.0
        channel_freqs = dict(_LMU_DEFAULT_FREQS)

        # Lee metadatos si existe tabla metadata
        meta_tbl = _pick_first_table(tables, ("metadata", "session_info", "info"))
        if meta_tbl:
            try:
                meta_rows = con.execute(f'SELECT * FROM "{meta_tbl}"').fetchall()
                for row in meta_rows:
                    for cell in row:
                        if isinstance(cell, str) and cell.strip().startswith("{"):
                            parsed = json.loads(cell)
                            track_name = str(
                                parsed.get("trackName")
                                or parsed.get("TrackName")
                                or parsed.get("track")
                                or track_name
                            )
                            vehicle_name = str(
                                parsed.get("vehicleName")
                                or parsed.get("VehicleName")
                                or parsed.get("car")
                                or vehicle_name
                            )
                            tl = parsed.get("trackLength") or parsed.get("lapDist") or 0
                            if tl:
                                track_length_m = float(tl)
                        elif isinstance(cell, str) and len(row) >= 2:
                            key = str(row[0]).lower()
                            val = str(row[1])
                            if "track" in key and "len" not in key:
                                track_name = val
                            elif "veh" in key or "car" in key:
                                vehicle_name = val
                            elif "len" in key or "dist" in key:
                                try:
                                    track_length_m = float(val)
                                except ValueError:
                                    pass
            except (duckdb.Error, json.JSONDecodeError, ValueError):
                pass

        # Lee frecuencias si existe channelsList
        ch_tbl = _pick_first_table(tables, ("channelsList", "channels"))
        if ch_tbl:
            try:
                ch_cols = [c[0].lower() for c in con.execute(f'DESCRIBE "{ch_tbl}"').fetchall()]
                ch_rows = con.execute(f'SELECT * FROM "{ch_tbl}"').fetchall()
                name_i = next((i for i, c in enumerate(ch_cols) if "name" in c or "channel" in c), 0)
                freq_i = next((i for i, c in enumerate(ch_cols) if "freq" in c or "rate" in c), None)
                if freq_i is not None:
                    for r in ch_rows:
                        try:
                            channel_freqs[str(r[name_i])] = float(r[freq_i])
                        except (TypeError, ValueError):
                            pass
            except duckdb.Error:
                pass

        # Caso 1: Formato nativo LMU (una tabla por canal)
        dist_tbl = _pick_first_table(tables, ("Lap Dist", "LapDist", "Distance"))
        brake_tbl = _pick_first_table(
            tables,
            ("Brake Pos Unfiltered", "Brake Pos", "Brake"),
        )
        if dist_tbl and brake_tbl:
            dist_res = _extract_numeric_series(con, dist_tbl, channel_freqs.get(dist_tbl, 10.0))
            brk_res = _extract_numeric_series(con, brake_tbl, channel_freqs.get(brake_tbl, 50.0))
            if dist_res is None or brk_res is None:
                raise ValueError("Tablas de distancia o freno vacias en DuckDB")

            thr_tbl = _pick_first_table(tables, ("Throttle Pos Unfiltered", "Throttle Pos", "Throttle"))
            spd_tbl = _pick_first_table(tables, ("Ground Speed", "GPS Speed", "Speed"))
            str_tbl = _pick_first_table(tables, ("Steering Pos Unfiltered", "Steering Pos", "Steering"))
            gear_tbl = _pick_first_table(tables, ("Gear",))
            lat_tbl = _pick_first_table(tables, ("Path Lateral", "Lateral"))
            edge_tbl = _pick_first_table(tables, ("Track Edge",))
            lap_tbl = _pick_first_table(tables, ("Lap", "LapNumber"))

            # Usamos la linea temporal del canal de freno (tipicamente 50 Hz)
            base_ts, brakes_raw = brk_res
            est_len = track_length_m if track_length_m > 100.0 else float(np.nanmax(dist_res[1]))
            dists = _unwrap_and_interp_dist(base_ts, dist_res[0], dist_res[1], est_len)

            def _interp_opt(tbl: str | None, fallback: float) -> np.ndarray:
                if not tbl:
                    return np.full(len(base_ts), fallback, dtype=np.float64)
                res = _extract_numeric_series(con, tbl, channel_freqs.get(tbl, 50.0))
                if res is None:
                    return np.full(len(base_ts), fallback, dtype=np.float64)
                return np.interp(base_ts, res[0], res[1])

            throttles = _normalize_pedal(_interp_opt(thr_tbl, 0.0))
            brakes = _normalize_pedal(brakes_raw)
            speeds_ms = _normalize_speed_ms(_interp_opt(spd_tbl, 40.0))
            steerings = np.clip(_interp_opt(str_tbl, 0.0), -1.0, 1.0)
            gears = _interp_opt(gear_tbl, 3.0)

            path_lat = _interp_opt(lat_tbl, 0.0)
            track_edge = np.maximum(np.abs(_interp_opt(edge_tbl, 6.0)), 1.0)
            laterals = np.clip(path_lat / track_edge, -1.2, 1.2)

            lap_nums: np.ndarray | None = None
            if lap_tbl:
                lap_res = _extract_numeric_series(con, lap_tbl, channel_freqs.get(lap_tbl, 50.0))
                if lap_res is not None:
                    lap_nums = np.rint(np.interp(base_ts, lap_res[0], lap_res[1]))

            return _split_and_select_best_lap(
                track_name=track_name,
                vehicle_name=vehicle_name,
                track_length_m=track_length_m,
                dists=dists,
                speeds_ms=speeds_ms,
                throttles=throttles,
                brakes=brakes,
                steerings=steerings,
                gears=gears,
                laterals=laterals,
                times_s=base_ts,
                lap_numbers=lap_nums,
                source_label=f"Pro/DuckDB ({path.name})",
                lap_index=lap_index,
            )

        # Caso 2: Tabla plana unica con columnas de telemetria
        for tbl in sorted(tables):
            cols = [c[0] for c in con.execute(f'DESCRIBE "{tbl}"').fetchall()]
            col_map = {c.lower(): c for c in cols}
            dist_col = next((col_map[k] for k in ("lap_dist_m", "lap dist", "lapdist", "distance") if k in col_map), None)
            brk_col = next((col_map[k] for k in ("brake", "brake pos unfiltered", "brake pos") if k in col_map), None)
            if dist_col and brk_col:
                rows = con.execute(f'SELECT * FROM "{tbl}"').fetchall()
                if not rows:
                    continue
                idx_map = {c.lower(): i for i, c in enumerate(cols)}

                def _col(names: Iterable[str], default: float) -> np.ndarray:
                    for name in names:
                        if name in idx_map:
                            ci = idx_map[name]
                            return np.array([float(r[ci]) for r in rows], dtype=np.float64)
                    return np.full(len(rows), default, dtype=np.float64)

                dists = _col(("lap_dist_m", "lap dist", "lapdist", "distance"), 0.0)
                brakes = _normalize_pedal(_col(("brake", "brake pos unfiltered", "brake pos"), 0.0))
                throttles = _normalize_pedal(_col(("throttle", "throttle pos unfiltered", "throttle pos"), 0.0))
                speeds_ms = _normalize_speed_ms(_col(("speed_ms", "ground speed", "speed"), 40.0))
                steerings = np.clip(_col(("steering", "steering pos unfiltered", "steering pos"), 0.0), -1.0, 1.0)
                gears = _col(("gear",), 3.0)
                laterals = np.clip(_col(("lateral_norm", "path lateral"), 0.0), -1.2, 1.2)
                times_s = _col(("lap_time_s", "time", "timestamp", "et"), 0.0)
                if np.all(times_s == 0.0):
                    times_s = np.arange(len(rows), dtype=np.float64) / 50.0
                lap_nums = _col(("lap", "lap_number"), 1.0) if ("lap" in idx_map or "lap_number" in idx_map) else None

                return _split_and_select_best_lap(
                    track_name=track_name,
                    vehicle_name=vehicle_name,
                    track_length_m=track_length_m,
                    dists=dists,
                    speeds_ms=speeds_ms,
                    throttles=throttles,
                    brakes=brakes,
                    steerings=steerings,
                    gears=gears,
                    laterals=laterals,
                    times_s=times_s,
                    lap_numbers=lap_nums,
                    source_label=f"Pro/DuckDB ({path.name})",
                    lap_index=lap_index,
                )

        raise ValueError("No se encontraron canales compatibles (Lap Dist / Brake Pos) en el archivo DuckDB")
    finally:
        con.close()


def import_from_csv(path: Path, lap_index: int | None = None) -> ReferenceLap:
    """Importa telemetria desde CSV (MoTeC i2 exportado o CSV generico)."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo CSV: {path}")

    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if len(lines) < 5:
        raise ValueError("Archivo CSV vacio o demasiado corto")

    track_name = path.stem
    vehicle_name = "CSV Reference"
    header_idx: int | None = None

    for idx, line in enumerate(lines[:40]):
        low = line.lower()
        if "venue" in low or "track" in low:
            parts = [p.strip(' "') for p in line.split(",")]
            if len(parts) >= 2 and parts[1]:
                track_name = parts[1]
        if "vehicle" in low or "car" in low:
            parts = [p.strip(' "') for p in line.split(",")]
            if len(parts) >= 2 and parts[1]:
                vehicle_name = parts[1]
        if ("dist" in low or "lap dist" in low) and ("brake" in low or "throttle" in low):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError("No se encontro fila de encabezados con columnas de distancia y freno en el CSV")

    reader = csv.reader(lines[header_idx:])
    headers = [h.strip(' "').lower() for h in next(reader)]
    data_rows: list[list[str]] = []
    for row in reader:
        if not row or len(row) < len(headers):
            continue
        # Omite fila de unidades de MoTeC (ej. "m", "%", "km/h") si no es numerica
        try:
            float(row[0])
        except ValueError:
            continue
        data_rows.append(row)

    if len(data_rows) < 25:
        raise ValueError("El CSV no contiene suficientes filas numericas")

    def _find_col(candidates: Iterable[str]) -> int | None:
        for cand in candidates:
            for ci, h in enumerate(headers):
                if h == cand or cand in h:
                    return ci
        return None

    dist_i = _find_col(("lap dist", "lap_dist", "distance", "dist"))
    brk_i = _find_col(("brake pos unfiltered", "brake pos", "brake"))
    if dist_i is None or brk_i is None:
        raise ValueError("Faltan columnas requeridas (Distance / Brake) en el CSV")

    thr_i = _find_col(("throttle pos unfiltered", "throttle pos", "throttle"))
    spd_i = _find_col(("ground speed", "speed_ms", "speed"))
    str_i = _find_col(("steering pos unfiltered", "steering", "steer"))
    gear_i = _find_col(("gear",))
    lat_i = _find_col(("lateral_norm", "path lateral", "lateral"))
    time_i = _find_col(("lap_time", "time"))
    lap_i = _find_col(("lap_number", "lap"))

    def _extract_col(col_i: int | None, default: float) -> np.ndarray:
        if col_i is None:
            return np.full(len(data_rows), default, dtype=np.float64)
        out = np.empty(len(data_rows), dtype=np.float64)
        for ri, row in enumerate(data_rows):
            try:
                out[ri] = float(row[col_i])
            except ValueError:
                out[ri] = default
        return out

    dists = _extract_col(dist_i, 0.0)
    brakes = _normalize_pedal(_extract_col(brk_i, 0.0))
    throttles = _normalize_pedal(_extract_col(thr_i, 0.0))
    speeds_ms = _normalize_speed_ms(_extract_col(spd_i, 40.0))
    steerings = np.clip(_extract_col(str_i, 0.0), -1.0, 1.0)
    gears = _extract_col(gear_i, 3.0)
    laterals = np.clip(_extract_col(lat_i, 0.0), -1.2, 1.2)
    times_s = _extract_col(time_i, 0.0)
    if time_i is None:
        times_s = np.arange(len(data_rows), dtype=np.float64) / 50.0
    lap_nums = _extract_col(lap_i, 1.0) if lap_i is not None else None

    return _split_and_select_best_lap(
        track_name=track_name,
        vehicle_name=vehicle_name,
        track_length_m=0.0,
        dists=dists,
        speeds_ms=speeds_ms,
        throttles=throttles,
        brakes=brakes,
        steerings=steerings,
        gears=gears,
        laterals=laterals,
        times_s=times_s,
        lap_numbers=lap_nums,
        source_label=f"Pro/CSV ({path.name})",
        lap_index=lap_index,
    )


def _pick_ld_channel(
    channels: dict[str, MoTeCChannel],
    candidates: Iterable[str],
    prefer_nonzero: bool = False,
) -> MoTeCChannel | None:
    lower_map = {k.lower(): v for k, v in channels.items()}
    first_match: MoTeCChannel | None = None
    for cand in candidates:
        found = channels.get(cand) or lower_map.get(cand.lower())
        if found is None:
            continue
        if first_match is None:
            first_match = found
        if not prefer_nonzero or (len(found.data) > 0 and float(np.nanmax(np.abs(found.data))) > 1e-4):
            return found
    return first_match


def import_from_ld(
    path: Path,
    lap_index: int | None = None,
    track_override: str | None = None,
    vehicle_override: str | None = None,
    lap_time_override_s: float | None = None,
) -> ReferenceLap:
    """Importa telemetria binaria MoTeC (.ld), incluyendo exportaciones de LMU / LapVault."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo .ld: {path}")

    log = parse_motec_ld(path)
    ch = log.channels

    dist_ch = _pick_ld_channel(ch, ("Lap Dist", "LapDist", "Corr Dist", "Distance"), prefer_nonzero=True)
    brk_ch = _pick_ld_channel(ch, ("Brake Pos Unfiltered", "Brake Pos", "Brake"), prefer_nonzero=True)
    if dist_ch is None or brk_ch is None:
        raise ValueError(f"Faltan canales Lap Dist / Brake en {path.name}")

    thr_ch = _pick_ld_channel(ch, ("Throttle Pos Unfiltered", "Throttle Pos", "Throttle"), prefer_nonzero=True)
    spd_ch = _pick_ld_channel(ch, ("Ground Speed", "GPS Speed", "Corr Speed", "Speed"), prefer_nonzero=True)
    str_ch = _pick_ld_channel(ch, ("Steering Pos Unfiltered", "Steering Pos", "Steered Angle", "Steering"))
    gear_ch = _pick_ld_channel(ch, ("Gear",), prefer_nonzero=True)
    lat_ch = _pick_ld_channel(ch, ("Path Lateral", "Lateral"))
    edge_ch = _pick_ld_channel(ch, ("Track Edge",))
    lap_ch = _pick_ld_channel(ch, ("Lap", "LapNumber"))

    base_ts = np.arange(len(brk_ch.data), dtype=np.float64) / max(1.0, brk_ch.frequency)

    def _interp_ch(channel: MoTeCChannel | None, fallback: float) -> np.ndarray:
        if channel is None or len(channel.data) == 0:
            return np.full(len(base_ts), fallback, dtype=np.float64)
        c_ts = np.arange(len(channel.data), dtype=np.float64) / max(1.0, channel.frequency)
        return np.interp(base_ts, c_ts, channel.data)

    d_ts = np.arange(len(dist_ch.data), dtype=np.float64) / max(1.0, dist_ch.frequency)
    est_len = float(np.nanmax(dist_ch.data)) if len(dist_ch.data) else 5000.0
    dists = _unwrap_and_interp_dist(base_ts, d_ts, dist_ch.data, est_len)
    brakes = _normalize_pedal(brk_ch.data)
    throttles = _normalize_pedal(_interp_ch(thr_ch, 0.0))

    raw_spd = _interp_ch(spd_ch, 40.0)
    if spd_ch is not None and "km/h" in spd_ch.unit.lower():
        speeds_ms = np.maximum(raw_spd / 3.6, 0.0)
    elif spd_ch is not None and "m/s" in spd_ch.unit.lower():
        speeds_ms = np.maximum(raw_spd, 0.0)
    else:
        speeds_ms = _normalize_speed_ms(raw_spd)

    raw_str = _interp_ch(str_ch, 0.0)
    if str_ch is not None and ("%" in str_ch.unit or float(np.nanmax(np.abs(raw_str))) > 1.5):
        raw_str = raw_str / 100.0
    steerings = np.clip(raw_str, -1.0, 1.0)

    gears = _interp_ch(gear_ch, 3.0)
    path_lat = _interp_ch(lat_ch, 0.0)
    track_edge = np.maximum(np.abs(_interp_ch(edge_ch, 6.0)), 1.0)
    laterals = np.clip(path_lat / track_edge, -1.2, 1.2)
    lap_nums = np.rint(_interp_ch(lap_ch, 1.0)) if lap_ch is not None else None

    track_name = track_override or log.venue or path.stem.split("_")[0].replace("-", " ")
    vehicle_name = vehicle_override or log.vehicle or "LMU Car"
    label = f"Pro/MoTeC ({log.driver})" if log.driver else f"Pro/MoTeC ({path.name})"

    ref = _split_and_select_best_lap(
        track_name=track_name,
        vehicle_name=vehicle_name,
        track_length_m=0.0,
        dists=dists,
        speeds_ms=speeds_ms,
        throttles=throttles,
        brakes=brakes,
        steerings=steerings,
        gears=gears,
        laterals=laterals,
        times_s=base_ts,
        lap_numbers=lap_nums,
        source_label=label,
        lap_index=lap_index,
    )
    if lap_time_override_s is not None and lap_time_override_s > 10.0:
        ref.lap_time_s = float(lap_time_override_s)
    return ref


def import_from_zip(
    path: Path,
    lap_index: int | None = None,
    track_override: str | None = None,
    vehicle_override: str | None = None,
    lap_time_override_s: float | None = None,
) -> ReferenceLap:
    """Extrae e importa la primera telemetria compatible (.ld, .duckdb, .csv) de un .zip."""
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo ZIP: {path}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="apex_zip_"))
    try:
        with zipfile.ZipFile(path, "r") as zf:
            members = [
                m for m in zf.namelist()
                if Path(m).suffix.lower() in (".ld", ".duckdb", ".csv", ".json")
            ]
            if not members:
                raise ValueError(f"El archivo ZIP no contiene .ld, .duckdb, .csv ni .json: {path.name}")
            # Prioriza .ld y .duckdb sobre otros
            members.sort(key=lambda m: (0 if m.lower().endswith(".ld") else (1 if m.lower().endswith(".duckdb") else 2)))
            target = members[0]
            extracted = Path(zf.extract(target, tmp_dir))

        return import_reference_lap(
            extracted,
            lap_index=lap_index,
            track_override=track_override,
            vehicle_override=vehicle_override,
            lap_time_override_s=lap_time_override_s,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
