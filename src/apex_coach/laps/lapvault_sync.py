"""Sincronizador de vueltas rapidas de la comunidad desde LapVault (lapvault.tech)."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from ..config import COMMUNITY_LAPS_DIR
from .importers import import_reference_lap
from .lap_data import slugify_name

LAPVAULT_BASE_URL = "https://lapvault.tech"
_USER_AGENT = "ApexCoach/0.1 (LMU Telemetry Coach)"


@dataclass
class SyncResult:
    """Resumen de la sincronizacion contra LapVault."""

    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    circuits_covered: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _collect_circuit_laps(circuit_detail: dict) -> list[dict]:
    """Extrae entradas de vuelta unicas desde /api/circuits/<slug>."""
    by_id: dict[str, dict] = {}
    for cls_item in circuit_detail.get("classes", []):
        cls_name = str(cls_item.get("car_class", "Unknown"))
        for lap in cls_item.get("laps", []):
            lid = str(lap.get("id", "")).strip()
            if lid:
                entry = dict(lap)
                entry.setdefault("car_class", cls_name)
                by_id[lid] = entry
        for car_name, car_laps in (cls_item.get("car_laps") or {}).items():
            for lap in car_laps or []:
                lid = str(lap.get("id", "")).strip()
                if lid and lid not in by_id:
                    entry = dict(lap)
                    entry.setdefault("car", car_name)
                    entry.setdefault("car_class", cls_name)
                    by_id[lid] = entry
    return list(by_id.values())


def sync_lapvault(
    output_dir: Path = COMMUNITY_LAPS_DIR,
    base_url: str = LAPVAULT_BASE_URL,
    delay_s: float = 0.4,
    timeout_s: float = 20.0,
) -> SyncResult:
    """Descarga todas las vueltas publicas disponibles en LapVault y las guarda como JSON 1m."""
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.json"
    if index_path.exists():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            index_data = {"laps": {}}
    else:
        index_data = {"laps": {}}
    known_laps: dict[str, dict] = index_data.setdefault("laps", {})

    result = SyncResult()
    session = requests.Session()
    session.headers.update({"User-Agent": _USER_AGENT})

    resp = session.get(f"{base_url}/api/circuits", timeout=timeout_s)
    resp.raise_for_status()
    circuits = resp.json().get("circuits", [])

    for circuit in circuits:
        if int(circuit.get("laps", 0) or 0) <= 0:
            continue
        slug = str(circuit.get("slug", "")).strip()
        track_title = str(circuit.get("track", slug)).strip()
        if not slug:
            continue

        time.sleep(delay_s)
        try:
            det_resp = session.get(f"{base_url}/api/circuits/{slug}", timeout=timeout_s)
            det_resp.raise_for_status()
            detail = det_resp.json()
        except Exception as exc:
            result.failed += 1
            result.errors.append(f"Circuito {slug}: {exc}")
            continue

        track_name = str(detail.get("track") or track_title)
        laps = _collect_circuit_laps(detail)
        if laps and track_name not in result.circuits_covered:
            result.circuits_covered.append(track_name)

        for lap in laps:
            lap_id = str(lap["id"])
            car = str(lap.get("car") or "Unknown Car")
            car_class = str(lap.get("car_class") or "Unknown")
            driver = str(lap.get("driver") or "Community")
            lap_time_ms = float(lap.get("lap_time_ms") or 0.0)
            lap_time_s = lap_time_ms / 1000.0 if lap_time_ms > 0 else None

            existing_meta = known_laps.get(lap_id)
            if existing_meta:
                existing_file = output_dir / str(existing_meta.get("file", ""))
                if existing_file.exists():
                    result.skipped += 1
                    continue

            time.sleep(delay_s)
            try:
                dl_resp = session.get(f"{base_url}/api/laps/{lap_id}/download", timeout=timeout_s)
                if dl_resp.status_code == 402:
                    result.failed += 1
                    result.errors.append(
                        "LapVault devolvio HTTP 402 (limite de descargas gratuitas por IP o cuenta en lapvault.tech). "
                        "Se detuvo la descarga para respetar el limite del sitio."
                    )
                    index_path.write_text(json.dumps(index_data, indent=2, ensure_ascii=False), encoding="utf-8")
                    return result
                dl_resp.raise_for_status()
                content_disp = dl_resp.headers.get("Content-Disposition", "")
                ext = ".zip"
                if ".duckdb" in content_disp.lower():
                    ext = ".duckdb"
                elif ".ld" in content_disp.lower() and ".zip" not in content_disp.lower():
                    ext = ".ld"

                with tempfile.TemporaryDirectory(prefix="apex_lv_") as tmp_dir:
                    tmp_file = Path(tmp_dir) / f"{lap_id}{ext}"
                    tmp_file.write_bytes(dl_resp.content)
                    ref = import_reference_lap(
                        tmp_file,
                        track_override=track_name,
                        vehicle_override=car,
                        lap_time_override_s=lap_time_s,
                    )

                ref.source_label = f"LapVault ({car} · {driver})"
                out_name = (
                    f"{slugify_name(track_name)}__{slugify_name(car_class)}__"
                    f"{slugify_name(car)}__{lap_id}.json"
                )
                ref.save(output_dir / out_name)
                known_laps[lap_id] = {
                    "file": out_name,
                    "track": track_name,
                    "car": car,
                    "car_class": car_class,
                    "driver": driver,
                    "lap_time_s": ref.lap_time_s,
                }
                result.downloaded += 1
            except Exception as exc:
                result.failed += 1
                result.errors.append(f"Vuelta {lap_id} ({track_name} / {car}): {exc}")

    index_path.write_text(json.dumps(index_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
