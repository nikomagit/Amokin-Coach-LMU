"""Clasificacion de autos por categoria (GT3/LMP2/LMP3/Hypercar) y catalogo de pistas cargadas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..config import REFERENCE_LAPS_DIR, TRACKS_DIR
from ..guides.loader import find_guide_for_track
from .analyzer import detect_braking_zones
from .lap_data import ReferenceLap, slugify_name

CAR_CLASSES: tuple[str, ...] = ("Hypercar", "LMP2", "LMP3", "GT3")

CLASS_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "Hypercar": ("Hypercar", "LMP2", "LMP3", "GT3"),
    "LMP2": ("LMP2", "Hypercar", "LMP3", "GT3"),
    "LMP3": ("LMP3", "LMP2", "GT3", "Hypercar"),
    "GT3": ("GT3", "LMP3", "LMP2", "Hypercar"),
}

_HYPERCAR_TOKENS = (
    "hypercar",
    "lmh",
    "lmdh",
    "963",
    "hybrid v8",
    "v-series",
    "v series",
    "sc63",
    "valkyrie",
    "499p",
    "gr010",
    "9x8",
    "a424",
    "isotta",
    "tipo 6",
    "glickenhaus",
    "vanwall",
    "vandervell",
)

_LMP2_TOKENS = ("lmp2", "oreca")
_LMP3_TOKENS = ("lmp3", "p325", "duqueine", "ligier", "ginetta", "d09", "js p3")


def classify_vehicle_class(vehicle_name: str) -> str:
    """Clasifica un modelo de LMU en una de las 4 clases principales: Hypercar, LMP2, LMP3 o GT3."""
    low = vehicle_name.strip().lower()
    if not low:
        return "GT3"
    if any(tok in low for tok in _LMP2_TOKENS):
        return "LMP2"
    if any(tok in low for tok in _LMP3_TOKENS) or low.endswith(" p3"):
        return "LMP3"
    if any(tok in low for tok in _HYPERCAR_TOKENS):
        return "Hypercar"
    return "GT3"


def format_lap_time(seconds: float) -> str:
    """Formatea segundos como M:SS.ss."""
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins}:{rem:05.2f}"


@dataclass(slots=True)
class ClassReferenceEntry:
    """Mejor vuelta de referencia disponible para una clase dentro de una pista."""

    car_class: str
    best_lap_time_s: float
    source_vehicle: str
    models_count: int
    braking_zones_count: int
    file_path: Path


@dataclass(slots=True)
class TrackLibraryEntry:
    """Resumen de una pista cargada con telemetria por clase y estado de guia de voz."""

    track_name: str
    track_slug: str
    track_length_m: float
    guide_id: str | None
    has_guide: bool
    classes: dict[str, ClassReferenceEntry] = field(default_factory=dict)
    total_models: int = 0


def _read_lap_meta(path: Path) -> tuple[str, str, float, float] | None:
    """Lee solo metadatos livianos del JSON sin construir arreglos completos si es invalido."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        track_name = str(raw["track_name"]).strip()
        vehicle_name = str(raw["vehicle_name"]).strip()
        track_length_m = float(raw["track_length_m"])
        lap_time_s = float(raw["lap_time_s"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if not track_name or not vehicle_name or lap_time_s <= 10.0 or track_length_m < 100.0:
        return None
    return track_name, vehicle_name, track_length_m, lap_time_s


def track_matches_name(candidate_track_name: str, query_track_name: str, tracks_dir: Path = TRACKS_DIR) -> bool:
    """Compara si dos nombres de circuito refieren a la misma pista (por slug o guia)."""
    cand_slug = slugify_name(candidate_track_name)
    query_slug = slugify_name(query_track_name)
    if not cand_slug or not query_slug:
        return False
    if cand_slug == query_slug or cand_slug in query_slug or query_slug in cand_slug:
        return True
    if "monza" in cand_slug and "monza" in query_slug:
        return True
    g_cand = find_guide_for_track(candidate_track_name, tracks_dir)
    g_query = find_guide_for_track(query_track_name, tracks_dir)
    return g_cand is not None and g_query is not None and g_cand.track_id == g_query.track_id


def scan_loaded_tracks(
    reference_dir: Path = REFERENCE_LAPS_DIR,
    tracks_dir: Path = TRACKS_DIR,
) -> list[TrackLibraryEntry]:
    """Escanea las telemetrias IA/comunitarias guardadas y las agrupa por pista y clase."""
    comm_dir = reference_dir / "community"
    if not comm_dir.exists():
        return []

    grouped: dict[str, dict[str, object]] = {}
    for p in sorted(comm_dir.glob("*.json")):
        if p.name == "index.json":
            continue
        meta = _read_lap_meta(p)
        if meta is None:
            continue
        track_name, vehicle_name, track_length_m, lap_time_s = meta
        t_slug = slugify_name(track_name)
        bucket = grouped.get(t_slug)
        if bucket is None:
            bucket = {
                "track_name": track_name,
                "track_slug": t_slug,
                "track_length_m": track_length_m,
                "by_class": {},
            }
            grouped[t_slug] = bucket
        car_class = classify_vehicle_class(vehicle_name)
        by_class = bucket["by_class"]
        assert isinstance(by_class, dict)
        by_class.setdefault(car_class, []).append((lap_time_s, vehicle_name, p))

    entries: list[TrackLibraryEntry] = []
    for t_slug, bucket in grouped.items():
        track_name = str(bucket["track_name"])
        track_length_m = float(bucket["track_length_m"])
        by_class = bucket["by_class"]
        assert isinstance(by_class, dict)

        guide = find_guide_for_track(track_name, tracks_dir)
        classes_map: dict[str, ClassReferenceEntry] = {}
        total_models = 0
        for car_class in CAR_CLASSES:
            items = by_class.get(car_class)
            if not items:
                continue
            items.sort(key=lambda it: it[0])
            best_t, best_veh, best_path = items[0]
            try:
                best_ref = ReferenceLap.load(best_path)
                zones_n = len(detect_braking_zones(best_ref))
            except (OSError, KeyError, ValueError):
                zones_n = 0
            classes_map[car_class] = ClassReferenceEntry(
                car_class=car_class,
                best_lap_time_s=float(best_t),
                source_vehicle=str(best_veh),
                models_count=len(items),
                braking_zones_count=zones_n,
                file_path=best_path,
            )
            total_models += len(items)

        if not classes_map:
            continue
        entries.append(
            TrackLibraryEntry(
                track_name=track_name,
                track_slug=t_slug,
                track_length_m=track_length_m,
                guide_id=guide.track_id if guide is not None else None,
                has_guide=guide is not None,
                classes=classes_map,
                total_models=total_models,
            )
        )

    entries.sort(key=lambda e: e.track_name.lower())
    return entries


def find_best_class_lap(
    track_name: str,
    car_class: str,
    reference_dir: Path = REFERENCE_LAPS_DIR,
    tracks_dir: Path = TRACKS_DIR,
) -> tuple[ReferenceLap, str] | None:
    """Devuelve la mejor vuelta comunitaria para (pista, clase), o None si no existe."""
    entries = scan_loaded_tracks(reference_dir=reference_dir, tracks_dir=tracks_dir)
    for entry in entries:
        if track_matches_name(entry.track_name, track_name, tracks_dir=tracks_dir):
            cls_entry = entry.classes.get(car_class)
            if cls_entry is not None:
                ref = ReferenceLap.load(cls_entry.file_path)
                ref.source_label = f"IA LMU · {car_class}"
                return ref, car_class
    return None
