"""Cargador de guias de circuito desde data/tracks/*.json."""

from __future__ import annotations

from pathlib import Path

from ..config import TRACKS_DIR
from .schema import TrackGuide


def load_all_guides(tracks_dir: Path = TRACKS_DIR) -> list[TrackGuide]:
    """Carga todas las guias JSON disponibles en la carpeta de circuitos."""
    if not tracks_dir.exists():
        return []
    guides: list[TrackGuide] = []
    for path in sorted(tracks_dir.glob("*.json")):
        try:
            guides.append(TrackGuide.load(path))
        except (OSError, KeyError, ValueError):
            continue
    return guides


def find_guide_for_track(
    track_name: str,
    tracks_dir: Path = TRACKS_DIR,
) -> TrackGuide | None:
    """Busca la guia cuyo nombre o alias coincida con el circuito reportado por LMU."""
    query = track_name.strip().lower()
    if not query:
        return None

    guides = load_all_guides(tracks_dir)
    # Coincidencia exacta primero
    for guide in guides:
        for alias in guide.track_names:
            if alias.strip().lower() == query or guide.track_id.lower() == query:
                return guide

    # Coincidencia por subcadena
    for guide in guides:
        for alias in guide.track_names:
            low_alias = alias.strip().lower()
            if low_alias in query or query in low_alias:
                return guide
    return None
