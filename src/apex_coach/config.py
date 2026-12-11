"""Configuracion persistente de Apex Coach."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
TRACKS_DIR = DATA_DIR / "tracks"
REFERENCE_LAPS_DIR = DATA_DIR / "reference_laps"
COMMUNITY_LAPS_DIR = REFERENCE_LAPS_DIR / "community"
AUDIO_CACHE_DIR = DATA_DIR / "audio_cache"
DEFAULT_CONFIG_PATH = DATA_DIR / "config.json"


@dataclass
class AppConfig:
    """Parametros configurables del overlay, telemetria y audio."""

    overlay_x: int = 80
    overlay_y: int = 80
    overlay_width: int = 640
    overlay_height: int = 210
    overlay_locked: bool = False
    overlay_opacity: float = 0.88

    lookahead_seconds: float = 2.5
    history_seconds: float = 3.0

    enable_beeps: bool = True
    enable_voice: bool = True
    beep_volume: float = 0.55
    voice_volume: float = 0.85

    voice_name: str = "es-ES-AlvaroNeural"
    cue_lead_seconds: float = 3.2
    invert_lateral: bool = False
    lock_reference: bool = False
    preferred_class: str = "auto"
    reference_lap_path: str = ""
    capture_rival_laps: bool = True

    @classmethod
    def load(cls, path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
        """Carga configuracion desde JSON o devuelve valores por defecto."""
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)

    def save(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        """Guarda configuracion en disco en formato JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
