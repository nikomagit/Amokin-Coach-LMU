"""Esquema de datos para guias de circuito."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

CueCategory = Literal["braking", "trail_braking", "line", "exit"]
LateralSide = Literal["left", "center", "right"]


@dataclass(frozen=True, slots=True)
class TrackCue:
    """Indicacion puntual anclada a una distancia exacta de la pista."""

    cue_id: str
    anchor_dist_m: float
    category: CueCategory
    corner_name: str
    spoken_text: str
    hud_text: str
    trigger_lead_m: float | None = None
    target_gear: int | None = None
    target_lateral: LateralSide | None = None


@dataclass
class TrackGuide:
    """Guia completa de un circuito con referencias de frenada y trazado."""

    track_id: str
    track_names: list[str]
    track_length_m: float
    cues: list[TrackCue] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict) -> TrackGuide:
        cues = [
            TrackCue(
                cue_id=str(item["cue_id"]),
                anchor_dist_m=float(item["anchor_dist_m"]),
                category=item.get("category", "braking"),
                corner_name=str(item.get("corner_name", "")),
                spoken_text=str(item["spoken_text"]),
                hud_text=str(item.get("hud_text", item["spoken_text"])),
                trigger_lead_m=(
                    float(item["trigger_lead_m"])
                    if item.get("trigger_lead_m") is not None
                    else None
                ),
                target_gear=(
                    int(item["target_gear"])
                    if item.get("target_gear") is not None
                    else None
                ),
                target_lateral=item.get("target_lateral"),
            )
            for item in raw.get("cues", [])
        ]
        cues.sort(key=lambda c: c.anchor_dist_m)
        return cls(
            track_id=str(raw["track_id"]),
            track_names=[str(n) for n in raw.get("track_names", [raw["track_id"]])],
            track_length_m=float(raw["track_length_m"]),
            cues=cues,
        )

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "track_names": self.track_names,
            "track_length_m": self.track_length_m,
            "cues": [asdict(c) for c in self.cues],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> TrackGuide:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
