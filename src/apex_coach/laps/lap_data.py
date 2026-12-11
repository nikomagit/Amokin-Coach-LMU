"""Modelos y resampling de vueltas de referencia a grilla uniforme de 1 metro."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class LapSample:
    """Muestra puntual de telemetria dentro de una vuelta."""

    lap_dist_m: float
    speed_ms: float
    throttle: float
    brake: float
    steering: float
    gear: int
    lateral_norm: float
    lap_time_s: float


def slugify_name(name: str) -> str:
    """Convierte nombres de circuito o auto en un slug seguro para archivos."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unknown"


def has_continuous_lap_coverage(samples: list[LapSample], track_length_m: float) -> bool:
    """Verifica que las muestras cubran la vuelta de forma continua sin huecos por wrap/teletransporte."""
    if len(samples) < 40 or track_length_m < 100.0:
        return False

    dists = np.sort(np.fromiter((s.lap_dist_m % track_length_m for s in samples), dtype=np.float64))
    min_d = float(dists[0])
    max_d = float(dists[-1])
    if (max_d - min_d) < track_length_m * 0.90 or min_d > 150.0 or max_d < track_length_m - 150.0:
        return False

    max_allowed_gap = max(160.0, track_length_m * 0.045)
    if float(np.max(np.diff(dists))) > max_allowed_gap:
        return False

    bins = np.clip(np.floor((dists / track_length_m) * 20.0).astype(np.int32), 0, 19)
    if len(np.unique(bins)) < 19:
        return False

    return True


class ReferenceLap:
    """Vuelta de referencia remuestreada cada 1 metro para busqueda O(1)."""

    def __init__(
        self,
        track_name: str,
        vehicle_name: str,
        track_length_m: float,
        lap_time_s: float,
        speed_ms: np.ndarray,
        throttle: np.ndarray,
        brake: np.ndarray,
        steering: np.ndarray,
        gear: np.ndarray,
        lateral_norm: np.ndarray,
        source_label: str = "PB",
    ) -> None:
        self.track_name = track_name
        self.vehicle_name = vehicle_name
        self.track_length_m = float(track_length_m)
        self.lap_time_s = float(lap_time_s)
        self.source_label = source_label

        self.speed_ms = np.asarray(speed_ms, dtype=np.float32)
        self.throttle = np.asarray(throttle, dtype=np.float32)
        self.brake = np.asarray(brake, dtype=np.float32)
        self.steering = np.asarray(steering, dtype=np.float32)
        self.gear = np.asarray(gear, dtype=np.int16)
        self.lateral_norm = np.asarray(lateral_norm, dtype=np.float32)
        self.grid_len = len(self.speed_ms)

    @classmethod
    def from_samples(
        cls,
        track_name: str,
        vehicle_name: str,
        track_length_m: float,
        lap_time_s: float,
        samples: list[LapSample],
        source_label: str = "PB",
    ) -> ReferenceLap:
        """Construye una vuelta uniforme de 1 metro a partir de muestras crudas."""
        if len(samples) < 20:
            raise ValueError("Se necesitan al menos 20 muestras para construir ReferenceLap")

        length_int = max(100, int(round(track_length_m)))
        ordered = sorted(samples, key=lambda s: s.lap_dist_m)

        # Elimina distancias duplicadas promediando/quedandonos con orden monotono
        dists = np.array([s.lap_dist_m % track_length_m for s in ordered], dtype=np.float64)
        unique_mask = np.concatenate(([True], np.diff(dists) > 0.05))
        dists = dists[unique_mask]
        filtered = [s for s, keep in zip(ordered, unique_mask) if keep]

        if len(dists) < 10:
            raise ValueError("Muestras insuficientes tras deduplicar distancias")

        # Extension periodica en ambos extremos para interpolar suave sobre meta (S/F)
        ext_dists = np.concatenate((dists - track_length_m, dists, dists + track_length_m))

        def _interp(values: list[float]) -> np.ndarray:
            arr = np.asarray(values, dtype=np.float64)
            ext = np.concatenate((arr, arr, arr))
            target = np.arange(length_int, dtype=np.float64)
            return np.interp(target, ext_dists, ext).astype(np.float32)

        speed_arr = _interp([s.speed_ms for s in filtered])
        thr_arr = np.clip(_interp([s.throttle for s in filtered]), 0.0, 1.0)
        brk_arr = np.clip(_interp([s.brake for s in filtered]), 0.0, 1.0)
        str_arr = np.clip(_interp([s.steering for s in filtered]), -1.0, 1.0)
        lat_arr = np.clip(_interp([s.lateral_norm for s in filtered]), -1.2, 1.2)

        # Para marcha usamos vecino mas cercano sobre la grilla
        gear_raw = np.asarray([s.gear for s in filtered], dtype=np.float64)
        ext_gear = np.concatenate((gear_raw, gear_raw, gear_raw))
        target = np.arange(length_int, dtype=np.float64)
        gear_arr = np.rint(np.interp(target, ext_dists, ext_gear)).astype(np.int16)

        return cls(
            track_name=track_name,
            vehicle_name=vehicle_name,
            track_length_m=float(track_length_m),
            lap_time_s=lap_time_s,
            speed_ms=speed_arr,
            throttle=thr_arr,
            brake=brk_arr,
            steering=str_arr,
            gear=gear_arr,
            lateral_norm=lat_arr,
            source_label=source_label,
        )

    def _index_at(self, dist_m: float) -> int:
        return int(dist_m % self.grid_len)

    def sample_at(self, dist_m: float) -> tuple[float, float, float, int, float]:
        """Devuelve (speed_ms, throttle, brake, gear, lateral_norm) en dist_m."""
        idx = self._index_at(dist_m)
        return (
            float(self.speed_ms[idx]),
            float(self.throttle[idx]),
            float(self.brake[idx]),
            int(self.gear[idx]),
            float(self.lateral_norm[idx]),
        )

    def slice_ahead(
        self,
        current_dist_m: float,
        current_speed_ms: float,
        lookahead_seconds: float,
        num_points: int = 80,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Proyecta (brake, throttle, dists_m) hacia adelante con wrap-around en meta."""
        effective_speed = max(current_speed_ms, 18.0)
        span_m = effective_speed * max(0.5, lookahead_seconds)
        offsets = np.linspace(0.0, span_m, num_points, dtype=np.float64)
        dists = (current_dist_m + offsets) % self.grid_len
        indices = np.rint(dists).astype(np.int32) % self.grid_len
        return self.brake[indices], self.throttle[indices], dists

    def to_dict(self) -> dict:
        """Serializa la vuelta a un diccionario apto para JSON."""
        return {
            "track_name": self.track_name,
            "vehicle_name": self.vehicle_name,
            "track_length_m": self.track_length_m,
            "lap_time_s": self.lap_time_s,
            "source_label": self.source_label,
            "speed_ms": np.round(self.speed_ms, 3).tolist(),
            "throttle": np.round(self.throttle, 4).tolist(),
            "brake": np.round(self.brake, 4).tolist(),
            "steering": np.round(self.steering, 4).tolist(),
            "gear": self.gear.tolist(),
            "lateral_norm": np.round(self.lateral_norm, 4).tolist(),
        }

    def save(self, path: Path) -> None:
        """Guarda la vuelta en disco como JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ReferenceLap:
        """Carga una vuelta de referencia desde un archivo JSON."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            track_name=str(raw["track_name"]),
            vehicle_name=str(raw.get("vehicle_name", "Unknown")),
            track_length_m=float(raw["track_length_m"]),
            lap_time_s=float(raw["lap_time_s"]),
            speed_ms=np.asarray(raw["speed_ms"], dtype=np.float32),
            throttle=np.asarray(raw["throttle"], dtype=np.float32),
            brake=np.asarray(raw["brake"], dtype=np.float32),
            steering=np.asarray(raw.get("steering", np.zeros(len(raw["speed_ms"]))), dtype=np.float32),
            gear=np.asarray(raw.get("gear", np.full(len(raw["speed_ms"]), 3)), dtype=np.int16),
            lateral_norm=np.asarray(raw.get("lateral_norm", np.zeros(len(raw["speed_ms"]))), dtype=np.float32),
            source_label=str(raw.get("source_label", "PB")),
        )


def samples_to_dicts(samples: list[LapSample]) -> list[dict]:
    """Convierte muestras a diccionarios simples (para depuracion o exportacion)."""
    return [asdict(s) for s in samples]
