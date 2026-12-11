"""Proveedor de telemetria en vivo para Le Mans Ultimate via Shared Memory."""

from __future__ import annotations

import ctypes
import math
import sys
import time

from pyLMUSharedMemory import lmu_data, lmu_mmap

from .base import TelemetryProvider
from .models import TelemetryFrame

_FILE_MAP_READ = 0x0004


def _decode_cstr(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw.strip("\x00 ")
    return raw.decode("utf-8", errors="ignore").split("\x00", 1)[0].strip()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class LMUProvider(TelemetryProvider):
    """Lee telemetria en tiempo real de Le Mans Ultimate usando LMU_Data."""

    def __init__(self, invert_lateral: bool = False) -> None:
        self._invert_lateral = invert_lateral
        self._mmap: lmu_mmap.MMapControl | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @staticmethod
    def _lmu_mmap_exists() -> bool:
        """Verifica en Windows si el bloque LMU_Data ya fue creado por el juego."""
        if sys.platform != "win32":
            from pathlib import Path

            return Path(f"/dev/shm/{lmu_data.LMUConstants.LMU_SHARED_MEMORY_FILE}").exists()

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenFileMappingW(
            _FILE_MAP_READ,
            False,
            lmu_data.LMUConstants.LMU_SHARED_MEMORY_FILE,
        )
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True

    def connect(self) -> bool:
        if self._connected and self._mmap is not None:
            return True
        if not self._lmu_mmap_exists():
            self._connected = False
            return False

        try:
            ctrl = lmu_mmap.MMapControl(
                lmu_data.LMUConstants.LMU_SHARED_MEMORY_FILE,
                lmu_data.LMUObjectOut,
            )
            ctrl.create(access_mode=0)
            self._mmap = ctrl
            self._connected = True
            return True
        except OSError:
            self._mmap = None
            self._connected = False
            return False

    def _find_scoring_for_slot(
        self,
        data: lmu_data.LMUObjectOut,
        idx_hint: int,
        slot_id: int,
        require_player: bool = False,
    ) -> lmu_data.LMUVehicleScoring | None:
        num_vehicles = max(0, min(int(data.scoring.scoringInfo.mNumVehicles), 104))
        if 0 <= idx_hint < num_vehicles:
            candidate = data.scoring.vehScoringInfo[idx_hint]
            if candidate.mID == slot_id or (require_player and candidate.mIsPlayer):
                return candidate
        for idx in range(num_vehicles):
            candidate = data.scoring.vehScoringInfo[idx]
            if candidate.mID == slot_id or (require_player and candidate.mIsPlayer):
                return candidate
        return None

    def _build_vehicle_frame(
        self,
        data: lmu_data.LMUObjectOut,
        veh_idx: int,
        now_ts: float,
        require_player: bool = False,
    ) -> TelemetryFrame:
        telem = data.telemetry.telemInfo[veh_idx]
        scoring_info = data.scoring.scoringInfo
        veh_scoring = self._find_scoring_for_slot(
            data,
            veh_idx,
            int(telem.mID),
            require_player=require_player,
        )

        vx = float(telem.mLocalVel.x)
        vy = float(telem.mLocalVel.y)
        vz = float(telem.mLocalVel.z)
        speed_ms = math.sqrt(vx * vx + vy * vy + vz * vz)
        speed_kmh = speed_ms * 3.6

        # En vehiculos de IA a veces mFilteredBrake/Throttle viene poblado si mUnfiltered esta en 0
        raw_brk = float(telem.mUnfilteredBrake) or float(telem.mFilteredBrake)
        raw_thr = float(telem.mUnfilteredThrottle) or float(telem.mFilteredThrottle)
        raw_str = float(telem.mUnfilteredSteering) or float(telem.mFilteredSteering)
        brake = _clamp(raw_brk, 0.0, 1.0)
        throttle = _clamp(raw_thr, 0.0, 1.0)
        steering = _clamp(raw_str, -1.0, 1.0)
        clutch = _clamp(float(telem.mUnfilteredClutch), 0.0, 1.0)

        # Deteccion de bloqueo delantero comparando velocidad tangencial de rueda vs suelo
        wheel_lock_front = False
        if speed_ms > 8.0 and brake > 0.12:
            for wheel_idx in (0, 1):
                wheel = telem.mWheels[wheel_idx]
                radius_m = max(0.20, float(wheel.mStaticUndeflectedRadius) / 100.0)
                wheel_speed = abs(float(wheel.mRotation)) * radius_m
                if wheel_speed < speed_ms * 0.65 or float(wheel.mGripFract) < 0.45:
                    wheel_lock_front = True
                    break

        track_length_m = max(1.0, float(scoring_info.mLapDist))
        lap_dist_m = 0.0
        path_lateral_m = 0.0
        track_edge_m = 6.0
        in_pits = False
        lap_time_s = max(0.0, float(telem.mElapsedTime) - float(telem.mLapStartET))

        if veh_scoring is not None:
            lap_dist_m = float(veh_scoring.mLapDist) % track_length_m
            path_lateral_m = float(veh_scoring.mPathLateral)
            track_edge_m = abs(float(veh_scoring.mTrackEdge))
            in_pits = bool(veh_scoring.mInPits)

        denom = max(track_edge_m, 1.0)
        lateral_norm = _clamp(path_lateral_m / denom, -1.2, 1.2)
        if self._invert_lateral:
            lateral_norm = -lateral_norm

        track_name = _decode_cstr(telem.mTrackName) or _decode_cstr(scoring_info.mTrackName)
        vehicle_name = _decode_cstr(telem.mVehicleModel) or _decode_cstr(telem.mVehicleName)

        return TelemetryFrame(
            timestamp=now_ts,
            sim_name="LMU",
            connected=True,
            in_realtime=bool(scoring_info.mInRealtime),
            track_name=track_name,
            vehicle_name=vehicle_name,
            track_length_m=track_length_m,
            lap_number=int(telem.mLapNumber),
            lap_dist_m=lap_dist_m,
            lap_time_s=lap_time_s,
            lap_invalidated=bool(telem.mLapInvalidated),
            in_pits=in_pits,
            speed_ms=speed_ms,
            speed_kmh=speed_kmh,
            gear=int(telem.mGear),
            rpm=float(telem.mEngineRPM),
            max_rpm=max(1.0, float(telem.mEngineMaxRPM)),
            throttle=throttle,
            brake=brake,
            steering=steering,
            clutch=clutch,
            abs_active=bool(telem.mABSActive),
            tc_active=bool(telem.mTCActive),
            wheel_lock_front=wheel_lock_front,
            path_lateral_m=path_lateral_m,
            track_edge_m=track_edge_m,
            lateral_norm=lateral_norm,
            delta_best_s=float(telem.mDeltaBest),
        )

    def read(self) -> TelemetryFrame | None:
        if not self._connected or self._mmap is None:
            if not self.connect():
                return None

        assert self._mmap is not None
        if not self._lmu_mmap_exists():
            self.close()
            return None

        try:
            self._mmap.update()
            data = self._mmap.data
        except (OSError, BufferError, ValueError):
            self.close()
            return None

        if data is None or int(data.generic.gameVersion) <= 0:
            return None

        now_ts = time.monotonic()
        if not data.telemetry.playerHasVehicle:
            scoring = data.scoring.scoringInfo
            return TelemetryFrame(
                timestamp=now_ts,
                sim_name="LMU",
                connected=True,
                in_realtime=bool(scoring.mInRealtime),
                track_name=_decode_cstr(scoring.mTrackName),
                vehicle_name="",
                track_length_m=max(0.0, float(scoring.mLapDist)),
                lap_number=0,
                lap_dist_m=0.0,
                lap_time_s=0.0,
                lap_invalidated=False,
                in_pits=True,
                speed_ms=0.0,
                speed_kmh=0.0,
                gear=0,
                rpm=0.0,
                max_rpm=0.0,
                throttle=0.0,
                brake=0.0,
                steering=0.0,
                clutch=0.0,
                abs_active=False,
                tc_active=False,
                wheel_lock_front=False,
                path_lateral_m=0.0,
                track_edge_m=0.0,
                lateral_norm=0.0,
                delta_best_s=0.0,
            )

        player_idx = int(data.telemetry.playerVehicleIdx)
        if not (0 <= player_idx < 104):
            return None
        return self._build_vehicle_frame(data, player_idx, now_ts, require_player=True)

    def read_all_vehicles(self, include_player: bool = False) -> list[tuple[int, TelemetryFrame]]:
        """Lee telemetria de vehiculos activos usando el ultimo snapshot de memoria."""
        if not self._connected or self._mmap is None or self._mmap.data is None:
            return []
        data = self._mmap.data
        if int(data.generic.gameVersion) <= 0:
            return []

        active = max(0, min(int(data.telemetry.activeVehicles), 104))
        player_idx = int(data.telemetry.playerVehicleIdx) if data.telemetry.playerHasVehicle else -1
        now_ts = time.monotonic()
        out: list[tuple[int, TelemetryFrame]] = []
        for idx in range(active):
            if not include_player and idx == player_idx:
                continue
            telem = data.telemetry.telemInfo[idx]
            slot_id = int(telem.mID)
            if slot_id < 0:
                continue
            is_player = idx == player_idx
            out.append(
                (slot_id, self._build_vehicle_frame(data, idx, now_ts, require_player=is_player))
            )
        return out

    def close(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except (OSError, BufferError):
                pass
        self._mmap = None
        self._connected = False
