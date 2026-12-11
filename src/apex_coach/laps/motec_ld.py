"""Lector binario puro Python para archivos MoTeC (.ld)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HEAD_FMT = "<I4xII20xI24xHHHI8sHHI4x16s16x16s16x64s64s64s4x64s"
_CHAN_FMT = "<IIIIHHHHhhhh32s8s12s"


def _decode_cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("latin-1", errors="ignore").strip()


@dataclass(frozen=True, slots=True)
class MoTeCChannel:
    """Canal individual decodificado de un archivo .ld."""

    name: str
    short_name: str
    unit: str
    frequency: float
    data: np.ndarray


@dataclass(frozen=True, slots=True)
class MoTeCLog:
    """Contenido completo de un archivo MoTeC .ld."""

    driver: str
    vehicle: str
    venue: str
    channels: dict[str, MoTeCChannel]


def _decode_channel_array(
    raw_bytes: bytes,
    n_data: int,
    dt_a: int,
    dt_b: int,
    shift: int,
    mul: int,
    scale: int,
    dec_places: int,
) -> np.ndarray:
    """Decodifica el buffer binario segun tipo y factores de escala MoTeC."""
    if dt_b == 4 and dt_a == 7:
        arr = np.frombuffer(raw_bytes, dtype="<f4", count=n_data).astype(np.float64)
        return arr
    if dt_b == 2 and dt_a == 7:
        arr = np.frombuffer(raw_bytes, dtype="<f2", count=n_data).astype(np.float64)
        return arr

    # Tipos enteros escalados (ej. int16 / int32)
    if dt_b == 4:
        raw_arr = np.frombuffer(raw_bytes, dtype="<i4", count=n_data).astype(np.float64)
    elif dt_b == 2:
        raw_arr = np.frombuffer(raw_bytes, dtype="<i2", count=n_data).astype(np.float64)
    elif dt_b == 1:
        raw_arr = np.frombuffer(raw_bytes, dtype="<i1", count=n_data).astype(np.float64)
    else:
        raw_arr = np.frombuffer(raw_bytes, dtype="<f4", count=n_data).astype(np.float64)
        return arr_safe(raw_arr)

    scale_val = float(scale) if scale != 0 else 1.0
    mul_val = float(mul) if mul != 0 else 1.0
    dec_div = 10.0 ** float(dec_places) if dec_places else 1.0
    return (raw_arr / scale_val * mul_val) / dec_div + float(shift)


def arr_safe(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def parse_motec_ld(path: Path) -> MoTeCLog:
    """Lee encabezados y canales de un archivo binario MoTeC (.ld)."""
    head_size = struct.calcsize(_HEAD_FMT)
    chan_size = struct.calcsize(_CHAN_FMT)

    with path.open("rb") as fh:
        head_raw = fh.read(head_size)
        if len(head_raw) < head_size:
            raise ValueError(f"Archivo .ld invalido o truncado: {path}")

        head = struct.unpack(_HEAD_FMT, head_raw)
        chann_meta_ptr = head[1]
        num_channs = head[11]
        driver = _decode_cstr(head[14])
        vehicle = _decode_cstr(head[15])
        venue = _decode_cstr(head[16])

        channels: dict[str, MoTeCChannel] = {}
        ptr = chann_meta_ptr
        visited: set[int] = set()
        limit = max(num_channs, 256)

        while ptr != 0 and ptr not in visited and len(channels) < limit:
            visited.add(ptr)
            fh.seek(ptr)
            c_raw = fh.read(chan_size)
            if len(c_raw) < chan_size:
                break

            (
                _prev_addr,
                next_addr,
                data_ptr,
                n_data,
                _unk,
                dt_a,
                dt_b,
                freq,
                shift,
                mul,
                scale,
                dec_places,
                name_b,
                short_b,
                unit_b,
            ) = struct.unpack(_CHAN_FMT, c_raw)

            name = _decode_cstr(name_b)
            short_name = _decode_cstr(short_b)
            unit = _decode_cstr(unit_b)

            if n_data > 0 and data_ptr > 0 and dt_b in (1, 2, 4):
                fh.seek(data_ptr)
                byte_len = n_data * dt_b
                buf = fh.read(byte_len)
                actual_n = len(buf) // dt_b
                if actual_n > 0:
                    data = _decode_channel_array(
                        buf[: actual_n * dt_b],
                        actual_n,
                        dt_a,
                        dt_b,
                        shift,
                        mul,
                        scale,
                        dec_places,
                    )
                    if name:
                        channels[name] = MoTeCChannel(
                            name=name,
                            short_name=short_name,
                            unit=unit,
                            frequency=float(max(1, freq)),
                            data=arr_safe(data),
                        )

            ptr = next_addr

    if not channels:
        raise ValueError(f"No se pudieron decodificar canales en el archivo .ld: {path}")

    return MoTeCLog(driver=driver, vehicle=vehicle, venue=venue, channels=channels)
