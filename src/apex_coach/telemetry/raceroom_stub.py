"""Esqueleto de proveedor para RaceRoom Racing Experience ($R3E Shared Memory)."""

from __future__ import annotations

from .base import TelemetryProvider
from .models import TelemetryFrame


class RaceRoomProvider(TelemetryProvider):
    """Adaptador reservado para la Fase 3 (RaceRoom Racing Experience via $R3E)."""

    @property
    def is_connected(self) -> bool:
        return False

    def connect(self) -> bool:
        raise NotImplementedError(
            "El soporte para RaceRoom ($R3E) se implementara en la siguiente fase. "
            "Usa LMUProvider o MockMonzaProvider por ahora."
        )

    def read(self) -> TelemetryFrame | None:
        return None

    def close(self) -> None:
        return None
