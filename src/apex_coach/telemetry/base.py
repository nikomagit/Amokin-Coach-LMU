"""Interfaz base para proveedores de telemetria de simuladores."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .models import TelemetryFrame


class TelemetryProvider(ABC):
    """Contrato comun para lectores de telemetria (LMU, Mock, RaceRoom)."""

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Indica si el proveedor tiene conexion activa con el simulador."""

    @abstractmethod
    def connect(self) -> bool:
        """Intenta conectar con el origen de telemetria."""

    @abstractmethod
    def read(self) -> TelemetryFrame | None:
        """Lee la ultima instantanea disponible o None si no esta conectado."""

    @abstractmethod
    def close(self) -> None:
        """Libera handles y recursos asociados al proveedor."""
