"""Pruebas de LMUProvider, structs pyLMUSharedMemory y smoke test offscreen de UI."""

from __future__ import annotations

import ctypes
import os

from PySide6.QtWidgets import QApplication

from apex_coach.audio.beeps import BrakingBeeper
from apex_coach.audio.voice_coach import VoiceCoach
from apex_coach.config import DEFAULT_CONFIG_PATH, AppConfig
from apex_coach.engine.coach_engine import CoachEngine
from apex_coach.telemetry.lmu_provider import LMUProvider
from apex_coach.telemetry.mock_provider import MockMonzaProvider
from apex_coach.ui.control_panel import ControlPanelWindow
from apex_coach.ui.overlay import ApexOverlayWindow
from pyLMUSharedMemory import lmu_data


def test_pylmu_struct_size_matches_sdk() -> None:
    assert ctypes.sizeof(lmu_data.LMUObjectOut) == 324820


def test_lmu_provider_disconnected_graceful() -> None:
    provider = LMUProvider()
    if not provider.connect():
        assert provider.is_connected is False
        assert provider.read() is None
    provider.close()


def test_ui_offscreen_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])

    cfg = AppConfig(enable_beeps=False, enable_voice=False)
    beeper = BrakingBeeper(enabled=False)
    voice = VoiceCoach(enabled=False)
    engine = CoachEngine(config=cfg, beeper=beeper, voice_coach=voice)

    overlay = ApexOverlayWindow(config=cfg)
    panel = ControlPanelWindow(
        config=cfg,
        engine=engine,
        overlay=overlay,
        initial_mode="demo",
        config_path=None,
    )

    mock = MockMonzaProvider()
    mock.connect()
    frame = mock.read()
    snap = engine.update(frame)
    overlay.update_snapshot(snap)
    overlay.repaint()
    overlay.set_size(840, 275)
    overlay.repaint()
    assert overlay.width() == 840
    assert overlay.height() == 275
    app.processEvents()

    assert snap.connected is True
    assert snap.sim_name == "DEMO"

    panel.close()
    mock.close()

    if DEFAULT_CONFIG_PATH.exists():
        saved = AppConfig.load(DEFAULT_CONFIG_PATH)
        assert saved.enable_beeps is True
        assert saved.enable_voice is True
