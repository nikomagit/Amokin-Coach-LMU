"""Beeps sinteticos de cuenta regresiva para clavar el punto de frenada."""

from __future__ import annotations

import io
import logging
import wave

import numpy as np
import pygame

logger = logging.getLogger(__name__)


def ensure_mixer_initialized() -> bool:
    """Inicializa pygame.mixer de forma segura; devuelve False si no hay audio."""
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        if pygame.mixer.get_num_channels() < 4:
            pygame.mixer.set_num_channels(4)
        return True
    except pygame.error as exc:
        logger.warning("No se pudo inicializar dispositivo de audio: %s", exc)
        return False


def _synthesize_tone_wav(freq_hz: float, duration_ms: int, sample_rate: int = 44100) -> bytes:
    """Genera un tono senoidal limpio con envolvente anti-click en memoria."""
    n_samples = max(64, int(sample_rate * duration_ms / 1000.0))
    t = np.linspace(0.0, duration_ms / 1000.0, n_samples, endpoint=False)
    signal = np.sin(2.0 * np.pi * freq_hz * t)

    fade_len = max(16, int(n_samples * 0.15))
    env = np.ones(n_samples, dtype=np.float64)
    env[:fade_len] = np.linspace(0.0, 1.0, fade_len)
    env[-fade_len:] = np.linspace(1.0, 0.0, fade_len)

    pcm = np.clip(signal * env * 0.80 * 32767.0, -32767.0, 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class BrakingBeeper:
    """Reproduce 3 ticks de aproximacion y 1 tono agudo de frenada en Channel(1)."""

    def __init__(self, enabled: bool = True, volume: float = 0.55) -> None:
        self.enabled = enabled
        self.volume = max(0.0, min(1.0, volume))
        self._sounds: list[pygame.mixer.Sound] = []
        self._channel: pygame.mixer.Channel | None = None
        if enabled:
            self._init_sounds()

    def _init_sounds(self) -> None:
        if not ensure_mixer_initialized():
            return
        try:
            specs = [
                (620.0, 50),   # 1.5s
                (680.0, 50),   # 1.0s
                (760.0, 55),   # 0.5s
                (1080.0, 115), # 0.0s -> FRENA
            ]
            self._sounds = [
                pygame.mixer.Sound(file=io.BytesIO(_synthesize_tone_wav(freq, dur)))
                for freq, dur in specs
            ]
            self._channel = pygame.mixer.Channel(1)
            self._apply_volume()
        except pygame.error as exc:
            logger.warning("Error creando tonos de frenada: %s", exc)
            self._sounds = []
            self._channel = None

    def _apply_volume(self) -> None:
        for snd in self._sounds:
            snd.set_volume(self.volume)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if enabled and not self._sounds:
            self._init_sounds()

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.0, volume))
        self._apply_volume()

    def play_step(self, step: int) -> bool:
        """Reproduce el paso 0..3 de cuenta regresiva. Devuelve True si sono."""
        if not self.enabled or self._channel is None or not (0 <= step < len(self._sounds)):
            return False
        try:
            self._channel.play(self._sounds[step])
            return True
        except pygame.error:
            return False
