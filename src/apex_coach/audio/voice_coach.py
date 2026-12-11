"""Coach por voz en espanol usando Edge-TTS con cache local en disco."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import queue
import threading
import time
from pathlib import Path

import edge_tts
import pygame

from ..config import AUDIO_CACHE_DIR
from .beeps import ensure_mixer_initialized

logger = logging.getLogger(__name__)


class VoiceCoach:
    """Sintetiza y reproduce indicaciones de frenada y trazado sin bloquear el hilo UI."""

    def __init__(
        self,
        enabled: bool = True,
        volume: float = 0.85,
        voice_name: str = "es-ES-AlvaroNeural",
        cache_dir: Path = AUDIO_CACHE_DIR,
    ) -> None:
        self.enabled = enabled
        self.volume = max(0.0, min(1.0, volume))
        self.voice_name = voice_name
        self.cache_dir = cache_dir
        self._channel: pygame.mixer.Channel | None = None
        self._mixer_ready = False

        self._queue: queue.Queue[tuple[str, int, bool]] = queue.Queue()
        self._last_spoken_at: dict[str, float] = {}
        self._last_any_speech_at = 0.0
        self._current_priority = 0
        self._warned_tts_error = False

        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)

        if self.enabled:
            self._init_mixer()
        self._worker.start()

    def _init_mixer(self) -> None:
        if ensure_mixer_initialized():
            try:
                self._channel = pygame.mixer.Channel(0)
                self._channel.set_volume(self.volume)
                self._mixer_ready = True
            except pygame.error as exc:
                logger.warning("No se pudo reservar Channel(0) para voz: %s", exc)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if enabled and not self._mixer_ready:
            self._init_mixer()

    def set_volume(self, volume: float) -> None:
        self.volume = max(0.0, min(1.0, volume))
        if self._channel is not None:
            self._channel.set_volume(self.volume)

    def _cache_path(self, text: str) -> Path:
        digest = hashlib.sha256(f"{self.voice_name}:{text}".encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{digest}.mp3"

    def speak(
        self,
        text: str,
        priority: int = 1,
        cooldown_s: float = 2.5,
    ) -> bool:
        """Encola una frase para reproducirse sin bloquear. Devuelve True si se acepto."""
        clean = text.strip()
        if not self.enabled or not clean:
            return False

        now = time.monotonic()
        if now - self._last_spoken_at.get(clean, 0.0) < cooldown_s:
            return False
        if priority < 2 and now - self._last_any_speech_at < 1.2:
            return False

        self._last_spoken_at[clean] = now
        self._last_any_speech_at = now
        self._queue.put((clean, priority, True))
        return True

    def prewarm(self, phrases: list[str]) -> None:
        """Pre-genera audios en cache en segundo plano para latencia cero en pista."""
        for phrase in phrases:
            clean = phrase.strip()
            if clean and not self._cache_path(clean).exists():
                self._queue.put((clean, 0, False))

    def _synthesize_sync(self, text: str, dest: Path) -> bool:
        if dest.exists() and dest.stat().st_size > 0:
            return True
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        try:
            async def _save() -> None:
                comm = edge_tts.Communicate(text, self.voice_name)
                await comm.save(str(tmp))

            asyncio.run(_save())
            if tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dest)
                return True
        except Exception as exc:
            if not self._warned_tts_error:
                logger.warning("Edge-TTS no disponible (modo sin red o error TTS): %s", exc)
                self._warned_tts_error = True
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return False

    def _run_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                text, priority, should_play = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if not should_play:
                self._synthesize_sync(text, self._cache_path(text))
                continue

            if not self.enabled:
                continue

            mp3_path = self._cache_path(text)
            if not self._synthesize_sync(text, mp3_path):
                continue

            if not self._mixer_ready:
                self._init_mixer()
            if self._channel is None:
                continue

            try:
                if self._channel.get_busy():
                    if priority <= self._current_priority:
                        continue
                    self._channel.stop()
                snd = pygame.mixer.Sound(str(mp3_path))
                snd.set_volume(self.volume)
                self._current_priority = priority
                self._channel.play(snd)
            except pygame.error as exc:
                logger.warning("Error reproduciendo audio %s: %s", mp3_path.name, exc)

    def close(self) -> None:
        self._stop_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.0)
