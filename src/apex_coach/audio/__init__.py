"""Motor de audio de baja latencia: beeps sinteticos y coach por voz."""

from .beeps import BrakingBeeper
from .voice_coach import VoiceCoach

__all__ = ["BrakingBeeper", "VoiceCoach"]
