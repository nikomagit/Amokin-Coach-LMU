"""Generador opcional de guias de circuito en espanol usando Gemini API."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from ..config import TRACKS_DIR
from ..laps.lap_data import slugify_name
from .schema import TrackGuide


def generate_track_guide_with_gemini(
    track_name: str,
    track_length_m: float = 5500.0,
    output_dir: Path = TRACKS_DIR,
    model: str | None = None,
) -> tuple[TrackGuide, Path]:
    """Genera y guarda un TrackGuide JSON en espanol con referencias de frenada y trazado."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Falta GEMINI_API_KEY en tu archivo .env. "
            "Crea una clave gratuita en https://aistudio.google.com/apikey "
            "y agregala a .env (copiando .env.example)."
        )

    selected_model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    prompt = (
        f"Eres un ingeniero de pista y coach profesional de simracing (GT3 / Hypercar en Le Mans Ultimate). "
        f"Genera una guia tecnica precisa en ESPANOL para el circuito '{track_name}' "
        f"(longitud aproximada: {track_length_m:.0f} m). "
        "Necesito entre 8 y 14 cues ordenados por anchor_dist_m (metros desde la linea de meta). "
        "Enfocate UNICAMENTE en indicaciones hacia adelante (lo que viene delante del auto):\n"
        "1) Puntos de frenada con referencias visuales reales (carteles 150m/100m, piano, cambio de asfalto) -> category: 'braking'.\n"
        "2) Tecnica de trail braking hacia el vertice -> category: 'trail_braking'.\n"
        "3) Posicionamiento ideal en pista antes/despues de la curva (ej. apegate a la izquierda, sal pegado al piano derecho) -> category: 'line' o 'exit'.\n"
        "REGLA ESTRICTA PARA 'spoken_text': NUNCA incluyas nombres propios de curvas, ni numeros de curva (T1, Curva 4), ni nombres de sectores. Solo indica que hacer hacia adelante (ej. 'Apegate a la izquierda y frena en el cartel de 150 antes de la chicana, primera.').\n"
        "NO incluyas mensajes de spotter de trafico ni banderas.\n"
        "Los textos 'spoken_text' deben ser cortos y claros para radio (< 14 palabras). "
        "Responde EXCLUSIVAMENTE con JSON valido con esta estructura:\n"
        "{\n"
        '  "track_id": "slug",\n'
        '  "track_names": ["Nombre oficial", "Nombre corto"],\n'
        '  "track_length_m": 5500.0,\n'
        '  "cues": [\n'
        "    {\n"
        '      "cue_id": "t1_brake",\n'
        '      "anchor_dist_m": 900.0,\n'
        '      "trigger_lead_m": null,\n'
        '      "category": "braking",\n'
        '      "corner_name": "Curva 1",\n'
        '      "spoken_text": "Frenada fuerte en cartel de 150 izquierda, primera.",\n'
        '      "hud_text": "Frena cartel 150m izq · 1a · Trail braking",\n'
        '      "target_gear": 1,\n'
        '      "target_lateral": "left"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=selected_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    text = (response.text or "").strip()
    if not text:
        raise RuntimeError("Gemini devolvio una respuesta vacia al generar la guia.")

    raw = json.loads(text)
    if "track_id" not in raw:
        raw["track_id"] = slugify_name(track_name)
    if "track_names" not in raw:
        raw["track_names"] = [track_name]
    if "track_length_m" not in raw:
        raw["track_length_m"] = track_length_m

    guide = TrackGuide.from_dict(raw)
    out_path = output_dir / f"{slugify_name(guide.track_id)}.json"
    guide.save(out_path)
    return guide, out_path
