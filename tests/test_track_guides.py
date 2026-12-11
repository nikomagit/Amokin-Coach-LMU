"""Pruebas de carga y matching de guias de circuito."""

from __future__ import annotations

import re

from apex_coach.guides.loader import find_guide_for_track, load_all_guides

_FORBIDDEN_SPOKEN_PATTERNS = (
    r"\bT\d+\b",
    r"\bsector\b",
    r"\bRettifilo\b",
    r"\bCurva Grande\b",
    r"\bRoggia\b",
    r"\bLesmo\b",
    r"\bAscari\b",
    r"\bParabolica\b",
    r"\bEau Rouge\b",
    r"\bMulsanne\b",
    r"\bTamburello\b",
    r"\bSacacorchos\b",
    r"\bBlanchimont\b",
    r"\bTertre Rouge\b",
    r"\bCampsa\b",
    r"\bLuffield\b",
    r"\bChapel\b",
    r"\bPinheirinho\b",
    r"\bShoreline\b",
    r"\bSerraglio\b",
    r"\bHulman\b",
    r"\bUllman\b",
)


def test_monza_track_guide_loads_and_matches() -> None:
    guides = load_all_guides()
    assert len(guides) >= 1

    guide = find_guide_for_track("Autodromo Nazionale Monza")
    assert guide is not None
    assert guide.track_id == "monza"
    assert abs(guide.track_length_m - 5780.64) < 1.0
    assert len(guide.cues) >= 10

    # Verifica coincidencia por alias parcial
    assert find_guide_for_track("Monza 2025") is not None
    assert find_guide_for_track("Circuito Inexistente XYZ") is None

    # Verifica que no haya mensajes de trafico/banderas y que todos tengan texto en espanol
    for cue in guide.cues:
        assert cue.spoken_text.strip()
        assert cue.hud_text.strip()
        assert cue.category in ("braking", "trail_braking", "line", "exit")


def test_all_20_lmu_track_guides_load_and_match() -> None:
    guides = load_all_guides()
    assert len(guides) == 20
    expected_queries = [
        "Monza",
        "Circuit de Spa-Francorchamps",
        "Circuit de la Sarthe",
        "Autodromo Enzo e Dino Ferrari",
        "Fuji Speedway",
        "Algarve International Circuit",
        "Sebring International Raceway",
        "Bahrain International Circuit",
        "Autodromo Jose Carlos Pace",
        "Lusail International Circuit",
        "Circuit of the Americas",
        "Silverstone Circuit",
        "Circuit Paul Ricard",
        "Circuit de Barcelona-Catalunya",
        "Daytona International Speedway",
        "Indianapolis Motor Speedway",
        "WeatherTech Raceway Laguna Seca",
        "Michelin Raceway Road Atlanta",
        "Long Beach Street Circuit",
        "Watkins Glen International",
    ]
    for query in expected_queries:
        g = find_guide_for_track(query)
        assert g is not None, f"No se encontro guia para {query}"
        assert len(g.cues) >= 5
        for cue in g.cues:
            assert cue.spoken_text.strip()
            assert cue.hud_text.strip()
            assert cue.category in ("braking", "trail_braking", "line", "exit")
            for pat in _FORBIDDEN_SPOKEN_PATTERNS:
                assert not re.search(pat, cue.spoken_text, flags=re.IGNORECASE), (
                    f"{g.track_id}/{cue.cue_id} contiene nombre prohibido ({pat}): {cue.spoken_text!r}"
                )
