# Amokin Coach LMU

Aplicacion de escritorio y overlay transparente en tiempo real para **Le Mans Ultimate** (con arquitectura lista para **RaceRoom** en una fase posterior), enfocada en frenadas, *trail braking* y trazado ideal por clase:

- **Overlay adelantado de pedales (60 FPS, redimensionable en vivo):** grafica freno y acelerador proyectados 1.5–4.0 segundos por delante de la linea `AHORA`, banda destacada de **Trail Braking**, marcha sostenida en vertice, barra lateral `IZQ —●—◆— DER` y tamano configurable al instante desde el panel (`480×165` hasta `1200×420`).
- **Referencias por clase (`Hypercar`, `LMP2`, `LMP3`, `GT3`):** sin importar el modelo especifico que manejes dentro de una categoria, carga automaticamente la mejor vuelta de referencia IA de esa clase para el circuito actual.
- **Beeps de cuenta regresiva:** 3 ticks de aproximacion + 1 tono agudo en el punto exacto de frenada.
- **Coach por voz en espanol (solo avisos hacia adelante):** indica referencias visuales de frenada, *trail braking* y posicionamiento antes/despues de cada curva, sin nombres propios ni mensajes de trafico o banderas.
- **7 pistas de calendario ya calibradas + 20 circuitos en `data/tracks/`:** **Monza**, **Circuit de la Sarthe (Le Mans)**, **Spa-Francorchamps**, **Daytona**, **Watkins Glen**, **Bahrain** e **Indianapolis** calibrados al metro con telemetria real de la IA de LMU (93 referencias por clase incluidas), mas guias base para los 20 circuitos del juego.
- **Panel oscuro moderno + visor de pistas cargadas:** tabla interactiva con tiempos por clase, selector de clase manual o automatico, importador multi-formato (`.duckdb`, MoTeC `.ld`, `.zip`, `.csv`, `.json`) y capturador paralelo por CLI (`--capture-ai`).

---

## Requisitos e instalacion desde cero

1. Crea y activa el entorno virtual en Windows (Python 3.12+):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   .\.venv\Scripts\pip install -r requirements.txt
   .\.venv\Scripts\pip install -e .
   ```
2. En **Le Mans Ultimate**:
   - Ve a **Settings -> Graphics** y pon **Window Mode** en **Borderless** (Ventana sin bordes) para que el overlay transparente se dibuje encima del juego.

---

## Como ejecutarlo

- **Doble clic en Windows (sin consola negra):**
  - [Iniciar_Apex_Coach.bat](Iniciar_Apex_Coach.bat) (conecta directo a Le Mans Ultimate).
  - [Iniciar_Demo_Monza.bat](Iniciar_Demo_Monza.bat) (modo prueba offline en Monza).
  - [Iniciar_Apex_Coach_Consola.bat](Iniciar_Apex_Coach_Consola.bat) (con consola visible para diagnostico).
- **Desde PowerShell:**
  ```powershell
  .\.venv\Scripts\python.exe run.py --lmu
  ```
- **Verificar conexion con `LMU_Data`:**
  ```powershell
  .\.venv\Scripts\python.exe run.py --check-lmu
  ```
- **Capturar vueltas ideales de IA en pista en paralelo:**
  ```powershell
  .\.venv\Scripts\python.exe run.py --capture-ai --capture-timeout 540
  ```
- **Modo silencioso (sin audio):** agrega `--no-audio`.

> Usa **"Probar audio (Beep + Voz)"** en el panel para comprobar el sonido antes de salir a pista. Acomoda y redimensiona el overlay en tu monitor y activa **"Bloquear overlay (click-through)"** para manejar sin interceptar clics.

---

## Guias de circuito con Gemini API (opcional)

1. Copia `.env.example` a `.env`.
2. Consigue una API Key gratuita en [Google AI Studio](https://aistudio.google.com/apikey) y pegala en `GEMINI_API_KEY=...`.
3. Usa **"Generar guia con Gemini"** en el panel o ejecuta:
   ```powershell
   .\.venv\Scripts\python.exe run.py --generate-guide "Spa-Francorchamps"
   ```

---

## Pruebas unitarias

```powershell
$env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\pytest.exe -v
```
