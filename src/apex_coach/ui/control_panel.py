"""Panel de control moderno para ver pistas cargadas por clase y ajustar overlay/audio."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import threading
import time
import traceback

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..config import DEFAULT_CONFIG_PATH, AppConfig
from ..engine.coach_engine import CoachEngine
from ..guides.gemini_generator import generate_track_guide_with_gemini
from ..laps.importers import import_reference_lap
from ..laps.lapvault_sync import sync_lapvault
from ..laps.rival_recorder import SessionRivalRecorder
from ..laps.vehicle_classes import (
    CAR_CLASSES,
    TrackLibraryEntry,
    classify_vehicle_class,
    format_lap_time,
    scan_loaded_tracks,
)
from ..telemetry.base import TelemetryProvider
from ..telemetry.lmu_provider import LMUProvider
from ..telemetry.mock_provider import MockMonzaProvider
from .overlay import ApexOverlayWindow

_DARK_QSS = """
QMainWindow, QWidget#rootWidget {
    background-color: #0d1117;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 12px;
}
QScrollArea {
    background-color: transparent;
    border: none;
}
QFrame#headerBar {
    background-color: #131922;
    border: 1px solid #263142;
    border-radius: 10px;
}
QFrame#card {
    background-color: #161b22;
    border: 1px solid #263142;
    border-radius: 10px;
}
QLabel#appTitle {
    color: #f8fafc;
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 1px;
}
QLabel#appSub {
    color: #94a3b8;
    font-size: 11px;
}
QLabel#cardTitle {
    color: #38bdf8;
    font-size: 13px;
    font-weight: 700;
}
QLabel#muted {
    color: #94a3b8;
    font-size: 11px;
}
QLabel#statusPill {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 600;
    color: #e2e8f0;
}
QLabel#refPill {
    background-color: #0f293a;
    border: 1px solid #0284c7;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 700;
    color: #38bdf8;
}
QPushButton {
    background-color: #1f2937;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283548;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:disabled {
    background-color: #131820;
    color: #475569;
    border-color: #1e2633;
}
QPushButton#accentBtn {
    background-color: #0369a1;
    border-color: #0ea5e9;
    color: #f8fafc;
}
QPushButton#accentBtn:hover {
    background-color: #0284c7;
}
QComboBox {
    background-color: #1e2633;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #f1f5f9;
    selection-background-color: #0369a1;
    border: 1px solid #334155;
}
QTableWidget {
    background-color: #0f141c;
    alternate-background-color: #141a24;
    color: #e2e8f0;
    border: 1px solid #263142;
    border-radius: 6px;
    gridline-color: #1e2736;
    selection-background-color: #0c4a6e;
    selection-color: #f8fafc;
}
QHeaderView::section {
    background-color: #1b2330;
    color: #94a3b8;
    font-weight: 700;
    border: none;
    border-bottom: 1px solid #263142;
    padding: 6px 8px;
}
QCheckBox {
    spacing: 8px;
    color: #cbd5e1;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #0f141c;
}
QCheckBox::indicator:checked {
    background-color: #0ea5e9;
    border-color: #38bdf8;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #243042;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0ea5e9;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
    background: #38bdf8;
    border: 2px solid #0f172a;
}
"""

_OVERLAY_PRESETS: tuple[tuple[str, int, int], ...] = (
    ("Compacto\n480×165", 480, 165),
    ("Normal\n640×210", 640, 210),
    ("Grande\n840×275", 840, 275),
    ("XL\n1040×335", 1040, 335),
)


class ControlPanelWindow(QMainWindow):
    """Ventana principal moderna para gestionar pistas por clase, overlay y audio."""

    _gemini_done = Signal(bool, str)
    _lapvault_done = Signal(bool, str)

    def __init__(
        self,
        config: AppConfig,
        engine: CoachEngine,
        overlay: ApexOverlayWindow,
        initial_mode: str = "lmu",
        log_file: Path | None = None,
        config_path: Path | None = DEFAULT_CONFIG_PATH,
    ) -> None:
        super().__init__()
        self._config = config
        self._engine = engine
        self._overlay = overlay
        self._provider: TelemetryProvider | None = None
        self._config_path = config_path
        self._rival_recorder = SessionRivalRecorder()
        self._tick_counter = 0
        self._log_fp = None
        self._last_log_ts = 0.0
        self._prev_braking = False
        self._last_logged_cue = ""
        self._last_logged_fb = ""
        self._logged_startup_info = False
        self._track_entries: list[TrackLibraryEntry] = []
        self._class_buttons: dict[str, QPushButton] = {}

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = log_file.open("a", encoding="utf-8")
            self._write_log(
                f"START mode={initial_mode} ref={engine.reference_lap.source_label if engine.reference_lap else 'none'}"
            )

        self.setWindowTitle("Apex Coach — Le Mans Ultimate")
        self.resize(980, 690)
        self.setMinimumSize(860, 580)
        self.setStyleSheet(_DARK_QSS)

        self._gemini_done.connect(self._on_gemini_finished)
        self._lapvault_done.connect(self._on_lapvault_finished)

        self._build_ui(initial_mode)
        self._refresh_track_library()
        self._overlay.show()
        self._switch_mode(initial_mode)

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 Hz
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def _make_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        title_lbl = QLabel(title)
        title_lbl.setObjectName("cardTitle")
        lay.addWidget(title_lbl)
        return card, lay

    def _build_ui(self, initial_mode: str) -> None:
        root = QWidget()
        root.setObjectName("rootWidget")
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(14, 14, 14, 14)
        main_lay.setSpacing(12)

        # 1) Barra superior
        header = QFrame()
        header.setObjectName("headerBar")
        header_lay = QVBoxLayout(header)
        header_lay.setContentsMargins(14, 10, 14, 10)
        header_lay.setSpacing(8)

        top_row = QHBoxLayout()
        brand_col = QVBoxLayout()
        brand_col.setSpacing(2)
        title_lbl = QLabel("APEX COACH")
        title_lbl.setObjectName("appTitle")
        sub_lbl = QLabel("Le Mans Ultimate · Referencias por Clase (GT3 / LMP2 / LMP3 / Hypercar)")
        sub_lbl.setObjectName("appSub")
        brand_col.addWidget(title_lbl)
        brand_col.addWidget(sub_lbl)
        top_row.addLayout(brand_col, 1)

        top_row.addWidget(QLabel("Modo:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Le Mans Ultimate (En vivo)", "lmu")
        self._mode_combo.addItem("Demo Monza (Prueba sin juego)", "demo")
        self._mode_combo.setCurrentIndex(1 if initial_mode == "demo" else 0)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        top_row.addWidget(self._mode_combo)
        header_lay.addLayout(top_row)

        pills_row = QHBoxLayout()
        self._status_lbl = QLabel("Estado: conectando...")
        self._status_lbl.setObjectName("statusPill")
        self._ref_lbl = QLabel("Referencia activa: automatica")
        self._ref_lbl.setObjectName("refPill")
        pills_row.addWidget(self._status_lbl, 1)
        pills_row.addWidget(self._ref_lbl, 1)
        header_lay.addLayout(pills_row)
        main_lay.addWidget(header)

        # 2) Contenido principal en dos columnas
        cols = QHBoxLayout()
        cols.setSpacing(12)

        # --- Columna izquierda: Pistas cargadas + Herramientas ---
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        tracks_card, tracks_lay = self._make_card("Pistas cargadas (IA LMU por clase)")
        tracks_top = QHBoxLayout()
        self._tracks_count_lbl = QLabel("Escaneando biblioteca...")
        self._tracks_count_lbl.setObjectName("muted")
        tracks_top.addWidget(self._tracks_count_lbl, 1)
        self._btn_refresh_tracks = QPushButton("Actualizar lista")
        self._btn_refresh_tracks.clicked.connect(self._refresh_track_library)
        tracks_top.addWidget(self._btn_refresh_tracks)
        tracks_lay.addLayout(tracks_top)

        self._tracks_table = QTableWidget(0, 3)
        self._tracks_table.setHorizontalHeaderLabels(["Pista", "Clases disponibles", "Guía voz"])
        self._tracks_table.setAlternatingRowColors(True)
        self._tracks_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._tracks_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tracks_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tracks_table.verticalHeader().setVisible(False)
        hdr = self._tracks_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._tracks_table.itemSelectionChanged.connect(self._on_track_selected)
        tracks_lay.addWidget(self._tracks_table, 1)

        self._track_detail_lbl = QLabel("Selecciona una pista para ver sus tiempos por clase o cargar una referencia manual.")
        self._track_detail_lbl.setObjectName("muted")
        self._track_detail_lbl.setWordWrap(True)
        tracks_lay.addWidget(self._track_detail_lbl)

        cls_btns_row = QHBoxLayout()
        cls_btns_row.setSpacing(6)
        for cls_name in CAR_CLASSES:
            btn = QPushButton(cls_name)
            btn.setEnabled(False)
            btn.clicked.connect(lambda _checked=False, c=cls_name: self._on_load_selected_track_class(c))
            cls_btns_row.addWidget(btn)
            self._class_buttons[cls_name] = btn
        tracks_lay.addLayout(cls_btns_row)

        auto_row = QHBoxLayout()
        self._btn_auto_class = QPushButton("Volver a deteccion automatica por clase")
        self._btn_auto_class.clicked.connect(self._on_reset_auto_class)
        auto_row.addWidget(self._btn_auto_class)
        tracks_lay.addLayout(auto_row)

        left_col.addWidget(tracks_card, 1)

        tools_card, tools_lay = self._make_card("Herramientas y guias")
        tools_grid = QGridLayout()
        tools_grid.setSpacing(8)
        self._btn_test_audio = QPushButton("Probar audio (Beep + Voz)")
        self._btn_test_audio.setObjectName("accentBtn")
        self._btn_test_audio.clicked.connect(self._on_test_audio_clicked)
        tools_grid.addWidget(self._btn_test_audio, 0, 0)

        self._btn_import = QPushButton("Importar vuelta (.duckdb/.ld/.zip/.csv)")
        self._btn_import.clicked.connect(self._on_import_clicked)
        tools_grid.addWidget(self._btn_import, 0, 1)

        self._btn_lapvault = QPushButton("Sincronizar LapVault")
        self._btn_lapvault.clicked.connect(self._on_lapvault_clicked)
        tools_grid.addWidget(self._btn_lapvault, 1, 0)

        self._btn_gemini = QPushButton("Generar guia con Gemini")
        self._btn_gemini.clicked.connect(self._on_gemini_clicked)
        tools_grid.addWidget(self._btn_gemini, 1, 1)
        tools_lay.addLayout(tools_grid)
        left_col.addWidget(tools_card)

        cols.addLayout(left_col, 58)

        # --- Columna derecha: Overlay, Clase y Audio ---
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_container = QWidget()
        right_container.setObjectName("rootWidget")
        right_col = QVBoxLayout(right_container)
        right_col.setContentsMargins(0, 0, 4, 0)
        right_col.setSpacing(12)

        # Card 1: Overlay en juego
        ov_card, ov_lay = self._make_card("Overlay en juego (Tamano y Posicion)")
        tip_lbl = QLabel("En LMU usa 'Ventana sin bordes' (Borderless). Cambia el tamano en vivo:")
        tip_lbl.setObjectName("muted")
        tip_lbl.setWordWrap(True)
        ov_lay.addWidget(tip_lbl)

        presets_row = QHBoxLayout()
        presets_row.setSpacing(6)
        for label, pw, ph in _OVERLAY_PRESETS:
            pbtn = QPushButton(label)
            pbtn.clicked.connect(lambda _c=False, w=pw, h=ph: self._apply_overlay_preset(w, h))
            presets_row.addWidget(pbtn)
        ov_lay.addLayout(presets_row)

        self._width_lbl = QLabel(f"Ancho en pantalla: {self._config.overlay_width} px")
        ov_lay.addWidget(self._width_lbl)
        self._sld_width = QSlider(Qt.Orientation.Horizontal)
        self._sld_width.setRange(420, 1200)
        self._sld_width.setValue(max(420, min(1200, self._config.overlay_width)))
        self._sld_width.valueChanged.connect(self._on_overlay_size_changed)
        ov_lay.addWidget(self._sld_width)

        self._height_lbl = QLabel(f"Alto en pantalla: {self._config.overlay_height} px")
        ov_lay.addWidget(self._height_lbl)
        self._sld_height = QSlider(Qt.Orientation.Horizontal)
        self._sld_height.setRange(150, 420)
        self._sld_height.setValue(max(150, min(420, self._config.overlay_height)))
        self._sld_height.valueChanged.connect(self._on_overlay_size_changed)
        ov_lay.addWidget(self._sld_height)

        self._opacity_lbl = QLabel(f"Opacidad overlay: {int(self._config.overlay_opacity * 100)}%")
        ov_lay.addWidget(self._opacity_lbl)
        self._sld_opacity = QSlider(Qt.Orientation.Horizontal)
        self._sld_opacity.setRange(35, 100)
        self._sld_opacity.setValue(int(round(self._config.overlay_opacity * 100)))
        self._sld_opacity.valueChanged.connect(self._on_opacity_changed)
        ov_lay.addWidget(self._sld_opacity)

        self._chk_overlay_vis = QCheckBox("Mostrar overlay en pantalla")
        self._chk_overlay_vis.setChecked(True)
        self._chk_overlay_vis.toggled.connect(self._overlay.setVisible)
        ov_lay.addWidget(self._chk_overlay_vis)

        self._chk_lock_overlay = QCheckBox("Bloquear overlay (click-through para manejar)")
        self._chk_lock_overlay.setChecked(self._config.overlay_locked)
        self._chk_lock_overlay.toggled.connect(self._on_lock_overlay_toggled)
        ov_lay.addWidget(self._chk_lock_overlay)

        self._btn_reset_pos = QPushButton("Restablecer posicion del overlay")
        self._btn_reset_pos.clicked.connect(self._on_reset_overlay_pos)
        ov_lay.addWidget(self._btn_reset_pos)
        right_col.addWidget(ov_card)

        # Card 2: Clase y Referencia
        ref_card, ref_lay = self._make_card("Clase de referencia y telemetria")
        cls_row = QHBoxLayout()
        cls_row.addWidget(QLabel("Clase objetivo:"))
        self._class_combo = QComboBox()
        self._class_combo.addItem("Automatica segun mi auto", "auto")
        for cls_name in CAR_CLASSES:
            self._class_combo.addItem(f"Forzar {cls_name}", cls_name)
        pref = (self._config.preferred_class or "auto").strip()
        c_idx = self._class_combo.findData(pref)
        self._class_combo.setCurrentIndex(c_idx if c_idx >= 0 else 0)
        self._class_combo.currentIndexChanged.connect(self._on_preferred_class_changed)
        cls_row.addWidget(self._class_combo, 1)
        ref_lay.addLayout(cls_row)

        self._chk_lock_ref = QCheckBox("Bloquear referencia (no sobrescribir con mi PB)")
        self._chk_lock_ref.setChecked(self._config.lock_reference)
        self._chk_lock_ref.toggled.connect(self._on_lock_ref_toggled)
        ref_lay.addWidget(self._chk_lock_ref)

        self._chk_capture_rivals = QCheckBox("Capturar vueltas rapidas de IA/rivales en sesion")
        self._chk_capture_rivals.setChecked(self._config.capture_rival_laps)
        self._chk_capture_rivals.toggled.connect(self._on_capture_rivals_toggled)
        ref_lay.addWidget(self._chk_capture_rivals)

        self._lookahead_lbl = QLabel(f"Ventana adelantada: {self._config.lookahead_seconds:.1f} s")
        ref_lay.addWidget(self._lookahead_lbl)
        self._sld_lookahead = QSlider(Qt.Orientation.Horizontal)
        self._sld_lookahead.setRange(15, 40)
        self._sld_lookahead.setValue(int(round(self._config.lookahead_seconds * 10)))
        self._sld_lookahead.valueChanged.connect(self._on_lookahead_changed)
        ref_lay.addWidget(self._sld_lookahead)
        right_col.addWidget(ref_card)

        # Card 3: Audio
        aud_card, aud_lay = self._make_card("Audio (Beeps y Coach por Voz)")
        self._chk_beeps = QCheckBox("Beeps de cuenta regresiva de frenada")
        self._chk_beeps.setChecked(self._config.enable_beeps)
        self._chk_beeps.toggled.connect(self._on_beeps_toggled)
        aud_lay.addWidget(self._chk_beeps)

        self._beep_vol_lbl = QLabel(f"Volumen beeps: {int(self._config.beep_volume * 100)}%")
        aud_lay.addWidget(self._beep_vol_lbl)
        self._sld_beep_vol = QSlider(Qt.Orientation.Horizontal)
        self._sld_beep_vol.setRange(0, 100)
        self._sld_beep_vol.setValue(int(round(self._config.beep_volume * 100)))
        self._sld_beep_vol.valueChanged.connect(self._on_beep_vol_changed)
        aud_lay.addWidget(self._sld_beep_vol)

        self._chk_voice = QCheckBox("Coach por voz en espanol (solo avisos adelante)")
        self._chk_voice.setChecked(self._config.enable_voice)
        self._chk_voice.toggled.connect(self._on_voice_toggled)
        aud_lay.addWidget(self._chk_voice)

        self._voice_vol_lbl = QLabel(f"Volumen voz: {int(self._config.voice_volume * 100)}%")
        aud_lay.addWidget(self._voice_vol_lbl)
        self._sld_voice_vol = QSlider(Qt.Orientation.Horizontal)
        self._sld_voice_vol.setRange(0, 100)
        self._sld_voice_vol.setValue(int(round(self._config.voice_volume * 100)))
        self._sld_voice_vol.valueChanged.connect(self._on_voice_vol_changed)
        aud_lay.addWidget(self._sld_voice_vol)
        right_col.addWidget(aud_card)
        right_col.addStretch(1)

        right_scroll.setWidget(right_container)
        cols.addWidget(right_scroll, 42)
        main_lay.addLayout(cols, 1)

        self.setCentralWidget(root)

    def _refresh_track_library(self) -> None:
        selected_slug = None
        row_idx = self._tracks_table.currentRow()
        if 0 <= row_idx < len(self._track_entries):
            selected_slug = self._track_entries[row_idx].track_slug

        self._track_entries = scan_loaded_tracks()
        self._tracks_table.setRowCount(len(self._track_entries))
        total_refs = sum(e.total_models for e in self._track_entries)
        self._tracks_count_lbl.setText(
            f"{len(self._track_entries)} pistas cargadas · {total_refs} telemetrias IA por clase"
        )

        restore_row = 0 if self._track_entries else -1
        for i, entry in enumerate(self._track_entries):
            classes_txt = " · ".join(
                f"{c} ({format_lap_time(entry.classes[c].best_lap_time_s)})"
                for c in CAR_CLASSES
                if c in entry.classes
            )
            guide_txt = "Calibrada" if entry.has_guide else "Auto"
            item_name = QTableWidgetItem(entry.track_name)
            item_cls = QTableWidgetItem(classes_txt)
            item_guide = QTableWidgetItem(guide_txt)
            item_guide.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._tracks_table.setItem(i, 0, item_name)
            self._tracks_table.setItem(i, 1, item_cls)
            self._tracks_table.setItem(i, 2, item_guide)
            if selected_slug and entry.track_slug == selected_slug:
                restore_row = i

        if restore_row >= 0:
            self._tracks_table.selectRow(restore_row)
        self._on_track_selected()

    def _on_track_selected(self) -> None:
        row_idx = self._tracks_table.currentRow()
        if not (0 <= row_idx < len(self._track_entries)):
            self._track_detail_lbl.setText("No hay pistas cargadas en data/reference_laps/community.")
            for cls_name, btn in self._class_buttons.items():
                btn.setText(cls_name)
                btn.setEnabled(False)
            return

        entry = self._track_entries[row_idx]
        guide_msg = f"guia '{entry.guide_id}'" if entry.has_guide else "avisos automaticos"
        self._track_detail_lbl.setText(
            f"{entry.track_name} ({entry.track_length_m:.0f} m · {entry.total_models} autos · {guide_msg}). "
            "Haz clic en una clase para pre-cargarla o compararla:"
        )
        for cls_name, btn in self._class_buttons.items():
            cls_info = entry.classes.get(cls_name)
            if cls_info is None:
                btn.setText(f"{cls_name}\n--")
                btn.setEnabled(False)
            else:
                btn.setText(
                    f"{cls_name}\n{format_lap_time(cls_info.best_lap_time_s)} ({cls_info.braking_zones_count}z)"
                )
                btn.setEnabled(True)

    def _on_load_selected_track_class(self, car_class: str) -> None:
        row_idx = self._tracks_table.currentRow()
        if not (0 <= row_idx < len(self._track_entries)):
            return
        entry = self._track_entries[row_idx]
        ref = self._engine.load_class_reference(
            entry.track_name,
            car_class,
            lock_reference=self._config.lock_reference,
        )
        if ref is None:
            return
        idx = self._class_combo.findData(car_class)
        if idx >= 0:
            self._class_combo.blockSignals(True)
            self._class_combo.setCurrentIndex(idx)
            self._class_combo.blockSignals(False)
        self._save_config()

    def _on_reset_auto_class(self) -> None:
        self._engine.set_preferred_class("auto")
        idx = self._class_combo.findData("auto")
        if idx >= 0:
            self._class_combo.blockSignals(True)
            self._class_combo.setCurrentIndex(idx)
            self._class_combo.blockSignals(False)
        self._save_config()

    def _on_preferred_class_changed(self) -> None:
        car_class = str(self._class_combo.currentData())
        self._engine.set_preferred_class(car_class)
        self._save_config()

    def _apply_overlay_preset(self, width: int, height: int) -> None:
        self._sld_width.blockSignals(True)
        self._sld_height.blockSignals(True)
        self._sld_width.setValue(width)
        self._sld_height.setValue(height)
        self._sld_width.blockSignals(False)
        self._sld_height.blockSignals(False)
        self._width_lbl.setText(f"Ancho en pantalla: {width} px")
        self._height_lbl.setText(f"Alto en pantalla: {height} px")
        self._overlay.set_size(width, height)
        self._save_config()

    def _on_overlay_size_changed(self) -> None:
        w = int(self._sld_width.value())
        h = int(self._sld_height.value())
        self._width_lbl.setText(f"Ancho en pantalla: {w} px")
        self._height_lbl.setText(f"Alto en pantalla: {h} px")
        self._overlay.set_size(w, h)
        self._save_config()

    def _on_reset_overlay_pos(self) -> None:
        self._overlay.reset_position()
        self._save_config()

    def _save_config(self) -> None:
        if self._config_path is not None:
            self._config.save(self._config_path)

    def _on_test_audio_clicked(self) -> None:
        self._engine.beeper.play_step(3)
        self._engine.voice.speak(
            "Audio de Apex Coach funcionando correctamente.",
            priority=3,
            cooldown_s=0.0,
        )

    def _switch_mode(self, mode: str) -> None:
        if self._provider is not None:
            self._provider.close()
        if mode == "demo":
            self._provider = MockMonzaProvider()
        else:
            self._provider = LMUProvider(invert_lateral=self._config.invert_lateral)
        self._provider.connect()

    def _on_mode_changed(self) -> None:
        mode = str(self._mode_combo.currentData())
        self._switch_mode(mode)

    def _on_lock_overlay_toggled(self, checked: bool) -> None:
        self._overlay.set_locked(checked)
        self._save_config()

    def _on_beeps_toggled(self, checked: bool) -> None:
        self._config.enable_beeps = checked
        self._engine.beeper.set_enabled(checked)
        self._save_config()

    def _on_voice_toggled(self, checked: bool) -> None:
        self._config.enable_voice = checked
        self._engine.voice.set_enabled(checked)
        self._save_config()

    def _on_lock_ref_toggled(self, checked: bool) -> None:
        self._engine.set_reference_locked(checked)
        self._save_config()

    def _on_capture_rivals_toggled(self, checked: bool) -> None:
        self._config.capture_rival_laps = checked
        self._save_config()

    def _on_lookahead_changed(self, val: int) -> None:
        sec = val / 10.0
        self._config.lookahead_seconds = sec
        self._lookahead_lbl.setText(f"Ventana adelantada: {sec:.1f} s")
        self._save_config()

    def _on_beep_vol_changed(self, val: int) -> None:
        self._config.beep_volume = val / 100.0
        self._engine.beeper.set_volume(self._config.beep_volume)
        self._beep_vol_lbl.setText(f"Volumen beeps: {val}%")
        self._save_config()

    def _on_voice_vol_changed(self, val: int) -> None:
        self._config.voice_volume = val / 100.0
        self._engine.voice.set_volume(self._config.voice_volume)
        self._voice_vol_lbl.setText(f"Volumen voz: {val}%")
        self._save_config()

    def _on_opacity_changed(self, val: int) -> None:
        self._overlay.set_opacity(val / 100.0)
        self._opacity_lbl.setText(f"Opacidad overlay: {val}%")
        self._save_config()

    def _on_import_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar vuelta de telemetria rapida",
            "",
            "Telemetria LMU / MoTeC (*.duckdb *.ld *.zip *.csv *.json);;Todos (*.*)",
        )
        if not file_path:
            return
        try:
            ref = import_reference_lap(Path(file_path))
        except Exception as exc:
            QMessageBox.critical(self, "Error importando vuelta", str(exc))
            return

        self._engine.load_reference_lap(ref, lock_reference=True)
        self._chk_lock_ref.setChecked(True)
        self._config.reference_lap_path = str(Path(file_path).resolve())
        self._save_config()
        QMessageBox.information(
            self,
            "Vuelta importada",
            f"Cargada referencia '{ref.source_label}' para {ref.track_name} "
            f"({ref.lap_time_s:.2f}s, {len(self._engine.braking_zones)} zonas de frenada).\n"
            "Se activo el bloqueo de referencia para que tus vueltas no la sobrescriban.",
        )

    def _on_lapvault_clicked(self) -> None:
        self._btn_lapvault.setEnabled(False)
        self._btn_lapvault.setText("Sincronizando LapVault...")

        def _worker() -> None:
            try:
                res = sync_lapvault()
                circuits_txt = ", ".join(res.circuits_covered) if res.circuits_covered else "ninguno"
                msg = (
                    f"Descargadas: {res.downloaded} | Ya existentes: {res.skipped} | "
                    f"Fallidas: {res.failed}\nCircuitos: {circuits_txt}"
                )
                if res.errors:
                    msg += "\n\nDetalles:\n" + "\n".join(res.errors[:5])
                self._lapvault_done.emit(True, msg)
            except Exception as exc:
                self._lapvault_done.emit(False, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_lapvault_finished(self, ok: bool, message: str) -> None:
        self._btn_lapvault.setEnabled(True)
        self._btn_lapvault.setText("Sincronizar LapVault")
        if ok:
            self._engine._loaded_track_key = ""
            self._refresh_track_library()
            QMessageBox.information(self, "LapVault sincronizado", message)
        else:
            QMessageBox.warning(self, "Error sincronizando LapVault", message)

    def _on_gemini_clicked(self) -> None:
        track, ok = QInputDialog.getText(
            self,
            "Generar guia con Gemini",
            "Nombre del circuito de LMU (ej. Spa-Francorchamps, Le Mans, Imola):",
        )
        if not ok or not track.strip():
            return

        self._btn_gemini.setEnabled(False)
        self._btn_gemini.setText("Generando guia con Gemini...")

        def _worker() -> None:
            try:
                guide, out_path = generate_track_guide_with_gemini(track.strip())
                self._gemini_done.emit(
                    True,
                    f"Guia '{guide.track_id}' guardada en:\n{out_path}\n"
                    f"({len(guide.cues)} puntos de frenada y trazado).",
                )
            except Exception as exc:
                self._gemini_done.emit(False, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_gemini_finished(self, ok: bool, message: str) -> None:
        self._btn_gemini.setEnabled(True)
        self._btn_gemini.setText("Generar guia con Gemini")
        if ok:
            self._engine._loaded_track_key = ""
            self._refresh_track_library()
            QMessageBox.information(self, "Guia generada", message)
        else:
            QMessageBox.warning(self, "No se pudo generar la guia", message)

    def _write_log(self, msg: str) -> None:
        if self._log_fp is None:
            return
        stamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._log_fp.write(f"[{stamp}] {msg}\n")
        self._log_fp.flush()

    def _on_tick(self) -> None:
        if self._provider is None:
            return
        try:
            frame = self._provider.read()
            snap = self._engine.update(frame)
            self._overlay.update_snapshot(snap)

            self._tick_counter += 1
            if (
                self._config.capture_rival_laps
                and isinstance(self._provider, LMUProvider)
                and self._tick_counter % 2 == 0
            ):
                rival_ref = self._rival_recorder.process_vehicles(self._provider.read_all_vehicles())
                if rival_ref is not None:
                    self._write_log(
                        f"RIVAL_CAPTURED track={rival_ref.track_name!r} "
                        f"vehicle={rival_ref.vehicle_name!r} time={rival_ref.lap_time_s:.2f}s"
                    )
                    self._refresh_track_library()
                    rival_cls = classify_vehicle_class(rival_ref.vehicle_name)
                    target_cls = self._engine.resolved_target_class(frame.vehicle_name if frame else "")
                    if not self._config.lock_reference and rival_cls == target_cls and (
                        self._engine.reference_lap is None
                        or rival_ref.lap_time_s < self._engine.reference_lap.lap_time_s
                    ):
                        rival_ref.source_label = f"IA LMU · {rival_cls}"
                        self._engine.load_reference_lap(rival_ref, explicit=False)

            if self._log_fp is not None:
                if snap.connected and not self._logged_startup_info and snap.track_name:
                    self._logged_startup_info = True
                    guide_id = self._engine.track_guide.track_id if self._engine.track_guide else "none"
                    ref_lbl = snap.reference_label
                    self._write_log(
                        f"CONNECTED sim={snap.sim_name} track={snap.track_name!r} "
                        f"vehicle={snap.vehicle_name!r} guide={guide_id} ref={ref_lbl!r}"
                    )

                if frame is not None and frame.connected:
                    if not self._prev_braking and frame.brake >= 0.20:
                        self._prev_braking = True
                        self._write_log(
                            f"BRAKE_ONSET lap={frame.lap_number} dist={frame.lap_dist_m:.1f}m "
                            f"speed={frame.speed_kmh:.1f}kmh brake={frame.brake:.2f} "
                            f"lat={frame.lateral_norm:+.2f} pits={frame.in_pits}"
                        )
                    elif self._prev_braking and frame.brake < 0.15:
                        self._prev_braking = False

                if snap.hud_cue_text and snap.hud_cue_text != self._last_logged_cue:
                    self._last_logged_cue = snap.hud_cue_text
                    self._write_log(f"CUE corner={snap.corner_name!r} text={snap.hud_cue_text!r}")

                if snap.last_corner_feedback_text and snap.last_corner_feedback_text != self._last_logged_fb:
                    self._last_logged_fb = snap.last_corner_feedback_text
                    self._write_log(f"FEEDBACK text={snap.last_corner_feedback_text!r}")

                now = time.monotonic()
                if now - self._last_log_ts >= 1.0:
                    self._last_log_ts = now
                    if frame is not None and frame.connected:
                        nz = f"{snap.next_zone_dist_m:.0f}m" if snap.next_zone_dist_m is not None else "--"
                        self._write_log(
                            f"TICK lap={frame.lap_number} pits={frame.in_pits} rt={frame.in_realtime} "
                            f"dist={frame.lap_dist_m:.1f}m spd={frame.speed_kmh:.1f} g={frame.gear} "
                            f"brk={frame.brake:.2f} thr={frame.throttle:.2f} lat={frame.lateral_norm:+.2f} "
                            f"next_brk={nz} cd={snap.countdown_step} inv={frame.lap_invalidated}"
                        )
                    else:
                        self._write_log("TICK disconnected")

            if snap.connected:
                self._status_lbl.setText(
                    f"Conectado ({snap.sim_name}) · {snap.track_name} · {snap.vehicle_name or '-'} · {snap.speed_kmh:.0f} km/h"
                )
            else:
                self._status_lbl.setText("Esperando a Le Mans Ultimate en pista...")

            if snap.reference_lap_time_s is not None:
                lock_txt = " [BLOQUEADA]" if snap.reference_locked else ""
                self._ref_lbl.setText(
                    f"Ref: {snap.reference_label} · {snap.reference_lap_time_s:.2f}s{lock_txt}"
                )
            else:
                self._ref_lbl.setText("Ref: sin vuelta cargada aun")
        except Exception as exc:
            self._write_log(f"ERROR _on_tick: {exc}\n{traceback.format_exc()}")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._timer.stop()
        if self._log_fp is not None:
            self._write_log("CLOSE")
            self._log_fp.close()
            self._log_fp = None
        if self._provider is not None:
            self._provider.close()
        self._engine.close()
        self._overlay.close()
        self._save_config()
        super().closeEvent(event)
