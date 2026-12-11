"""Overlay transparente siempre visible con grafica adelantada de frenada y trail braking."""

from __future__ import annotations

from typing import Callable

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from ..config import AppConfig
from ..engine.coach_engine import OverlaySnapshot


class ApexOverlayWindow(QWidget):
    """HUD compacto superpuesto al simulador en modo Ventana sin bordes."""

    def __init__(
        self,
        config: AppConfig,
        on_position_changed: Callable[[int, int], None] | None = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._on_position_changed = on_position_changed
        self._snapshot: OverlaySnapshot | None = None
        self._drag_offset: QPoint | None = None

        self.setWindowTitle("Apex Coach HUD")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.resize(config.overlay_width, config.overlay_height)
        self.move(config.overlay_x, config.overlay_y)
        self._apply_window_flags(config.overlay_locked)

    def _apply_window_flags(self, locked: bool) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        if locked:
            flags |= Qt.WindowType.WindowTransparentForInput
        was_visible = self.isVisible()
        self.setWindowFlags(flags)
        if was_visible:
            self.show()

    def set_locked(self, locked: bool) -> None:
        self._config.overlay_locked = locked
        self._apply_window_flags(locked)
        self.update()

    def set_opacity(self, opacity: float) -> None:
        self._config.overlay_opacity = max(0.25, min(1.0, opacity))
        self.update()

    def set_size(self, width: int, height: int) -> None:
        """Cambia en vivo el tamano del overlay en pantalla."""
        w = max(420, min(1280, int(width)))
        h = max(150, min(460, int(height)))
        self._config.overlay_width = w
        self._config.overlay_height = h
        self.resize(w, h)
        self.update()

    def reset_position(self) -> None:
        """Restablece la posicion inicial del overlay."""
        self._config.overlay_x = 80
        self._config.overlay_y = 80
        self.move(80, 80)
        if self._on_position_changed is not None:
            self._on_position_changed(80, 80)
        self.update()

    def update_snapshot(self, snapshot: OverlaySnapshot) -> None:
        self._snapshot = snapshot
        self.update()

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if not self._config.overlay_locked and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_offset is not None and not self._config.overlay_locked:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            self.move(new_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._drag_offset is not None:
            self._drag_offset = None
            pos = self.pos()
            self._config.overlay_x = pos.x()
            self._config.overlay_y = pos.y()
            if self._on_position_changed is not None:
                self._on_position_changed(pos.x(), pos.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _build_trace_path(
        self,
        values: np.ndarray,
        x0: float,
        x1: float,
        y_bottom: float,
        height: float,
    ) -> QPainterPath:
        path = QPainterPath()
        n = len(values)
        if n < 2:
            return path
        xs = np.linspace(x0, x1, n)
        for i in range(n):
            v = max(0.0, min(1.0, float(values[i])))
            px = float(xs[i])
            py = y_bottom - v * height
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        return path

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        scale = max(0.72, min(2.0, min(w / 640.0, h / 210.0)))

        def _pt(base: float) -> int:
            return max(7, int(round(base * scale)))

        alpha_bg = int(round(235 * self._config.overlay_opacity))

        # Fondo principal redondeado
        pad = 12.0 * scale
        bg_rect = QRectF(2.0, 2.0, w - 4.0, h - 4.0)
        painter.setBrush(QBrush(QColor(15, 18, 24, alpha_bg)))
        border_color = QColor(65, 76, 94, 210) if self._config.overlay_locked else QColor(245, 158, 11, 230)
        painter.setPen(QPen(border_color, 1.5))
        painter.drawRoundedRect(bg_rect, 10.0 * scale, 10.0 * scale)

        snap = self._snapshot
        if snap is None:
            painter.setFont(QFont("Segoe UI", _pt(10), QFont.Weight.DemiBold))
            painter.setPen(QColor(210, 218, 228))
            painter.drawText(bg_rect, Qt.AlignmentFlag.AlignCenter, "Iniciando Apex Coach...")
            return

        # 1) Barra superior
        top_h = 34.0 * scale
        bar_y = 8.0 * scale
        bar_h = 20.0 * scale
        badge_w = 52.0 * scale
        painter.setFont(QFont("Segoe UI", _pt(9), QFont.Weight.Bold))
        badge_color = QColor(16, 185, 129) if snap.connected else QColor(239, 68, 68)
        if snap.sim_name == "DEMO":
            badge_color = QColor(59, 130, 246)
        painter.setBrush(badge_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(pad, bar_y, badge_w, bar_h), 5.0 * scale, 5.0 * scale)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(QRectF(pad, bar_y, badge_w, bar_h), Qt.AlignmentFlag.AlignCenter, snap.sim_name)

        # Circuito / curva / referencia
        right_block_w = 300.0 * scale
        title_x = pad + badge_w + 8.0 * scale
        title_w = max(80.0, w - title_x - right_block_w)
        title_txt = snap.corner_name or snap.track_name
        ref_tag = f"Ref: {snap.reference_label}"
        if snap.reference_locked:
            ref_tag += " [Fija]"
        painter.setFont(QFont("Segoe UI", _pt(9), QFont.Weight.DemiBold))
        painter.setPen(QColor(226, 232, 240))
        painter.drawText(QRectF(title_x, bar_y, title_w, bar_h), Qt.AlignmentFlag.AlignVCenter, title_txt)

        painter.setFont(QFont("Segoe UI", _pt(8)))
        painter.setPen(QColor(148, 163, 184))
        painter.drawText(
            QRectF(w - 298.0 * scale, bar_y, 120.0 * scale, bar_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            ref_tag,
        )

        # Distancia al punto de frenada + marcha objetivo + dots
        dist_txt = f"{snap.next_zone_dist_m:.0f}m" if snap.next_zone_dist_m is not None else "--"
        gear_txt = f"M{snap.target_gear}" if snap.target_gear and snap.target_gear > 0 else "--"
        painter.setFont(QFont("Segoe UI", _pt(10), QFont.Weight.Bold))
        dist_col = QColor(248, 113, 113) if snap.countdown_step >= 2 else QColor(250, 204, 21)
        painter.setPen(dist_col)
        painter.drawText(QRectF(w - 172.0 * scale, bar_y, 52.0 * scale, bar_h), Qt.AlignmentFlag.AlignCenter, dist_txt)

        gear_rect = QRectF(w - 118.0 * scale, bar_y, 32.0 * scale, bar_h)
        painter.setBrush(QColor(30, 41, 59))
        painter.setPen(QPen(QColor(100, 116, 139), 1.0))
        painter.drawRoundedRect(gear_rect, 4.0 * scale, 4.0 * scale)
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(gear_rect, Qt.AlignmentFlag.AlignCenter, gear_txt)

        # 4 puntos de cuenta regresiva
        dot_r = max(3, int(round(4.0 * scale)))
        for dot_i in range(4):
            cx = w - 74.0 * scale + dot_i * 15.0 * scale
            cy = bar_y + bar_h * 0.5
            active = snap.countdown_step >= dot_i
            if active:
                c = QColor(239, 68, 68) if dot_i == 3 else QColor(250, 204, 21)
            else:
                c = QColor(51, 65, 85)
            painter.setBrush(c)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPoint(int(cx), int(cy)), dot_r, dot_r)

        # 2) Grafico principal de pedales + lookahead
        bottom_band_h = 66.0 * scale
        gx = pad
        gy = top_h + 4.0 * scale
        gw = w - pad * 2.0
        gh = max(48.0, h - gy - bottom_band_h)
        now_x = gx + gw * 0.60
        y_bottom = gy + gh

        painter.setBrush(QColor(10, 12, 17, 205))
        painter.setPen(QPen(QColor(45, 55, 72), 1.0))
        painter.drawRoundedRect(QRectF(gx, gy, gw, gh), 6.0 * scale, 6.0 * scale)

        # Grilla 50% horizontal
        painter.setPen(QPen(QColor(40, 48, 62), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(int(gx), int(gy + gh * 0.5), int(gx + gw), int(gy + gh * 0.5))

        # Banda ambar de TRAIL BRAKING en lookahead
        n_look = len(snap.lookahead_trail_mask)
        if n_look > 1 and np.any(snap.lookahead_trail_mask):
            seg_w = (gx + gw - now_x) / max(1, n_look - 1)
            painter.setBrush(QColor(245, 158, 11, 52))
            painter.setPen(Qt.PenStyle.NoPen)
            for i, is_trail in enumerate(snap.lookahead_trail_mask):
                if is_trail:
                    painter.drawRect(QRectF(now_x + i * seg_w, gy + 1.0, seg_w + 0.5, gh - 2.0))

        # Curva referencia pasada (tenue)
        v_pad = 4.0 * scale
        ref_hist_t_path = self._build_trace_path(snap.history_ref_throttle, gx, now_x, y_bottom - 2.0, gh - v_pad)
        ref_hist_b_path = self._build_trace_path(snap.history_ref_brake, gx, now_x, y_bottom - 2.0, gh - v_pad)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(34, 197, 94, 95), 1.5 * scale, Qt.PenStyle.DashLine))
        painter.drawPath(ref_hist_t_path)
        painter.setPen(QPen(QColor(239, 68, 68, 110), 1.5 * scale, Qt.PenStyle.DashLine))
        painter.drawPath(ref_hist_b_path)

        # Curva referencia futura (lookahead)
        look_t_path = self._build_trace_path(snap.lookahead_ref_throttle, now_x, gx + gw, y_bottom - 2.0, gh - v_pad)
        look_b_path = self._build_trace_path(snap.lookahead_ref_brake, now_x, gx + gw, y_bottom - 2.0, gh - v_pad)
        painter.setPen(QPen(QColor(74, 222, 128, 185), 2.0 * scale, Qt.PenStyle.DotLine))
        painter.drawPath(look_t_path)
        painter.setPen(QPen(QColor(248, 113, 113, 215), 2.3 * scale))
        painter.drawPath(look_b_path)

        # Curva real del piloto (izquierda de AHORA)
        act_t_path = self._build_trace_path(snap.history_actual_throttle, gx, now_x, y_bottom - 2.0, gh - v_pad)
        act_b_path = self._build_trace_path(snap.history_actual_brake, gx, now_x, y_bottom - 2.0, gh - v_pad)
        painter.setPen(QPen(QColor(34, 197, 94), 2.4 * scale))
        painter.drawPath(act_t_path)
        painter.setPen(QPen(QColor(239, 68, 68), 2.6 * scale))
        painter.drawPath(act_b_path)

        # Linea vertical AHORA
        painter.setPen(QPen(QColor(248, 250, 252, 220), 1.6 * scale))
        painter.drawLine(int(now_x), int(gy), int(now_x), int(y_bottom))
        painter.setFont(QFont("Segoe UI", _pt(7), QFont.Weight.Bold))
        painter.setPen(QColor(203, 213, 225))
        painter.drawText(
            QRectF(now_x - 28.0 * scale, gy + 2.0, 56.0 * scale, 14.0 * scale),
            Qt.AlignmentFlag.AlignCenter,
            "AHORA",
        )

        if snap.in_trail_braking_zone:
            tb_rect = QRectF(gx + 6.0 * scale, gy + 5.0 * scale, 98.0 * scale, 16.0 * scale)
            painter.setBrush(QColor(245, 158, 11, 210))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(tb_rect, 4.0 * scale, 4.0 * scale)
            painter.setPen(QColor(15, 23, 42))
            painter.drawText(tb_rect, Qt.AlignmentFlag.AlignCenter, "TRAIL BRAKING")

        # 3) Banner de indicacion de coach + feedback post-curva
        cue_y = y_bottom + 6.0 * scale
        cue_h = 18.0 * scale
        painter.setFont(QFont("Segoe UI", _pt(9), QFont.Weight.Bold))
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(QRectF(pad, cue_y, w - pad * 2.0, cue_h), Qt.AlignmentFlag.AlignVCenter, snap.hud_cue_text)

        lat_w = min(w * 0.34, 190.0 * scale)
        if snap.last_corner_feedback_text:
            painter.setFont(QFont("Segoe UI", _pt(8)))
            painter.setPen(QColor(251, 191, 36))
            painter.drawText(
                QRectF(pad, cue_y + cue_h, w - pad * 2.0 - lat_w - 10.0 * scale, 16.0 * scale),
                Qt.AlignmentFlag.AlignVCenter,
                snap.last_corner_feedback_text,
            )

        # 4) Barra lateral IZQ ---●---◆--- DER
        lat_x = w - pad - lat_w
        lat_y = cue_y + cue_h + 2.0 * scale
        painter.setFont(QFont("Segoe UI", _pt(7), QFont.Weight.Bold))
        painter.setPen(QColor(148, 163, 184))
        label_w = 24.0 * scale
        painter.drawText(QRectF(lat_x, lat_y - 2.0 * scale, label_w, 14.0 * scale), Qt.AlignmentFlag.AlignLeft, "IZQ")
        painter.drawText(
            QRectF(lat_x + lat_w - label_w, lat_y - 2.0 * scale, label_w, 14.0 * scale),
            Qt.AlignmentFlag.AlignRight,
            "DER",
        )

        bar_x0 = lat_x + label_w + 2.0 * scale
        bar_w = lat_w - (label_w + 2.0 * scale) * 2.0
        bar_mid_y = lat_y + 5.0 * scale
        painter.setPen(QPen(QColor(71, 85, 105), 2.0 * scale))
        painter.drawLine(int(bar_x0), int(bar_mid_y), int(bar_x0 + bar_w), int(bar_mid_y))

        # Posicion ideal de referencia (rombo azul)
        ref_t = (max(-1.0, min(1.0, snap.ref_lateral_norm)) + 1.0) * 0.5
        ref_px = bar_x0 + ref_t * bar_w
        sq_r = 3.5 * scale
        painter.setBrush(QColor(56, 189, 248))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(QRectF(ref_px - sq_r, bar_mid_y - sq_r, sq_r * 2.0, sq_r * 2.0))

        # Posicion actual del piloto (circulo amarillo)
        act_t = (max(-1.0, min(1.0, snap.actual_lateral_norm)) + 1.0) * 0.5
        act_px = bar_x0 + act_t * bar_w
        painter.setBrush(QColor(250, 204, 21))
        painter.drawEllipse(QPoint(int(act_px), int(bar_mid_y)), max(3, int(round(4.0 * scale))), max(3, int(round(4.0 * scale))))

        if not self._config.overlay_locked:
            painter.setFont(QFont("Segoe UI", _pt(7)))
            painter.setPen(QColor(245, 158, 11))
            painter.drawText(
                QRectF(pad, h - 16.0 * scale, w - pad * 2.0, 14.0 * scale),
                Qt.AlignmentFlag.AlignVCenter,
                "Arrastra para mover · Activa 'Bloquear overlay' para jugar",
            )
