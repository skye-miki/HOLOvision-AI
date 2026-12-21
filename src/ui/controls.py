import time

import cv2

from src.ui.holo_effects import (
    HOLO_CYAN,
    HOLO_GLASS,
    HOLO_GOLD,
    HOLO_GREEN,
    HOLO_MUTED,
    HOLO_SOFT_CYAN,
    HOLO_TEXT,
    draw_chamfered_panel,
)

PINCH_CLICK_THRESHOLD = 40
PINCH_RELEASE_THRESHOLD = 50


class VirtualButton:
    """Air-interactive holographic glass button supporting pinch-click and hover-dwell."""

    def __init__(
        self,
        key,
        label,
        rect,
        is_toggle=False,
        active=False,
        dwell_duration=0.45,
        cooldown=0.60,
        active_label=None,
        inactive_label=None,
    ):
        self.key = key
        self.label = label
        self.rect = tuple(rect)  # (x1, y1, x2, y2)
        self.is_toggle = is_toggle
        self.active = active
        self.dwell_duration = max(0.05, float(dwell_duration))
        self.cooldown = max(0.0, float(cooldown))
        self.active_label = active_label
        self.inactive_label = inactive_label

        self.hovered = False
        self.hover_progress = 0.0
        self._hover_start = None
        self._last_trigger = -1e9
        self._flash_until = 0.0

    def contains(self, x, y):
        x1, y1, x2, y2 = self.rect
        return x1 <= x <= x2 and y1 <= y <= y2

    @property
    def display_label(self):
        if self.is_toggle:
            if self.active and self.active_label:
                return self.active_label
            if not self.active and self.inactive_label:
                return self.inactive_label
        return self.label

    def _trigger(self, now):
        if self.is_toggle:
            self.active = not self.active
        self._last_trigger = now
        self._flash_until = now + 0.22
        self._hover_start = None
        self.hover_progress = 0.0
        return True

    def update(self, hands_pinch, now):
        """Update hover/click state from list of (index_x, index_y, pinch_dist).

        Returns True if the button triggered on this frame.
        """
        hovering_hands = [
            (ix, iy, pdist)
            for ix, iy, pdist in hands_pinch
            if self.contains(ix, iy)
        ]

        if not hovering_hands:
            self.hovered = False
            self.hover_progress = 0.0
            self._hover_start = None
            return False

        self.hovered = True
        in_cooldown = (now - self._last_trigger) < self.cooldown
        if in_cooldown:
            self._hover_start = None
            self.hover_progress = 0.0
            return False

        # 1. Instant pinch-click
        if any(pdist < PINCH_CLICK_THRESHOLD for _, _, pdist in hovering_hands):
            return self._trigger(now)

        # 2. Hands-free dwell-click
        if self._hover_start is None:
            self._hover_start = now
            self.hover_progress = 0.0
            return False

        elapsed = now - self._hover_start
        self.hover_progress = min(1.0, elapsed / self.dwell_duration)
        if self.hover_progress >= 1.0:
            return self._trigger(now)

        return False

    def draw(self, frame, now):
        x1, y1, x2, y2 = self.rect
        flashing = now < self._flash_until

        if flashing:
            fill_color = (45, 115, 65)
            border_color = HOLO_GREEN
            text_color = (255, 255, 255)
            accent = HOLO_GREEN
        elif self.is_toggle:
            if self.active:
                fill_color = (34, 52, 32)
                border_color = HOLO_GREEN if self.hovered else HOLO_CYAN
                text_color = HOLO_TEXT
                accent = HOLO_GREEN
            else:
                fill_color = (34, 24, 28)
                border_color = HOLO_CYAN if self.hovered else (95, 105, 130)
                text_color = HOLO_MUTED
                accent = None
        else:
            fill_color = (42, 32, 20) if self.hovered else HOLO_GLASS
            border_color = HOLO_GOLD if self.hovered else HOLO_SOFT_CYAN
            text_color = HOLO_TEXT
            accent = HOLO_GOLD if self.hovered else None

        draw_chamfered_panel(
            frame,
            (x1, y1, x2, y2),
            fill_color=fill_color,
            border_color=border_color,
            alpha=0.62,
            cut=7,
            border_thickness=2 if self.hovered or flashing else 1,
            accent_color=accent,
        )

        # Dwell progress bar along bottom edge
        if self.hovered and self.hover_progress > 0.0:
            bar_w = int((x2 - x1 - 14) * self.hover_progress)
            cv2.rectangle(frame, (x1 + 7, y2 - 5), (x1 + 7 + bar_w, y2 - 2), HOLO_GOLD, -1)

        text = self.display_label
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.41
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        tx = x1 + max(4, (x2 - x1 - tw) // 2)
        ty = y1 + (y2 - y1 + th) // 2 - 1
        cv2.putText(frame, text, (tx, ty), font, scale, text_color, 1, cv2.LINE_AA)


class VirtualSlider:
    """Pinch-draggable holographic slider for live numeric controls."""

    def __init__(
        self,
        key,
        label,
        rect,
        min_val=0.15,
        max_val=0.90,
        value=0.50,
    ):
        self.key = key
        self.label = label
        self.rect = tuple(rect)  # (x1, y1, x2, y2)
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.value = self._clamp(float(value))

        self.hovered = False
        self.dragging = False

    def _clamp(self, val):
        return max(self.min_val, min(self.max_val, val))

    @property
    def track_bounds(self):
        x1, y1, x2, y2 = self.rect
        track_x1 = x1 + 132
        track_x2 = x2 - 18
        track_y = (y1 + y2) // 2
        return track_x1, track_x2, track_y

    def knob_x(self):
        tx1, tx2, _ = self.track_bounds
        ratio = (self.value - self.min_val) / max(1e-6, self.max_val - self.min_val)
        return int(round(tx1 + ratio * (tx2 - tx1)))

    def value_from_x(self, x):
        tx1, tx2, _ = self.track_bounds
        ratio = (x - tx1) / max(1, tx2 - tx1)
        ratio = max(0.0, min(1.0, ratio))
        raw = self.min_val + ratio * (self.max_val - self.min_val)
        return round(self._clamp(raw), 2)

    def contains(self, x, y, padding=10):
        tx1, tx2, _ = self.track_bounds
        _, y1, _, y2 = self.rect
        return (tx1 - padding <= x <= tx2 + padding) and (y1 - padding <= y <= y2 + padding)

    def update(self, hands_pinch):
        """Update slider drag state and value. Returns True if value changed."""
        if not hands_pinch:
            self.hovered = False
            self.dragging = False
            return False

        old_value = self.value

        if self.dragging:
            pinching = [
                (abs(ix - self.knob_x()), ix)
                for ix, _, pdist in hands_pinch
                if pdist <= PINCH_RELEASE_THRESHOLD
            ]
            if pinching:
                pinching.sort(key=lambda item: item[0])
                self.value = self.value_from_x(pinching[0][1])
                self.hovered = True
                return self.value != old_value
            self.dragging = False

        over_track = [
            (ix, iy, pdist)
            for ix, iy, pdist in hands_pinch
            if self.contains(ix, iy)
        ]

        if not over_track:
            self.hovered = False
            return False

        self.hovered = True
        for ix, _, pdist in over_track:
            if pdist < PINCH_CLICK_THRESHOLD:
                self.dragging = True
                self.value = self.value_from_x(ix)
                return self.value != old_value

        return False

    def draw(self, frame):
        x1, y1, x2, y2 = self.rect
        tx1, tx2, ty = self.track_bounds
        kx = self.knob_x()

        border_color = HOLO_GREEN if self.dragging else (HOLO_GOLD if self.hovered else HOLO_SOFT_CYAN)
        draw_chamfered_panel(
            frame,
            (x1, y1, x2, y2),
            fill_color=HOLO_GLASS,
            border_color=border_color,
            alpha=0.60,
            cut=7,
            border_thickness=2 if self.dragging or self.hovered else 1,
            accent_color=HOLO_CYAN if not self.dragging else HOLO_GREEN,
        )

        label_text = f"{self.label}: {int(round(self.value * 100))}%"
        cv2.putText(
            frame,
            label_text,
            (x1 + 12, ty + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            HOLO_TEXT,
            1,
            cv2.LINE_AA,
        )

        # Track background & filled active segment
        cv2.line(frame, (tx1, ty), (tx2, ty), (65, 78, 92), 4, cv2.LINE_AA)
        fill_color = HOLO_GREEN if self.dragging else HOLO_CYAN
        cv2.line(frame, (tx1, ty), (kx, ty), fill_color, 4, cv2.LINE_AA)

        # Draggable glowing target knob
        knob_radius = 9 if self.dragging else 7
        cv2.circle(frame, (kx, ty), knob_radius, fill_color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, (kx, ty), knob_radius + 2, HOLO_GOLD if self.dragging else (255, 255, 255), 1, cv2.LINE_AA)


class FloatingControlPanel:
    """Responsive top-right holographic command bar with air buttons and confidence slider."""

    PANEL_RECT = (250, 10, 630, 98)

    def __init__(
        self,
        yolo_enabled=True,
        show_landmarks=True,
        confidence=0.50,
        frame_width=640,
        time_func=None,
    ):
        self._time = time_func or time.perf_counter
        self._layout_width = None
        self.panel_rect = self.PANEL_RECT

        self.buttons = [
            VirtualButton(
                key="toggle_yolo",
                label="YOLO",
                rect=(254, 10, 342, 48),
                is_toggle=True,
                active=yolo_enabled,
                active_label="YOLO: ON",
                inactive_label="YOLO: OFF",
            ),
            VirtualButton(
                key="toggle_landmarks",
                label="HANDS",
                rect=(350, 10, 438, 48),
                is_toggle=True,
                active=show_landmarks,
                active_label="HANDS: ON",
                inactive_label="HANDS: OFF",
            ),
            VirtualButton(
                key="spawn_object",
                label="+ ORB",
                rect=(446, 10, 534, 48),
                is_toggle=False,
            ),
            VirtualButton(
                key="reset_objects",
                label="RESET",
                rect=(542, 10, 630, 48),
                is_toggle=False,
            ),
        ]
        self._buttons_by_key = {btn.key: btn for btn in self.buttons}

        self.confidence_slider = VirtualSlider(
            key="confidence",
            label="YOLO CONF",
            rect=(254, 58, 630, 96),
            min_val=0.15,
            max_val=0.90,
            value=confidence,
        )

        self.is_interacting = False
        self.sync_layout(frame_width)

    def sync_layout(self, frame_width):
        """Anchor toolbar cleanly to the top-right corner for any frame width (640p or 720p+)."""
        frame_width = int(frame_width)
        if self._layout_width == frame_width:
            return
        self._layout_width = frame_width

        btn_w = 88
        gap = 8
        total_w = 4 * btn_w + 3 * gap  # 376px
        right = frame_width - 10 if frame_width <= 700 else frame_width - 16
        left = max(254, right - total_w)
        top = 10 if frame_width <= 700 else 14

        for idx, btn in enumerate(self.buttons):
            bx1 = left + idx * (btn_w + gap)
            btn.rect = (bx1, top, bx1 + btn_w, top + 38)

        slider_top = top + 48
        self.confidence_slider.rect = (left, slider_top, left + total_w, slider_top + 38)
        self.panel_rect = (left - 4, top, left + total_w, slider_top + 40)

    @property
    def yolo_enabled(self):
        return self._buttons_by_key["toggle_yolo"].active

    @property
    def show_landmarks(self):
        return self._buttons_by_key["toggle_landmarks"].active

    @property
    def confidence(self):
        return self.confidence_slider.value

    def update(self, hands_pinch, paused=False):
        """Update all controls and return a dict of triggered events."""
        now = self._time()

        if paused:
            for btn in self.buttons:
                btn.hovered = False
                btn.hover_progress = 0.0
                btn._hover_start = None
            self.confidence_slider.hovered = False
            self.confidence_slider.dragging = False
            self.is_interacting = False
            return {
                "triggered": [],
                "confidence_changed": False,
                "is_interacting": False,
            }

        triggered = []
        conf_changed = self.confidence_slider.update(hands_pinch)

        if not self.confidence_slider.dragging:
            for btn in self.buttons:
                if btn.update(hands_pinch, now):
                    triggered.append(btn.key)
        else:
            for btn in self.buttons:
                btn.hovered = False
                btn.hover_progress = 0.0
                btn._hover_start = None

        self.is_interacting = (
            self.confidence_slider.dragging
            or self.confidence_slider.hovered
            or any(btn.hovered for btn in self.buttons)
            or bool(triggered)
        )

        return {
            "triggered": triggered,
            "confidence_changed": conf_changed,
            "is_interacting": self.is_interacting,
        }

    def draw(self, frame, hands_pinch=None):
        now = self._time()

        for btn in self.buttons:
            btn.draw(frame, now)

        self.confidence_slider.draw(frame)

        # Draw subtle fingertip cursor highlight when aiming at the floating UI
        if hands_pinch and self.is_interacting:
            px1, py1, px2, py2 = self.panel_rect
            for ix, iy, pdist in hands_pinch:
                if (px1 - 20 <= ix <= px2 + 20) and (py1 - 20 <= iy <= py2 + 20):
                    ring_color = HOLO_GREEN if pdist < PINCH_CLICK_THRESHOLD else HOLO_GOLD
                    cv2.circle(frame, (int(ix), int(iy)), 11, ring_color, 2, cv2.LINE_AA)
                    cv2.circle(frame, (int(ix), int(iy)), 3, (255, 255, 255), cv2.FILLED)
