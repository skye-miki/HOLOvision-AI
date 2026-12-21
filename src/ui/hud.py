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
    draw_holo_ring,
)


class HUD:
    """Compact, high-readability HoloVision holographic telemetry dock."""

    PANEL_RECT = (14, 14, 235, 256)

    def draw(
        self,
        frame,
        hand_detected,
        gesture,
        object_count,
        fps,
        finger_states=None,
        hand_count=None,
        target_name=None,
        scanner_status=None,
        tick=0.0,
        voice_state=None,
    ):
        x1, y1, x2, y2 = self.PANEL_RECT

        draw_chamfered_panel(
            frame,
            (x1, y1, x2, y2),
            fill_color=HOLO_GLASS,
            border_color=HOLO_SOFT_CYAN,
            alpha=0.60,
            cut=12,
            border_thickness=1,
            accent_color=HOLO_CYAN,
        )

        # Mini rotating holographic ring emblem
        draw_holo_ring(
            frame,
            center=(x1 + 24, y1 + 24),
            radius=13,
            tick=tick,
            primary_color=HOLO_CYAN,
            accent_color=HOLO_GOLD if scanner_status == "LOCKED" else HOLO_SOFT_CYAN,
            speed=55.0,
        )

        cv2.putText(
            frame,
            "HOLOVISION AI",
            (x1 + 44, y1 + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            HOLO_CYAN,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "SPATIAL INTERFACE",
            (x1 + 45, y1 + 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            HOLO_MUTED,
            1,
            cv2.LINE_AA,
        )

        cv2.line(frame, (x1 + 12, y1 + 46), (x2 - 12, y1 + 46), HOLO_SOFT_CYAN, 1)

        if hand_count is None:
            hand_count = 1 if hand_detected else 0

        if hand_count == 0:
            hand_text = "STANDBY"
            hand_color = (90, 110, 235)
        elif hand_count == 1:
            hand_text = "1 ACTIVE"
            hand_color = HOLO_GREEN
        else:
            hand_text = f"{hand_count} ACTIVE"
            hand_color = HOLO_GREEN

        cv2.putText(frame, "HANDS", (x1 + 14, y1 + 67), cv2.FONT_HERSHEY_SIMPLEX, 0.39, HOLO_MUTED, 1, cv2.LINE_AA)
        cv2.putText(frame, hand_text, (x1 + 86, y1 + 67), cv2.FONT_HERSHEY_SIMPLEX, 0.45, hand_color, 1, cv2.LINE_AA)

        # Gesture pill badge
        cv2.putText(frame, "GESTURE", (x1 + 14, y1 + 93), cv2.FONT_HERSHEY_SIMPLEX, 0.39, HOLO_MUTED, 1, cv2.LINE_AA)
        gesture_label = str(gesture).upper()[:12]
        badge_color = HOLO_CYAN if gesture not in ("No Hand", "Unknown") else HOLO_MUTED
        cv2.rectangle(frame, (x1 + 84, y1 + 78), (x2 - 14, y1 + 99), (42, 34, 22), -1)
        cv2.rectangle(frame, (x1 + 84, y1 + 78), (x2 - 14, y1 + 99), badge_color, 1)
        cv2.putText(frame, gesture_label, (x1 + 90, y1 + 93), cv2.FONT_HERSHEY_SIMPLEX, 0.42, badge_color, 1, cv2.LINE_AA)

        # Scanner Target
        cv2.putText(frame, "TARGET", (x1 + 14, y1 + 119), cv2.FONT_HERSHEY_SIMPLEX, 0.39, HOLO_MUTED, 1, cv2.LINE_AA)
        target_display = (target_name or "NONE").upper()[:15]
        if scanner_status == "SCANNING":
            target_color = HOLO_CYAN
        elif scanner_status == "LOCKED":
            target_color = HOLO_GOLD
        elif target_name and target_name != "YOLO OFF":
            target_color = HOLO_GREEN
        else:
            target_color = HOLO_MUTED
        cv2.putText(frame, target_display, (x1 + 86, y1 + 119), cv2.FONT_HERSHEY_SIMPLEX, 0.42, target_color, 1, cv2.LINE_AA)

        # Orbs + FPS segmented telemetry bar
        fps_int = int(fps)
        fps_color = HOLO_GREEN if fps_int >= 20 else (HOLO_GOLD if fps_int >= 12 else (90, 110, 235))
        cv2.putText(frame, f"ORBS  {object_count}", (x1 + 14, y1 + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.40, HOLO_TEXT, 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS {fps_int:>2}", (x1 + 90, y1 + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.40, fps_color, 1, cv2.LINE_AA)

        seg_x = x1 + 148
        seg_y = y1 + 135
        filled_segs = max(0, min(6, int(round((fps / 30.0) * 6))))
        for idx in range(6):
            sx1 = seg_x + idx * 10
            col = fps_color if idx < filled_segs else (50, 56, 66)
            cv2.rectangle(frame, (sx1, seg_y), (sx1 + 7, seg_y + 10), col, -1)

        cv2.line(frame, (x1 + 12, y1 + 158), (x2 - 12, y1 + 158), HOLO_SOFT_CYAN, 1)

        # Visual 5-finger bar matrix
        cv2.putText(frame, "FINGER TELEMETRY", (x1 + 14, y1 + 174), cv2.FONT_HERSHEY_SIMPLEX, 0.34, HOLO_MUTED, 1, cv2.LINE_AA)

        labels = ("THM", "IDX", "MID", "RNG", "PNK")
        states = finger_states if finger_states is not None else [None] * 5
        bar_base_y = y1 + 220
        bar_max_h = 34
        start_x = x1 + 20
        col_step = 38

        for idx, (lbl, state) in enumerate(zip(labels, states)):
            bx1 = start_x + idx * col_step
            bx2 = bx1 + 24

            cv2.rectangle(frame, (bx1, bar_base_y - bar_max_h), (bx2, bar_base_y), (40, 44, 52), -1)

            if state is True:
                cv2.rectangle(frame, (bx1 + 2, bar_base_y - bar_max_h + 2), (bx2 - 2, bar_base_y - 2), HOLO_GREEN, -1)
                lbl_color = HOLO_GREEN
            elif state is False:
                cv2.rectangle(frame, (bx1 + 2, bar_base_y - 9), (bx2 - 2, bar_base_y - 2), (80, 95, 165), -1)
                lbl_color = HOLO_MUTED
            else:
                cv2.rectangle(frame, (bx1 + 2, bar_base_y - 4), (bx2 - 2, bar_base_y - 2), (65, 72, 82), -1)
                lbl_color = (120, 135, 145)

            cv2.putText(
                frame,
                lbl,
                (bx1 + 1, bar_base_y + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                lbl_color,
                1,
                cv2.LINE_AA,
            )

        if voice_state is not None:
            self._draw_voice_module(frame, voice_state)

    def _draw_voice_module(self, frame, voice_state):
        x1, _, x2, y2 = self.PANEL_RECT
        vx1, vy1 = x1, y2 + 8
        vx2, vy2 = x2, y2 + 54

        status = str(voice_state.get("status", "OFF")).upper()
        mic_level = float(voice_state.get("mic_level", 0.0))
        transcript = str(voice_state.get("transcript", "")).strip()

        if status == "HEARING":
            dot_color = HOLO_GREEN
            border_color = HOLO_GREEN
        elif status == "THINKING":
            dot_color = HOLO_GOLD
            border_color = HOLO_GOLD
        elif status == "LISTENING":
            dot_color = HOLO_CYAN
            border_color = HOLO_SOFT_CYAN
        else:
            dot_color = (110, 120, 135)
            border_color = (85, 95, 110)

        draw_chamfered_panel(
            frame,
            (vx1, vy1, vx2, vy2),
            fill_color=HOLO_GLASS,
            border_color=border_color,
            alpha=0.58,
            cut=8,
            border_thickness=1,
        )

        # Status dot + label
        cv2.circle(frame, (vx1 + 14, vy1 + 16), 4, dot_color, cv2.FILLED, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"VOICE: {status[:9]}",
            (vx1 + 24, vy1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            dot_color,
            1,
            cv2.LINE_AA,
        )

        # 6-bar real-time audio level meter
        meter_x = vx2 - 60
        meter_base_y = vy1 + 21
        active_bars = max(0, min(6, int(round(mic_level * 6))))
        for idx in range(6):
            bx = meter_x + idx * 8
            bar_h = 4 + idx * 2
            col = HOLO_GREEN if idx < active_bars else (48, 54, 64)
            cv2.rectangle(frame, (bx, meter_base_y - bar_h), (bx + 5, meter_base_y), col, -1)

        # Last transcript or concise hint
        subtext = f'"{transcript[:22]}"' if transcript else 'Say "help" | V: Mic'
        sub_color = HOLO_TEXT if transcript else HOLO_MUTED
        cv2.putText(
            frame,
            subtext,
            (vx1 + 12, vy2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            sub_color,
            1,
            cv2.LINE_AA,
        )
