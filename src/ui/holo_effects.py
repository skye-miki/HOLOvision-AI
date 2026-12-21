from datetime import datetime
import math

import cv2
import numpy as np

PINCH_GRAB_THRESHOLD = 40
PINCH_TETHER_THRESHOLD = 85

# Cohesive HoloVision AI holographic palette (BGR)
HOLO_CYAN = (255, 220, 0)
HOLO_SOFT_CYAN = (195, 160, 20)
HOLO_GOLD = (0, 195, 255)
HOLO_GREEN = (120, 255, 80)
HOLO_GLASS = (28, 20, 12)
HOLO_TEXT = (238, 248, 255)
HOLO_MUTED = (160, 185, 200)


def draw_chamfered_panel(
    frame,
    rect,
    fill_color=HOLO_GLASS,
    border_color=HOLO_SOFT_CYAN,
    alpha=0.58,
    cut=10,
    border_thickness=1,
    accent_color=None,
):
    """Draw a fast ROI-blended chamfered (cut-corner) holographic glass panel."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, rect)
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 2, min(w, x2))
    y2 = max(y1 + 2, min(h, y2))

    c = max(0, min(int(cut), (x2 - x1) // 3, (y2 - y1) // 3))

    lx2 = x2 - x1 - 1
    ly2 = y2 - y1 - 1
    local_pts = np.array(
        [
            [c, 0],
            [lx2 - c, 0],
            [lx2, c],
            [lx2, ly2 - c],
            [lx2 - c, ly2],
            [c, ly2],
            [0, ly2 - c],
            [0, c],
        ],
        dtype=np.int32,
    )

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return

    overlay = roi.copy()
    cv2.fillPoly(overlay, [local_pts], fill_color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.polylines(
        roi,
        [local_pts],
        isClosed=True,
        color=border_color,
        thickness=border_thickness,
        lineType=cv2.LINE_AA,
    )

    if accent_color is not None and c >= 4:
        arm = min(14, max(6, (x2 - x1) // 10))
        cv2.line(roi, (c, 0), (c + arm, 0), accent_color, 2, cv2.LINE_AA)
        cv2.line(roi, (lx2 - c - arm, ly2), (lx2 - c, ly2), accent_color, 2, cv2.LINE_AA)


def draw_holo_ring(
    frame,
    center,
    radius,
    tick=0.0,
    primary_color=HOLO_CYAN,
    accent_color=HOLO_GOLD,
    speed=45.0,
):
    """Draw a rotating segmented concentric holographic reticle."""
    cx, cy = int(center[0]), int(center[1])
    r = max(6, int(radius))
    angle = (tick * speed) % 360.0

    # Outer rotating segmented cyan arcs (3 segments)
    for offset in (0, 120, 240):
        start = angle + offset
        cv2.ellipse(
            frame,
            (cx, cy),
            (r, r),
            0,
            start,
            start + 72,
            primary_color,
            2,
            cv2.LINE_AA,
        )

    # Inner counter-rotating accent arcs
    inner_r = max(4, int(r * 0.68))
    rev_angle = (-tick * speed * 1.4) % 360.0
    for offset in (0, 180):
        start = rev_angle + offset
        cv2.ellipse(
            frame,
            (cx, cy),
            (inner_r, inner_r),
            0,
            start,
            start + 100,
            accent_color,
            1,
            cv2.LINE_AA,
        )

    # Center core dot
    cv2.circle(frame, (cx, cy), max(2, r // 7), primary_color, cv2.FILLED, cv2.LINE_AA)


def draw_holo_frame_overlay(frame, tick=0.0, version_tag="v0.16.0", show_guide=True):
    """Draw subtle holographic visor framing, telemetry edge ticks, clock, and guide bar."""
    h, w = frame.shape[:2]
    margin = 4
    arm = 16 if w >= 900 else 14

    corners = [
        ((margin, margin), (margin + arm, margin), (margin, margin + arm)),
        ((w - margin, margin), (w - margin - arm, margin), (w - margin, margin + arm)),
        ((margin, h - margin), (margin + arm, h - margin), (margin, h - margin - arm)),
        (
            (w - margin, h - margin),
            (w - margin - arm, h - margin),
            (w - margin, h - margin - arm),
        ),
    ]
    for origin, horiz, vert in corners:
        cv2.line(frame, origin, horiz, HOLO_CYAN, 2, cv2.LINE_AA)
        cv2.line(frame, origin, vert, HOLO_CYAN, 2, cv2.LINE_AA)

    # Subtle vertical calibration ticks along far left & right edges
    mid_y = h // 2
    for offset in (-60, -30, 0, 30, 60):
        ty = mid_y + offset
        if 120 < ty < h - 80:
            tick_len = 10 if offset == 0 else 5
            cv2.line(frame, (margin, ty), (margin + tick_len, ty), HOLO_SOFT_CYAN, 1)
            cv2.line(frame, (w - margin - tick_len, ty), (w - margin, ty), HOLO_SOFT_CYAN, 1)

    # Bottom-left active pulse status
    pulse = 0.5 + 0.5 * math.sin(tick * 3.5)
    dot_color = (60, int(190 + 65 * pulse), int(60 + 40 * pulse))
    status_y = h - 14
    cv2.circle(frame, (18, status_y - 4), 4, dot_color, cv2.FILLED, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"HOLOVISION // {version_tag}",
        (28, status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        HOLO_SOFT_CYAN,
        1,
        cv2.LINE_AA,
    )

    # Bottom-right live local clock
    clock_str = datetime.now().strftime("%H:%M:%S")
    (cw, _), _ = cv2.getTextSize(clock_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(
        frame,
        clock_str,
        (w - cw - 16, status_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        HOLO_SOFT_CYAN,
        1,
        cv2.LINE_AA,
    )

    # Bottom-center easy-to-read Quick Guide Pill
    if show_guide:
        if w >= 900:
            guide = "PINCH: Grab Orb | POINT: Scan | PEACE: Snap | FIST: Unlock | V: Voice | M: Mute | G: Guide | H: FX | Q: Quit"
            scale = 0.41
        else:
            guide = "PINCH: Grab | POINT: Scan | PEACE: Snap | V: Voice | G: Guide"
            scale = 0.34

        (gw, gh), _ = cv2.getTextSize(guide, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        gx1 = max(12, (w - gw) // 2 - 14)
        gx2 = min(w - 12, gx1 + gw + 28)
        gy2 = h - 30 if w < 900 else h - 8
        gy1 = gy2 - gh - 12

        draw_chamfered_panel(
            frame,
            (gx1, gy1, gx2, gy2),
            fill_color=HOLO_GLASS,
            border_color=HOLO_SOFT_CYAN,
            alpha=0.52,
            cut=7,
            border_thickness=1,
        )
        text_x = gx1 + max(8, ((gx2 - gx1) - gw) // 2)
        text_y = gy2 - 6
        cv2.putText(
            frame,
            guide,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            HOLO_TEXT,
            1,
            cv2.LINE_AA,
        )


def draw_hand_cursors(frame, all_hands, hands_pinch, tick=0.0):
    """Draw rotating holographic fingertip cursors and live pinch-energy rings."""
    for lmList, (ix, iy, pinch_dist) in zip(all_hands, hands_pinch):
        if len(lmList) <= 8:
            continue

        tx, ty = int(lmList[4][1]), int(lmList[4][2])
        ix, iy = int(ix), int(iy)
        is_pinching = pinch_dist < PINCH_GRAB_THRESHOLD

        color = HOLO_GREEN if is_pinching else HOLO_CYAN

        pulse_r = 14 if is_pinching else int(16 + 2 * math.sin(tick * 5.0))
        cv2.circle(frame, (ix, iy), pulse_r, color, 1, cv2.LINE_AA)

        rot = (tick * 90.0) % 360.0
        for offset in (0, 180):
            cv2.ellipse(
                frame,
                (ix, iy),
                (pulse_r + 4, pulse_r + 4),
                0,
                rot + offset,
                rot + offset + 55,
                HOLO_GOLD if is_pinching else HOLO_SOFT_CYAN,
                1,
                cv2.LINE_AA,
            )

        cv2.circle(frame, (ix, iy), 3, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

        if pinch_dist < PINCH_TETHER_THRESHOLD:
            proximity = max(
                0.0,
                min(
                    1.0,
                    (PINCH_TETHER_THRESHOLD - pinch_dist)
                    / max(1.0, PINCH_TETHER_THRESHOLD - PINCH_GRAB_THRESHOLD),
                ),
            )
            end_angle = int(360 * proximity)
            cv2.ellipse(
                frame,
                (ix, iy),
                (pulse_r - 4, pulse_r - 4),
                -90,
                0,
                end_angle,
                HOLO_GREEN,
                2,
                cv2.LINE_AA,
            )

            mx, my = (tx + ix) // 2, (ty + iy) // 2
            cv2.line(frame, (tx, ty), (ix, iy), color, 1, cv2.LINE_AA)
            cv2.circle(frame, (tx, ty), 4, color, 1, cv2.LINE_AA)
            if is_pinching:
                cv2.circle(frame, (mx, my), 5, HOLO_GREEN, cv2.FILLED, cv2.LINE_AA)


def draw_voice_help_overlay(frame):
    """Render a centered, cleanly aligned holographic Voice Command Cheat Sheet."""
    h, w = frame.shape[:2]
    wide = w >= 900
    card_w = min(600, w - 40) if wide else min(520, w - 28)
    card_h = min(356, h - 70) if wide else min(312, h - 64)
    x1 = (w - card_w) // 2
    y1 = max(24, (h - card_h) // 2)
    x2 = x1 + card_w
    y2 = y1 + card_h

    draw_chamfered_panel(
        frame,
        (x1, y1, x2, y2),
        fill_color=HOLO_GLASS,
        border_color=HOLO_CYAN,
        alpha=0.82,
        cut=14,
        border_thickness=2,
        accent_color=HOLO_GOLD,
    )

    cv2.putText(
        frame,
        "VOICE COMMANDS // HOLOVISION AI",
        (x1 + 22, y1 + 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56 if wide else 0.45,
        HOLO_CYAN,
        2 if wide else 1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (x1 + 16, y1 + 42), (x2 - 16, y1 + 42), HOLO_SOFT_CYAN, 1)

    sections = [
        (
            "SCANNER & SCENE",
            HOLO_GOLD,
            [
                ('"find phone" / "lock bottle"', "Search & lock named object"),
                ('"what is this" / "identify"', "Describe target or scene"),
                ('"count objects" / "how many cups"', "Count visible detections"),
                ('"take a photo" / "full screenshot"', "Save crop or full HUD view"),
                ('"unlock"', "Clear current locked target"),
            ],
        ),
        (
            "WORKSPACE & SYSTEM",
            HOLO_GREEN,
            [
                ('"spawn orb" / "reset"', "Add orb or reset workspace"),
                ('"yolo on/off" / "hands on/off"', "Toggle vision layers"),
                ('"set confidence 70"', "Adjust YOLO threshold live"),
                ('"what time is it" / "date"', "Spoken local time & date"),
                ('"status" / "mute" / "shut down"', "Report, mute, or exit app"),
            ],
        ),
    ]

    cy = y1 + 66
    scale = 0.41 if wide else 0.33
    line_step = 21 if wide else 18
    desc_x = x1 + (305 if wide else 255)

    for heading, heading_color, rows in sections:
        cv2.putText(
            frame,
            heading,
            (x1 + 22, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale + 0.03,
            heading_color,
            1,
            cv2.LINE_AA,
        )
        cy += line_step
        for cmd_text, desc_text in rows:
            cv2.putText(
                frame,
                cmd_text,
                (x1 + 26, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                HOLO_CYAN,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                desc_text,
                (desc_x, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                HOLO_TEXT,
                1,
                cv2.LINE_AA,
            )
            cy += line_step
        cy += 10

    cv2.line(frame, (x1 + 16, y2 - 30), (x2 - 16, y2 - 30), HOLO_SOFT_CYAN, 1)
    footer = 'Say "hide help" or press ? to close'
    (fw, _), _ = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
    cv2.putText(
        frame,
        footer,
        (x1 + (card_w - fw) // 2, y2 - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        HOLO_MUTED,
        1,
        cv2.LINE_AA,
    )
