import math
import time
from datetime import datetime
from pathlib import Path

import cv2


class ObjectScanner:
    """Handles gesture-driven scanning, lock-on tracking, info cards, and snapshots
    for YOLOv8-detected real-world objects (Milestone 13).
    """

    def __init__(
        self,
        scan_duration=0.75,
        unlock_hold=0.25,
        snapshot_hold=0.20,
        snapshot_cooldown=1.5,
        lock_grace_period=1.0,
        lock_track_distance=180.0,
        screenshot_dir="screenshots",
        time_func=None,
    ):
        self.scan_duration = max(0.05, float(scan_duration))
        self.unlock_hold = max(0.0, float(unlock_hold))
        self.snapshot_hold = max(0.0, float(snapshot_hold))
        self.snapshot_cooldown = max(0.0, float(snapshot_cooldown))
        self.lock_grace_period = max(0.0, float(lock_grace_period))
        self.lock_track_distance = float(lock_track_distance)
        self.screenshot_dir = Path(screenshot_dir)
        self._time = time_func or time.perf_counter

        # Scanning state
        self.scanning_name = None
        self.scan_start_time = None
        self.scan_progress = 0.0

        # Lock-on state
        self.locked_detection = None
        self.locked_since = None
        self.last_locked_seen = None

        # Gesture timers / feedback state
        self._fist_start_time = None
        self._peace_start_time = None
        self._last_snapshot_time = -1e9
        self.last_snapshot_path = None
        self._toast_text = None
        self._toast_until = 0.0
        self._flash_until = 0.0

    @staticmethod
    def _box_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def _match_locked_detection(self, detections):
        """Find the detection closest to the previously locked object of the same class."""
        if self.locked_detection is None:
            return None

        target_name = self.locked_detection["name"]
        ref_cx, ref_cy = self._box_center(self.locked_detection["box"])

        best_match = None
        best_dist = self.lock_track_distance

        for det in detections:
            if det["name"] != target_name:
                continue
            cx, cy = self._box_center(det["box"])
            dist = math.hypot(cx - ref_cx, cy - ref_cy)
            if dist <= best_dist:
                best_dist = dist
                best_match = det

        return best_match

    def unlock(self):
        """Clear any locked target and reset scanning state."""
        self.locked_detection = None
        self.locked_since = None
        self.last_locked_seen = None
        self.scanning_name = None
        self.scan_start_time = None
        self.scan_progress = 0.0
        self._fist_start_time = None

    def _lock_on(self, detection, now):
        self.locked_detection = dict(detection)
        self.locked_since = now
        self.last_locked_seen = now
        self.scanning_name = None
        self.scan_start_time = None
        self.scan_progress = 1.0

    def capture_snapshot(self, clean_frame, detection=None, now=None):
        """Save a clean cropped image of the locked or specified detection."""
        now = self._time() if now is None else now
        target = detection or self.locked_detection
        if target is None or clean_frame is None:
            return None

        if now - self._last_snapshot_time < self.snapshot_cooldown:
            return None

        h, w = clean_frame.shape[:2]
        x1, y1, x2, y2 = target["box"]
        margin = 10
        cx1 = max(0, x1 - margin)
        cy1 = max(0, y1 - margin)
        cx2 = min(w, x2 + margin)
        cy2 = min(h, y2 + margin)

        if cx2 <= cx1 or cy2 <= cy1:
            return None

        crop = clean_frame[cy1:cy2, cx1:cx2]
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

        safe_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in target["name"]
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        filename = f"{safe_name}_{timestamp}.png"
        out_path = self.screenshot_dir / filename

        saved = cv2.imwrite(str(out_path), crop)
        if not saved:
            return None

        self._last_snapshot_time = now
        self.last_snapshot_path = out_path
        self._toast_text = f"SNAPSHOT SAVED: {filename}"
        self._toast_until = now + 2.0
        self._flash_until = now + 0.22
        return out_path

    def update(self, detections, pointed_target, gesture, clean_frame=None, paused=False):
        """Advance scanner state for the current frame.

        Args:
            detections: Current list of YOLO detections.
            pointed_target: Detection currently under a user's index fingertip (or None).
            gesture: Current recognized primary-hand gesture name.
            clean_frame: Raw mirrored frame (before HUD/boxes) used for clean snapshots.
            paused: When True (e.g., dragging a virtual object), skip gesture triggers.

        Returns:
            dict describing current scanner state (`status`, `active_detection`,
            `scan_progress`, `snapshot_path`, `hud_label`).
        """
        now = self._time()
        snapshot_path = None

        # 1. Refresh locked object against latest YOLO detections
        if self.locked_detection is not None:
            matched = self._match_locked_detection(detections)
            if matched is not None:
                self.locked_detection = dict(matched)
                self.last_locked_seen = now
            elif now - self.last_locked_seen > self.lock_grace_period:
                self.unlock()

        # 2. Handle gesture commands (unless paused while dragging a virtual object)
        if not paused:
            # Fist held briefly unlocks the current target
            if gesture == "Fist" and self.locked_detection is not None:
                if self._fist_start_time is None:
                    self._fist_start_time = now
                if now - self._fist_start_time >= self.unlock_hold:
                    self.unlock()
                    self._toast_text = "TARGET UNLOCKED"
                    self._toast_until = now + 1.2
            else:
                self._fist_start_time = None

            # Thumbs Up while pointing immediately locks onto the pointed target
            if gesture == "Thumbs Up" and pointed_target is not None:
                self._lock_on(pointed_target, now)
                self._toast_text = f"LOCKED: {pointed_target['name'].upper()}"
                self._toast_until = now + 1.2

            # Hover / pointing scan progression
            if pointed_target is not None:
                is_already_locked_same = (
                    self.locked_detection is not None
                    and self.locked_detection["name"] == pointed_target["name"]
                    and math.hypot(
                        self._box_center(self.locked_detection["box"])[0]
                        - self._box_center(pointed_target["box"])[0],
                        self._box_center(self.locked_detection["box"])[1]
                        - self._box_center(pointed_target["box"])[1],
                    )
                    <= self.lock_track_distance
                )

                if not is_already_locked_same:
                    if self.scanning_name != pointed_target["name"]:
                        self.scanning_name = pointed_target["name"]
                        self.scan_start_time = now
                        self.scan_progress = 0.0
                    else:
                        elapsed = now - self.scan_start_time
                        self.scan_progress = min(1.0, elapsed / self.scan_duration)
                        if self.scan_progress >= 1.0:
                            self._lock_on(pointed_target, now)
                            self._toast_text = f"LOCKED: {pointed_target['name'].upper()}"
                            self._toast_until = now + 1.2
            else:
                self.scanning_name = None
                self.scan_start_time = None
                self.scan_progress = 0.0 if self.locked_detection is None else 1.0

            # Peace gesture held briefly captures a snapshot of locked (or pointed) target
            snap_target = self.locked_detection or pointed_target
            in_cooldown = (now - self._last_snapshot_time) < self.snapshot_cooldown
            if (
                gesture == "Peace"
                and snap_target is not None
                and clean_frame is not None
                and not in_cooldown
            ):
                if self._peace_start_time is None:
                    self._peace_start_time = now
                if now - self._peace_start_time >= self.snapshot_hold:
                    snapshot_path = self.capture_snapshot(clean_frame, snap_target, now=now)
                    if snapshot_path is not None:
                        self._peace_start_time = None
            else:
                self._peace_start_time = None
        else:
            self._fist_start_time = None
            self._peace_start_time = None

        is_scanning_new = (
            pointed_target is not None
            and self.scan_start_time is not None
            and self.scanning_name == pointed_target["name"]
        )

        # Build status summary
        if is_scanning_new:
            status = "SCANNING"
            active = pointed_target
            pct = int(self.scan_progress * 100)
            hud_label = f"{active['name']} ({pct}%)"
        elif self.locked_detection is not None:
            status = "LOCKED"
            active = self.locked_detection
            hud_label = f"{active['name']} [LOCK]"
        elif pointed_target is not None:
            status = "TARGET"
            active = pointed_target
            hud_label = active["name"]
        else:
            status = "IDLE"
            active = None
            hud_label = None

        return {
            "status": status,
            "active_detection": active,
            "locked_detection": self.locked_detection,
            "scan_progress": self.scan_progress,
            "is_scanning": is_scanning_new,
            "snapshot_path": snapshot_path,
            "hud_label": hud_label,
        }

    @staticmethod
    def _draw_corner_brackets(frame, box, color, thickness=2, length=18):
        x1, y1, x2, y2 = box
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        seg = min(length, w // 3, h // 3)
        seg = max(6, seg)

        # Top-left
        cv2.line(frame, (x1, y1), (x1 + seg, y1), color, thickness)
        cv2.line(frame, (x1, y1), (x1, y1 + seg), color, thickness)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - seg, y1), color, thickness)
        cv2.line(frame, (x2, y1), (x2, y1 + seg), color, thickness)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + seg, y2), color, thickness)
        cv2.line(frame, (x1, y2), (x1, y2 - seg), color, thickness)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - seg, y2), color, thickness)
        cv2.line(frame, (x2, y2), (x2, y2 - seg), color, thickness)

    @staticmethod
    def compute_info_card_rect(
        box,
        frame_shape,
        card_w=205,
        card_h=118,
        hud_rect=(10, 10, 235, 295),
        toolbar_rect=(250, 10, 630, 98),
    ):
        """Compute an on-screen card rectangle that avoids clipping, HUD, and top toolbar."""
        frame_h, frame_w = frame_shape[:2]
        x1, y1, x2, y2 = box

        # Prefer right of box, fallback to left
        card_x = x2 + 12
        if card_x + card_w > frame_w - 10:
            card_x = x1 - card_w - 12

        card_x = max(10, min(frame_w - card_w - 10, card_x))
        card_y = max(10, min(frame_h - card_h - 10, y1))

        hx1, hy1, hx2, hy2 = hud_rect
        overlaps_hud = (
            card_x < hx2 + 8
            and card_x + card_w > hx1
            and card_y < hy2 + 8
            and card_y + card_h > hy1
        )
        if overlaps_hud:
            # Prefer placing to the right of the HUD if space permits; else below it
            if hx2 + 12 + card_w <= frame_w - 10:
                card_x = hx2 + 12
            elif hy2 + 12 + card_h <= frame_h - 10:
                card_y = hy2 + 12

        # Avoid overlapping the top-right floating control toolbar
        tx1, ty1, tx2, ty2 = toolbar_rect
        overlaps_toolbar = (
            card_x < tx2 + 4
            and card_x + card_w > tx1 - 4
            and card_y < ty2 + 8
            and card_y + card_h > ty1
        )
        if overlaps_toolbar and ty2 + 10 + card_h <= frame_h - 10:
            card_y = ty2 + 10

        return (int(card_x), int(card_y), int(card_x + card_w), int(card_y + card_h))

    def _draw_info_card(self, frame, detection):
        box = detection["box"]
        x1, y1, x2, y2 = box
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        frame_h, frame_w = frame.shape[:2]
        area_pct = (box_w * box_h) / max(1, frame_w * frame_h) * 100.0

        rx1, ry1, rx2, ry2 = self.compute_info_card_rect(box, frame.shape)

        # Leader line from object edge to card
        anchor_x = x2 if rx1 >= x2 else x1
        anchor_y = max(y1, min(y2, (ry1 + ry2) // 2))
        card_anchor_x = rx1 if rx1 >= x2 else rx2
        cv2.line(frame, (anchor_x, anchor_y), (card_anchor_x, (ry1 + ry2) // 2), (0, 255, 140), 1)

        # Translucent dark holographic card
        overlay = frame.copy()
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (20, 35, 25), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (0, 255, 140), 2)

        # Header & metrics
        title = f"LOCKED: {detection['name'].upper()}"
        cv2.putText(frame, title[:20], (rx1 + 10, ry1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 140), 2)

        conf = detection["confidence"]
        cv2.putText(frame, f"CONF : {int(conf * 100)}%", (rx1 + 10, ry1 + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 255, 235), 1)

        # Mini confidence bar
        bar_x1, bar_y1 = rx1 + 105, ry1 + 35
        bar_w = max(20, (rx2 - 10) - bar_x1)
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + 10), (70, 90, 75), -1)
        fill_w = int(bar_w * max(0.0, min(1.0, conf)))
        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y1 + 10), (0, 255, 140), -1)

        cv2.putText(frame, f"SIZE : {box_w}x{box_h}px ({area_pct:.1f}%)", (rx1 + 10, ry1 + 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 235, 225), 1)
        cv2.putText(frame, f"POS  : ({cx}, {cy})", (rx1 + 10, ry1 + 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 235, 225), 1)
        cv2.putText(frame, "PEACE:SNAP | FIST:UNLOCK", (rx1 + 10, ry1 + 107),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160, 230, 185), 1)

    def draw(self, frame, detections, pointed_target, state):
        """Render YOLO boxes, holographic scan reticle, info card, and toast feedback."""
        now = self._time()
        locked = state.get("locked_detection")
        status = state.get("status", "IDLE")
        progress = state.get("scan_progress", 0.0)

        for detection in detections:
            box = detection["box"]
            x1, y1, x2, y2 = box
            name = detection["name"]
            conf = detection["confidence"]

            is_locked = locked is not None and detection["box"] == locked["box"] and name == locked["name"]
            is_pointed = pointed_target is detection

            if is_locked:
                # Subtle translucent highlight + bright neon green brackets + reticle
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 120), -1)
                cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 100), 1)
                self._draw_corner_brackets(frame, box, (0, 255, 140), thickness=3, length=22)

                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                cv2.circle(frame, (cx, cy), 12, (0, 255, 140), 1)
                cv2.line(frame, (cx - 18, cy), (cx + 18, cy), (0, 255, 140), 1)
                cv2.line(frame, (cx, cy - 18), (cx, cy + 18), (0, 255, 140), 1)

                label = f"[LOCKED] {name} {conf:.2f}"
                cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 140), 2)

            elif is_pointed and state.get("is_scanning", status == "SCANNING"):
                # Cyan scanning brackets + animated horizontal scan sweep bar
                self._draw_corner_brackets(frame, box, (255, 255, 0), thickness=3, length=20)
                scan_y = int(y1 + (y2 - y1) * progress)
                cv2.line(frame, (x1 + 2, scan_y), (x2 - 2, scan_y), (255, 255, 0), 2)

                # Progress bar along bottom of box
                bar_y = min(frame.shape[0] - 8, y2 + 8)
                cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + 6), (60, 60, 60), -1)
                fill_x = int(x1 + (x2 - x1) * progress)
                cv2.rectangle(frame, (x1, bar_y), (fill_x, bar_y + 6), (255, 255, 0), -1)

                label = f"SCANNING {name} {int(progress * 100)}%"
                cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)

            else:
                # Standard untargeted detection: clean yellow brackets + label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 1)
                self._draw_corner_brackets(frame, box, (0, 255, 255), thickness=2, length=14)
                label = f"{name} {conf:.2f}"
                cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # Draw floating info card for locked object (even during grace period)
        if locked is not None:
            self._draw_info_card(frame, locked)

        # Brief white border flash on snapshot capture
        if now < self._flash_until:
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (255, 255, 255), 8)

        # Toast notification banner at bottom
        if self._toast_text and now < self._toast_until:
            h, w = frame.shape[:2]
            text = self._toast_text
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            tx = max(15, (w - tw) // 2)
            ty = h - 22

            overlay = frame.copy()
            cv2.rectangle(overlay, (tx - 12, ty - th - 10), (tx + tw + 12, ty + 10), (20, 45, 30), -1)
            cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
            cv2.rectangle(frame, (tx - 12, ty - th - 10), (tx + tw + 12, ty + 10), (0, 255, 140), 1)
            cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 140), 2)
