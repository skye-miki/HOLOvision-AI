import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.object_detection.object_scanner import ObjectScanner


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestObjectScanner(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock(10.0)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.scanner = ObjectScanner(
            scan_duration=0.8,
            unlock_hold=0.25,
            snapshot_hold=0.20,
            snapshot_cooldown=1.5,
            lock_grace_period=1.0,
            screenshot_dir=self.temp_dir.name,
            time_func=self.clock,
        )
        self.bottle = {"name": "bottle", "confidence": 0.91, "box": (400, 150, 500, 320)}
        self.cup = {"name": "cup", "confidence": 0.85, "box": (260, 260, 340, 380)}

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dwell_scan_progresses_and_locks_on(self):
        # Start hovering at t=10.0
        state0 = self.scanner.update([self.bottle], self.bottle, "Point")
        self.assertEqual(state0["status"], "SCANNING")
        self.assertAlmostEqual(state0["scan_progress"], 0.0)
        self.assertIsNone(state0["locked_detection"])

        # Halfway at t=10.4 (50%)
        self.clock.advance(0.4)
        state1 = self.scanner.update([self.bottle], self.bottle, "Point")
        self.assertEqual(state1["status"], "SCANNING")
        self.assertAlmostEqual(state1["scan_progress"], 0.5, places=3)
        self.assertEqual(state1["hud_label"], "bottle (50%)")

        # Complete at t=10.8 (100% -> LOCKED)
        self.clock.advance(0.4)
        state2 = self.scanner.update([self.bottle], self.bottle, "Point")
        self.assertEqual(state2["status"], "LOCKED")
        self.assertIsNotNone(state2["locked_detection"])
        self.assertEqual(state2["locked_detection"]["name"], "bottle")
        self.assertEqual(state2["hud_label"], "bottle [LOCK]")

    def test_thumbs_up_instant_locks_and_tracks_moving_box(self):
        state = self.scanner.update([self.bottle], self.bottle, "Thumbs Up")
        self.assertEqual(state["status"], "LOCKED")
        self.assertEqual(state["locked_detection"]["box"], (400, 150, 500, 320))

        # Object shifts slightly; user lowers hand (no longer pointing)
        moved_bottle = {"name": "bottle", "confidence": 0.89, "box": (430, 160, 530, 330)}
        self.clock.advance(0.2)
        state2 = self.scanner.update([moved_bottle], None, "No Hand")
        self.assertEqual(state2["status"], "LOCKED")
        self.assertEqual(state2["locked_detection"]["box"], (430, 160, 530, 330))

    def test_lock_grace_period_and_auto_unlock_when_lost(self):
        self.scanner.update([self.bottle], self.bottle, "Thumbs Up")

        # Detection disappears briefly (0.5s < 1.0s grace period) -> stays locked
        self.clock.advance(0.5)
        state1 = self.scanner.update([], None, "No Hand")
        self.assertEqual(state1["status"], "LOCKED")

        # Still absent after 1.1s total -> auto-unlocks
        self.clock.advance(0.6)
        state2 = self.scanner.update([], None, "No Hand")
        self.assertEqual(state2["status"], "IDLE")
        self.assertIsNone(state2["locked_detection"])

    def test_fist_hold_unlocks_and_ignores_brief_flicker(self):
        self.scanner.update([self.bottle], self.bottle, "Thumbs Up")

        # Brief 0.1s Fist (< 0.25s) does NOT unlock
        self.clock.advance(0.1)
        state1 = self.scanner.update([self.bottle], None, "Fist")
        self.assertEqual(state1["status"], "LOCKED")

        self.clock.advance(0.1)
        state2 = self.scanner.update([self.bottle], None, "Fist")
        self.assertEqual(state2["status"], "LOCKED")

        # Hold past 0.25s unlocks cleanly
        self.clock.advance(0.2)
        state3 = self.scanner.update([self.bottle], None, "Fist")
        self.assertEqual(state3["status"], "IDLE")
        self.assertIsNone(state3["locked_detection"])

    def test_peace_gesture_saves_clean_cropped_snapshot_with_cooldown(self):
        clean_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        self.scanner.update([self.bottle], self.bottle, "Thumbs Up", clean_frame=clean_frame)

        # Start Peace gesture
        self.clock.advance(0.1)
        s1 = self.scanner.update([self.bottle], None, "Peace", clean_frame=clean_frame)
        self.assertIsNone(s1["snapshot_path"])

        # Hold past 0.20s -> captures snapshot
        self.clock.advance(0.25)
        s2 = self.scanner.update([self.bottle], None, "Peace", clean_frame=clean_frame)
        snap_path = s2["snapshot_path"]
        self.assertIsNotNone(snap_path)
        self.assertTrue(Path(snap_path).exists())

        saved_img = cv2.imread(str(snap_path))
        self.assertIsNotNone(saved_img)
        # Box is 100x170 + 10px margin on each side -> 120x190
        self.assertEqual(saved_img.shape[:2], (190, 120))

        # Immediate repeat inside 1.5s cooldown is blocked
        self.clock.advance(0.3)
        self.scanner.update([self.bottle], None, "Peace", clean_frame=clean_frame)
        self.clock.advance(0.25)
        s3 = self.scanner.update([self.bottle], None, "Peace", clean_frame=clean_frame)
        self.assertIsNone(s3["snapshot_path"])

        # After cooldown elapses, another snapshot succeeds
        self.clock.advance(1.6)
        self.scanner.update([self.bottle], None, "Peace", clean_frame=clean_frame)
        self.clock.advance(0.25)
        s4 = self.scanner.update([self.bottle], None, "Peace", clean_frame=clean_frame)
        self.assertIsNotNone(s4["snapshot_path"])

    def test_paused_while_dragging_virtual_object_skips_gestures(self):
        clean_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        state = self.scanner.update(
            [self.bottle],
            self.bottle,
            "Thumbs Up",
            clean_frame=clean_frame,
            paused=True,
        )
        self.assertIsNone(state["locked_detection"])
        self.assertIsNone(state["snapshot_path"])

    def test_info_card_stays_on_screen_and_avoids_hud(self):
        boxes = [
            (20, 20, 150, 180),     # top-left over HUD
            (520, 380, 630, 470),   # bottom-right edge
            (300, 150, 420, 300),   # center
        ]
        hud_x1, hud_y1, hud_x2, hud_y2 = (10, 10, 235, 295)

        for box in boxes:
            rx1, ry1, rx2, ry2 = ObjectScanner.compute_info_card_rect(box, (480, 640, 3))
            self.assertGreaterEqual(rx1, 10)
            self.assertGreaterEqual(ry1, 10)
            self.assertLessEqual(rx2, 630)
            self.assertLessEqual(ry2, 470)

            overlaps_hud = rx1 < hud_x2 and rx2 > hud_x1 and ry1 < hud_y2 and ry2 > hud_y1
            self.assertFalse(overlaps_hud, f"Card {(rx1, ry1, rx2, ry2)} overlapped HUD for {box}")

    def test_draw_renders_scanning_locked_and_toast_states(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        clean = np.full((480, 640, 3), 80, dtype=np.uint8)

        # Scanning render
        s_scan = self.scanner.update([self.bottle, self.cup], self.bottle, "Point")
        self.clock.advance(0.4)
        s_scan = self.scanner.update([self.bottle, self.cup], self.bottle, "Point")
        self.scanner.draw(frame, [self.bottle, self.cup], self.bottle, s_scan)
        self.assertGreater(int(frame.sum()), 0)

        # Locked + snapshot toast/flash render
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)
        s_lock = self.scanner.update([self.bottle, self.cup], self.bottle, "Thumbs Up", clean_frame=clean)
        self.scanner.capture_snapshot(clean, self.bottle)
        self.scanner.draw(frame2, [self.bottle, self.cup], self.bottle, s_lock)
        self.assertGreater(int(frame2.sum()), 0)


if __name__ == "__main__":
    unittest.main()
