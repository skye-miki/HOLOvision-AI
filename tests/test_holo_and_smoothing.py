import unittest

import numpy as np

from src.core.engine import HoloVisionEngine, default_virtual_objects
from src.ui.controls import FloatingControlPanel
from src.ui.holo_effects import (
    draw_chamfered_panel,
    draw_hand_cursors,
    draw_holo_frame_overlay,
    draw_holo_ring,
)
from src.ui.hud import HUD
from src.ui.virtual_objects import VirtualObject
from src.utils.smoothing import LandmarkSmoother


def make_hand_at(cx, cy):
    """Build a synthetic 21-point hand centered around (cx, cy)."""
    pts = [[i, cx, cy] for i in range(21)]
    pts[0] = [0, cx, cy + 40]
    pts[4] = [4, cx - 25, cy - 10]
    pts[8] = [8, cx, cy - 20]
    pts[9] = [9, cx, cy]
    return pts


class TestLandmarkSmoother(unittest.TestCase):
    def test_dampens_small_jitter_and_tracks_fast_motion_without_lag(self):
        smoother = LandmarkSmoother(
            min_alpha=0.25,
            max_alpha=1.0,
            jitter_threshold=4.0,
            fast_threshold=45.0,
        )

        # Frame 1 initializes track
        h1 = smoother.smooth([make_hand_at(300, 240)])
        self.assertEqual(h1[0][8][1:], [300, 220])

        # Frame 2: small +4px jitter -> dampened (300 + 0.25 * 4 = 301)
        h2 = smoother.smooth([make_hand_at(304, 240)])
        self.assertEqual(h2[0][8][1], 301)

        # Frame 3: rapid +80px jump (> fast_threshold) -> zero lag (alpha = 1.0)
        h3 = smoother.smooth([make_hand_at(381, 240)])
        self.assertEqual(h3[0][8][1], 381)

    def test_preserves_two_hand_identities_across_index_swap(self):
        smoother = LandmarkSmoother(min_alpha=0.25, max_alpha=1.0, jitter_threshold=5.0)
        left_hand = make_hand_at(150, 240)
        right_hand = make_hand_at(500, 240)

        smoother.smooth([left_hand, right_hand])

        # MediaPipe swaps order on next frame with tiny +4px jitter on each
        swapped = smoother.smooth([make_hand_at(504, 240), make_hand_at(154, 240)])
        # Neither hand should jump toward the other side of the frame
        self.assertEqual(swapped[0][8][1], 501)
        self.assertEqual(swapped[1][8][1], 151)

    def test_empty_hands_and_invalid_alpha(self):
        smoother = LandmarkSmoother()
        smoother.smooth([make_hand_at(200, 200)])
        self.assertEqual(smoother.smooth([]), [])
        self.assertEqual(smoother._tracks, [])

        with self.assertRaises(ValueError):
            LandmarkSmoother(min_alpha=0.0)
        with self.assertRaises(ValueError):
            LandmarkSmoother(min_alpha=0.8, max_alpha=0.5)


class TestVirtualObjectPhysicsAndHoloVisuals(unittest.TestCase):
    def test_inertia_glide_boundary_bounce_and_trail_decay(self):
        obj = VirtualObject(560, 240, radius=35, color=(0, 255, 0), friction=0.8)
        obj.grabbed = True

        # Drag rightward toward right wall (max_x = 640 - 35 = 605)
        obj.move(580, 240, frame_shape=(480, 640, 3))
        obj.move(600, 240, frame_shape=(480, 640, 3))
        self.assertGreater(obj.vx, 0.0)
        self.assertGreaterEqual(len(obj.trail), 2)

        # Release and step physics: should hit right wall and bounce (vx flips negative)
        obj.grabbed = False
        obj.step_physics(frame_shape=(480, 640, 3))
        self.assertLessEqual(obj.x, 605)
        self.assertLess(obj.vx, 0.0)

        # Step until velocity decays to 0 and trail clears cleanly
        for _ in range(60):
            obj.step_physics(frame_shape=(480, 640, 3))
        self.assertEqual(obj.vx, 0.0)
        self.assertEqual(obj.vy, 0.0)
        self.assertEqual(len(obj.trail), 0)

    def test_holo_draw_cursors_overlay_and_neon_hud(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        obj = VirtualObject(360, 260, color=(255, 100, 0))
        obj.grabbed = True
        obj.move(375, 265, frame_shape=frame.shape)
        obj.move(390, 270, frame_shape=frame.shape)

        obj.draw(frame, holo_mode=True)
        draw_holo_frame_overlay(frame, tick=1.25)

        hand_pinch = make_hand_at(390, 290)
        hand_open = make_hand_at(500, 290)
        draw_hand_cursors(
            frame,
            [hand_pinch, hand_open],
            [(390, 270, 20), (500, 270, 65)],
            tick=1.25,
        )

        hud = HUD()
        hud.draw(
            frame=frame,
            hand_detected=True,
            gesture="Point",
            object_count=3,
            fps=28.5,
            finger_states=[False, True, False, False, False],
            hand_count=2,
            target_name="cup [LOCK]",
            scanner_status="LOCKED",
        )
        self.assertGreater(int(frame.sum()), 0)

        # Also verify HUD renders cleanly with no hand detected
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)
        hud.draw(frame2, hand_detected=False, gesture="No Hand", object_count=3, fps=15.0)
        self.assertGreater(int(frame2.sum()), 0)

    def test_holo_hd_720p_responsive_layout_and_primitives(self):
        frame_hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        panel = FloatingControlPanel()
        panel.sync_layout(1280)

        # Top-right toolbar anchors comfortably to the far right on 720p
        px1, py1, px2, py2 = panel.panel_rect
        self.assertGreater(px1, 850)
        self.assertLessEqual(px2, 1270)

        # Left HUD stays compact top-left with >600px clear center stage
        hx1, hy1, hx2, hy2 = HUD.PANEL_RECT
        self.assertGreater(px1 - hx2, 600)

        # Default HD orbs sit comfortably in center-lower stage clear of HUD and toolbar
        orbs = default_virtual_objects(frame_hd.shape)
        for orb in orbs:
            self.assertGreater(orb.x - orb.radius, hx2)
            self.assertGreater(orb.y - orb.radius, py2)
            orb.draw(frame_hd, holo_mode=True)

        draw_chamfered_panel(frame_hd, (500, 200, 700, 300), accent_color=(255, 220, 0))
        draw_holo_ring(frame_hd, (600, 250), 28, tick=2.0)
        draw_holo_frame_overlay(frame_hd, tick=2.0, show_guide=True)
        draw_holo_frame_overlay(frame_hd, tick=2.0, show_guide=False)
        panel.draw(frame_hd)
        HUD().draw(frame_hd, True, "Open Palm", len(orbs), 30.0, [True] * 5, hand_count=1, tick=2.0)
        self.assertGreater(int(frame_hd.sum()), 0)


if __name__ == "__main__":
    unittest.main()
