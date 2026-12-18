import math
import unittest

import numpy as np

from src.core.engine import HoloVisionEngine, MAX_VIRTUAL_OBJECTS, default_virtual_objects
from src.object_detection.object_scanner import ObjectScanner
from src.ui.controls import FloatingControlPanel, VirtualButton, VirtualSlider
from src.utils.fps import FPSCounter


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeHandDetector:
    def __init__(self, hands_per_frame):
        self.hands_per_frame = list(hands_per_frame)
        self.index = 0
        self.draw_flags = []

    def findHands(self, frame, draw=True):
        self.draw_flags.append(draw)
        return frame

    def findAllPositions(self, frame):
        if self.index < len(self.hands_per_frame):
            hands = self.hands_per_frame[self.index]
            self.index += 1
            return hands
        return []

    def findDistance(self, p1, p2, frame, draw=False):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


class FakeObjectDetector:
    def __init__(self, detections=None, confidence=0.50):
        self.detections = detections or []
        self.confidence = confidence
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return list(self.detections)


def make_hand(index_x, index_y, pinch_gap=70):
    lm = [[i, index_x, index_y + 100] for i in range(21)]
    lm[0] = [0, index_x, index_y + 200]
    lm[17] = [17, index_x + 40, index_y + 80]
    lm[3] = [3, index_x - 30, index_y + 40]
    lm[4] = [4, index_x - pinch_gap, index_y]
    lm[6] = [6, index_x, index_y + 50]
    lm[8] = [8, index_x, index_y]
    return lm


class TestVirtualButtonAndSlider(unittest.TestCase):
    def test_button_pinch_click_and_cooldown(self):
        btn = VirtualButton("toggle_yolo", "YOLO", (254, 10, 342, 48), is_toggle=True, active=True, cooldown=0.6)

        # Pinch inside button -> triggers immediately and flips active
        self.assertTrue(btn.update([(300, 30, 20)], now=1.0))
        self.assertFalse(btn.active)

        # Repeated pinch inside cooldown -> blocked
        self.assertFalse(btn.update([(300, 30, 20)], now=1.3))
        self.assertFalse(btn.active)

        # Pinch after cooldown -> toggles back ON
        self.assertTrue(btn.update([(300, 30, 20)], now=1.7))
        self.assertTrue(btn.active)

    def test_button_dwell_click_hands_free(self):
        btn = VirtualButton("spawn", "+ OBJ", (446, 10, 534, 48), dwell_duration=0.4, cooldown=0.5)

        # Hover without pinching (pinch_dist=80)
        self.assertFalse(btn.update([(490, 30, 80)], now=2.0))
        self.assertTrue(btn.hovered)
        self.assertAlmostEqual(btn.hover_progress, 0.0)

        # Halfway through dwell
        self.assertFalse(btn.update([(490, 30, 80)], now=2.2))
        self.assertAlmostEqual(btn.hover_progress, 0.5, places=3)

        # Complete dwell -> triggers
        self.assertTrue(btn.update([(490, 30, 80)], now=2.45))

    def test_slider_pinch_drag_clamp_and_release(self):
        slider = VirtualSlider("conf", "YOLO CONF", (254, 58, 630, 96), min_val=0.15, max_val=0.90, value=0.50)
        tx1, tx2, ty = slider.track_bounds

        # Hover without pinch does not drag
        self.assertFalse(slider.update([(tx1, ty, 70)]))
        self.assertTrue(slider.hovered)
        self.assertFalse(slider.dragging)

        # Pinch near left end -> clamps to min_val
        self.assertTrue(slider.update([(tx1 - 5, ty, 20)]))
        self.assertTrue(slider.dragging)
        self.assertAlmostEqual(slider.value, 0.15, places=2)

        # Drag to right end while holding inside hysteresis (pinch=45 <= 50)
        self.assertTrue(slider.update([(tx2 + 20, ty, 45)]))
        self.assertTrue(slider.dragging)
        self.assertAlmostEqual(slider.value, 0.90, places=2)

        # Open pinch (> 50) -> releases drag and preserves value
        self.assertFalse(slider.update([(tx1, ty, 60)]))
        self.assertFalse(slider.dragging)
        self.assertAlmostEqual(slider.value, 0.90, places=2)

        # Hands disappear -> stays released
        slider.dragging = True
        self.assertFalse(slider.update([]))
        self.assertFalse(slider.dragging)


class TestFloatingPanelAndEngineIntegration(unittest.TestCase):
    def test_layout_has_zero_overlap_with_hud_objects_and_info_card(self):
        panel = FloatingControlPanel()
        hud_x1, hud_y1, hud_x2, hud_y2 = (10, 10, 235, 295)
        px1, py1, px2, py2 = panel.PANEL_RECT

        # Toolbar sits cleanly to the right of HUD
        self.assertGreater(px1, hud_x2)

        # Default virtual objects sit cleanly below toolbar
        for obj in default_virtual_objects():
            self.assertGreater(obj.y - obj.radius, py2)

        # Info card for top-right box avoids toolbar
        rx1, ry1, rx2, ry2 = ObjectScanner.compute_info_card_rect((450, 20, 610, 110), (480, 640, 3))
        overlaps_toolbar = rx1 < px2 and rx2 > px1 and ry1 < py2 and ry2 > py1
        self.assertFalse(overlaps_toolbar)

    def test_engine_buttons_toggle_yolo_landmarks_spawn_reset_and_slider_syncs_conf(self):
        clock = FakeClock(1.0)
        panel = FloatingControlPanel(time_func=clock)
        det = {"name": "cup", "confidence": 0.88, "box": (400, 200, 500, 320)}
        fake_yolo = FakeObjectDetector([det], confidence=0.50)

        tx1, tx2, ty = panel.confidence_slider.track_bounds
        # Frame sequence:
        # 1: Pinch YOLO toggle button -> YOLO turns OFF
        # 2: Pinch HANDS toggle button -> landmarks drawing turns OFF
        # 3: Pinch + OBJECT button -> spawns 4th virtual object
        # 4: Pinch slider right end -> updates YOLO confidence to 0.90
        # 5: Pinch RESET button -> resets back to 3 virtual objects
        # 6: Pinch YOLO toggle button -> YOLO turns back ON and detects immediately
        hands_seq = [
            [make_hand(298, 28, pinch_gap=15)],  # YOLO: OFF
            [make_hand(394, 28, pinch_gap=15)],  # HANDS: OFF
            [make_hand(490, 28, pinch_gap=15)],  # + OBJECT
            [make_hand(tx2, ty, pinch_gap=15)],  # CONF -> 0.90
            [make_hand(586, 28, pinch_gap=15)],  # RESET
            [make_hand(298, 28, pinch_gap=15)],  # YOLO: ON
        ]
        fake_hand = FakeHandDetector(hands_seq)

        engine = HoloVisionEngine(
            hand_detector=fake_hand,
            object_detector=fake_yolo,
            controls=panel,
            fps_counter=FPSCounter(time_func=clock),
            objects=default_virtual_objects(),
            yolo_interval=4,
        )

        # Frame 1: YOLO toggled OFF
        clock.advance(1.0)
        _, s1 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(panel.yolo_enabled)
        self.assertEqual(s1["detections"], [])
        self.assertEqual(fake_yolo.calls, 0)

        # Frame 2: HANDS toggled OFF (draw becomes False on subsequent frame)
        clock.advance(1.0)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(panel.show_landmarks)

        # Frame 3: + OBJECT spawns a 4th object; draw flag is now False
        clock.advance(1.0)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(engine.objects), 4)
        self.assertFalse(fake_hand.draw_flags[-1])

        # Frame 4: Slider drags confidence to 0.90 and syncs to object_detector
        clock.advance(1.0)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertAlmostEqual(fake_yolo.confidence, 0.90, places=2)

        # Frame 5: Release slider first on empty air, then click RESET
        # (Use a quick intermediate frame with open hand so slider releases cleanly)
        panel.confidence_slider.dragging = False
        clock.advance(1.0)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(len(engine.objects), 3)

        # Frame 6: Toggle YOLO back ON -> forces immediate YOLO detection
        clock.advance(1.0)
        _, s6 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(panel.yolo_enabled)
        self.assertEqual(fake_yolo.calls, 1)
        self.assertEqual(len(s6["detections"]), 1)

    def test_spawn_respects_max_virtual_objects(self):
        engine = HoloVisionEngine(objects=default_virtual_objects())
        for _ in range(20):
            engine.spawn_virtual_object()
        self.assertEqual(len(engine.objects), MAX_VIRTUAL_OBJECTS)

    def test_dragging_virtual_ball_pauses_floating_controls(self):
        clock = FakeClock(1.0)
        panel = FloatingControlPanel(time_func=clock)
        fake_yolo = FakeObjectDetector()

        # Frame 1: grab ball at (320, 240)
        # Frame 2: drag smoothly upward to (310, 120)
        # Frame 3: drag right over YOLO toggle button at (298, 28)
        fake_hand = FakeHandDetector([
            [make_hand(320, 240, pinch_gap=15)],
            [make_hand(310, 120, pinch_gap=15)],
            [make_hand(298, 28, pinch_gap=15)],
        ])
        engine = HoloVisionEngine(
            hand_detector=fake_hand,
            object_detector=fake_yolo,
            controls=panel,
            fps_counter=FPSCounter(time_func=clock),
            objects=default_virtual_objects(),
        )

        clock.advance(0.1)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(engine.objects[0].grabbed)

        clock.advance(0.1)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(engine.objects[0].grabbed)

        clock.advance(0.1)
        engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        # YOLO must STILL be ON because dragging a ball paused the floating buttons!
        self.assertTrue(panel.yolo_enabled)
        self.assertTrue(engine.objects[0].grabbed)

    def test_panel_draw_renders_cleanly(self):
        panel = FloatingControlPanel()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        panel.update([(298, 28, 70)])
        panel.draw(frame, hands_pinch=[(298, 28, 70)])
        self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()
