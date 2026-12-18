import math
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.core.camera import Camera
from src.core.engine import HoloVisionEngine, default_virtual_objects
from src.utils.fps import FPSCounter


class FakeHandDetector:
    def __init__(self, hands_per_frame):
        self.hands_per_frame = list(hands_per_frame)
        self.index = 0
        self.draw_calls = []

    def findHands(self, frame, draw=True):
        self.draw_calls.append(draw)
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
    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return list(self.detections)


def make_pinching_hand(index_x, index_y, pinch_gap=15):
    """Create a 21-point hand whose thumb tip and index tip are pinch_gap apart."""
    lm = [[i, index_x, index_y + 100] for i in range(21)]
    lm[0] = [0, index_x, index_y + 200]
    lm[17] = [17, index_x + 40, index_y + 80]
    lm[3] = [3, index_x - 30, index_y + 40]
    lm[4] = [4, index_x - pinch_gap, index_y]
    lm[6] = [6, index_x, index_y + 50]
    lm[8] = [8, index_x, index_y]
    return lm


class TestFPSCounter(unittest.TestCase):
    def test_fps_smoothing_and_reset(self):
        timestamps = iter([10.0, 10.05, 10.10, 10.20])
        counter = FPSCounter(smoothing=0.5, time_func=lambda: next(timestamps))

        # First call initializes reference timestamp
        self.assertEqual(counter.update(), 0.0)

        # 0.05s -> 20 FPS
        fps1 = counter.update()
        self.assertAlmostEqual(fps1, 20.0, places=5)

        # 0.05s -> 20 FPS
        fps2 = counter.update()
        self.assertAlmostEqual(fps2, 20.0, places=5)

        # 0.10s -> 10 FPS instant, smoothed = 0.5*10 + 0.5*20 = 15.0
        fps3 = counter.update()
        self.assertAlmostEqual(counter.instant_fps, 10.0, places=5)
        self.assertAlmostEqual(fps3, 15.0, places=5)

        counter.reset()
        self.assertEqual(counter.fps, 0.0)
        self.assertEqual(counter.instant_fps, 0.0)

    def test_invalid_smoothing_raises(self):
        with self.assertRaises(ValueError):
            FPSCounter(smoothing=0.0)
        with self.assertRaises(ValueError):
            FPSCounter(smoothing=1.5)


class TestCamera(unittest.TestCase):
    @patch("src.core.camera.cv2.VideoCapture")
    def test_context_manager_opens_flips_and_releases(self, mock_vc_cls):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        raw_frame = np.zeros((4, 6, 3), dtype=np.uint8)
        raw_frame[0, 0] = [10, 20, 30]
        fake_cap.read.return_value = (True, raw_frame)
        mock_vc_cls.return_value = fake_cap

        cam = Camera(camera_index=0, width=640, height=480, flip=True)
        with cam:
            self.assertTrue(cam.is_opened())
            success, frame = cam.read()
            self.assertTrue(success)
            # Pixel at (0, 0) moved to (0, 5) after horizontal flip
            self.assertEqual(frame[0, 5].tolist(), [10, 20, 30])

        fake_cap.release.assert_called_once()
        self.assertFalse(cam.is_opened())

    @patch("src.core.camera.cv2.VideoCapture")
    def test_open_raises_when_webcam_unavailable(self, mock_vc_cls):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False
        mock_vc_cls.return_value = fake_cap

        cam = Camera(camera_index=2)
        with self.assertRaises(RuntimeError):
            cam.open()
        fake_cap.release.assert_called_once()


class TestHoloVisionEngine(unittest.TestCase):
    def test_process_frame_throttles_yolo_grabs_object_and_highlights_target(self):
        detections = [{"name": "bottle", "confidence": 0.92, "box": (400, 150, 520, 320)}]
        hand_grab = make_pinching_hand(320, 240, pinch_gap=15)
        hand_drag_and_point = make_pinching_hand(460, 240, pinch_gap=15)

        fake_hand = FakeHandDetector(
            hands_per_frame=[
                [hand_grab],
                [hand_drag_and_point],
                [hand_drag_and_point],
                [],
            ]
        )
        fake_yolo = FakeObjectDetector(detections)
        ticks = iter([0.0, 0.033, 0.066, 0.100, 0.133])

        engine = HoloVisionEngine(
            hand_detector=fake_hand,
            object_detector=fake_yolo,
            fps_counter=FPSCounter(time_func=lambda: next(ticks)),
            objects=default_virtual_objects(),
            yolo_interval=2,
        )

        # Frame 1: grabs first virtual object; YOLO not yet triggered (interval=2)
        frame1, state1 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(fake_yolo.calls, 0)
        self.assertEqual(state1["hand_count"], 1)
        self.assertTrue(engine.objects[0].grabbed)
        self.assertFalse(engine.objects[1].grabbed)
        self.assertGreater(int(frame1.sum()), 0)

        # Frame 2: drags object 0 to (460, 240), triggers YOLO, points at bottle
        _, state2 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(fake_yolo.calls, 1)
        self.assertEqual((engine.objects[0].x, engine.objects[0].y), (460, 240))
        self.assertIsNotNone(state2["target"])
        self.assertEqual(state2["target"]["name"], "bottle")

        # Frame 3: reuses cached YOLO detections without re-running detector
        _, state3 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(fake_yolo.calls, 1)
        self.assertEqual(len(state3["detections"]), 1)

        # Frame 4: hand disappears -> object released, YOLO runs again
        _, state4 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(fake_yolo.calls, 2)
        self.assertEqual(state4["hand_count"], 0)
        self.assertEqual(state4["gesture"], "No Hand")
        self.assertFalse(engine.objects[0].grabbed)
        self.assertEqual(fake_hand.draw_calls, [True, True, True, True])


if __name__ == "__main__":
    unittest.main()
