import unittest
from pathlib import Path

import numpy as np

from src.gestures.gesture_detector import GestureDetector
from src.ui.hud import HUD
from src.ui.virtual_objects import (
    VirtualObject,
    find_target_detection,
    update_virtual_objects,
)


def make_hand_landmarks(thumb_open, index_open, middle_open, ring_open, pinky_open, mirror=False):
    """Build synthetic 21-point MediaPipe hand landmarks (pixel coords on 640x480)."""
    pts = {
        0: (320, 400),  # wrist
        1: (285, 370),
        2: (255, 335),
        3: (225, 295),
        4: (185, 265) if thumb_open else (290, 305),
        5: (275, 270),
        6: (270, 215),
        7: (268, 175),
        8: (265, 135) if index_open else (280, 295),
        9: (310, 260),
        10: (310, 200),
        11: (310, 160),
        12: (310, 120) if middle_open else (315, 290),
        13: (345, 268),
        14: (348, 212),
        15: (350, 174),
        16: (352, 138) if ring_open else (345, 295),
        17: (375, 285),
        18: (382, 238),
        19: (386, 205),
        20: (390, 172) if pinky_open else (372, 310),
    }

    if mirror:
        pts = {idx: (640 - x, y) for idx, (x, y) in pts.items()}

    return [[idx, x, y] for idx, (x, y) in sorted(pts.items())]


def make_thumbs_up_landmarks(mirror=False):
    """Build synthetic sideways Thumbs Up landmarks."""
    pts = {
        0: (220, 270),  # wrist
        1: (250, 245),
        2: (280, 220),
        3: (285, 175),
        4: (285, 125),  # thumb tip straight up
        5: (315, 235),
        6: (375, 232),
        7: (350, 245),
        8: (320, 250),  # index curled
        9: (318, 265),
        10: (378, 262),
        11: (352, 275),
        12: (322, 278),  # middle curled
        13: (315, 295),
        14: (370, 292),
        15: (346, 305),
        16: (318, 308),  # ring curled
        17: (308, 322),
        18: (355, 320),
        19: (335, 330),
        20: (312, 332),  # pinky curled
    }

    if mirror:
        pts = {idx: (640 - x, y) for idx, (x, y) in pts.items()}

    return [[idx, x, y] for idx, (x, y) in sorted(pts.items())]


class TestGestureDetector(unittest.TestCase):
    def setUp(self):
        self.detector = GestureDetector()

    def test_both_hands_open_palm_fist_point_peace(self):
        cases = [
            ((True, True, True, True, True), "Open Palm"),
            ((False, False, False, False, False), "Fist"),
            ((False, True, False, False, False), "Point"),
            ((False, True, True, False, False), "Peace"),
        ]
        for states, expected in cases:
            for mirror in (False, True):
                lm = make_hand_landmarks(*states, mirror=mirror)
                gesture, detected_states = self.detector.detect(lm)
                self.assertEqual(gesture, expected, f"Failed for {expected} mirror={mirror}")
                self.assertEqual(detected_states, list(states))

    def test_both_hands_thumbs_up(self):
        for mirror in (False, True):
            lm = make_thumbs_up_landmarks(mirror=mirror)
            gesture, detected_states = self.detector.detect(lm)
            self.assertEqual(gesture, "Thumbs Up", f"Failed Thumbs Up mirror={mirror}")
            self.assertEqual(detected_states, [True, False, False, False, False])

    def test_empty_and_incomplete_landmarks(self):
        self.assertEqual(self.detector.detect([]), ("No Hand", None))
        self.assertEqual(self.detector.detect([[0, 10, 10]]), ("No Hand", None))


class TestGrabAndMultiHandLogic(unittest.TestCase):
    def test_no_multi_object_stacking_while_dragging(self):
        obj_a = VirtualObject(320, 240)
        obj_b = VirtualObject(440, 240)
        objects = [obj_a, obj_b]

        # Grab obj_a
        update_virtual_objects(objects, [(320, 240, 20)], frame_shape=(480, 640, 3))
        self.assertTrue(obj_a.grabbed)
        self.assertFalse(obj_b.grabbed)

        # Drag obj_a directly over obj_b while still pinching
        update_virtual_objects(objects, [(440, 240, 20)], frame_shape=(480, 640, 3))
        self.assertTrue(obj_a.grabbed)
        self.assertFalse(obj_b.grabbed)
        self.assertEqual((obj_a.x, obj_a.y), (440, 240))
        self.assertEqual((obj_b.x, obj_b.y), (440, 240))

        # Drag away: only obj_a moves, obj_b stays put
        update_virtual_objects(objects, [(500, 300, 20)], frame_shape=(480, 640, 3))
        self.assertTrue(obj_a.grabbed)
        self.assertFalse(obj_b.grabbed)
        self.assertEqual((obj_a.x, obj_a.y), (500, 300))
        self.assertEqual((obj_b.x, obj_b.y), (440, 240))

    def test_release_when_hand_leaves_frame(self):
        obj_a = VirtualObject(320, 240)
        update_virtual_objects([obj_a], [(320, 240, 15)], frame_shape=(480, 640, 3))
        self.assertTrue(obj_a.grabbed)

        # Hand disappears
        update_virtual_objects([obj_a], [], frame_shape=(480, 640, 3))
        self.assertFalse(obj_a.grabbed)

    def test_hysteresis_and_release_on_open_pinch(self):
        obj_a = VirtualObject(320, 240)
        # Pinch 45 (between 40 and 50) should NOT start a new grab
        update_virtual_objects([obj_a], [(320, 240, 45)], frame_shape=(480, 640, 3))
        self.assertFalse(obj_a.grabbed)

        # Pinch 30 starts grab
        update_virtual_objects([obj_a], [(320, 240, 30)], frame_shape=(480, 640, 3))
        self.assertTrue(obj_a.grabbed)

        # Pinch 45 maintains grab
        update_virtual_objects([obj_a], [(340, 250, 45)], frame_shape=(480, 640, 3))
        self.assertTrue(obj_a.grabbed)
        self.assertEqual((obj_a.x, obj_a.y), (340, 250))

        # Pinch 55 releases grab
        update_virtual_objects([obj_a], [(350, 260, 55)], frame_shape=(480, 640, 3))
        self.assertFalse(obj_a.grabbed)

    def test_two_hands_grab_independently_and_survive_hand_exit(self):
        obj_a = VirtualObject(320, 240)
        obj_b = VirtualObject(520, 240)
        objects = [obj_a, obj_b]

        # Both hands grab separate objects
        update_virtual_objects(
            objects,
            [(320, 240, 20), (520, 240, 20)],
            frame_shape=(480, 640, 3),
        )
        self.assertTrue(obj_a.grabbed)
        self.assertTrue(obj_b.grabbed)

        # Move both independently
        update_virtual_objects(
            objects,
            [(300, 200, 25), (540, 300, 25)],
            frame_shape=(480, 640, 3),
        )
        self.assertEqual((obj_a.x, obj_a.y), (300, 200))
        self.assertEqual((obj_b.x, obj_b.y), (540, 300))

        # Hand 0 leaves frame; Hand 1 shifts to index 0
        update_virtual_objects(objects, [(550, 310, 25)], frame_shape=(480, 640, 3))
        self.assertFalse(obj_a.grabbed)
        self.assertTrue(obj_b.grabbed)
        self.assertEqual((obj_b.x, obj_b.y), (550, 310))

    def test_frame_boundary_clamping(self):
        obj = VirtualObject(320, 240, radius=35)
        obj.move(700, -20, frame_shape=(480, 640, 3))
        self.assertEqual((obj.x, obj.y), (605, 35))

    def test_target_detection_checks_all_hands(self):
        detections = [{"name": "bottle", "confidence": 0.9, "box": (400, 100, 500, 300)}]
        hand_away = make_hand_landmarks(True, True, True, True, True)
        hand_pointing = [[i, 0, 0] for i in range(21)]
        hand_pointing[8] = [8, 450, 200]

        target = find_target_detection([hand_away, hand_pointing], detections)
        self.assertIsNotNone(target)
        self.assertEqual(target["name"], "bottle")


class TestHUDAndRepoHygiene(unittest.TestCase):
    def test_hud_and_virtual_objects_render_without_overlap(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        hud = HUD()
        objects = [
            VirtualObject(320, 240, color=(0, 0, 255)),
            VirtualObject(440, 240, color=(255, 0, 0)),
            VirtualObject(560, 240, color=(0, 255, 0)),
        ]
        objects[0].grabbed = True

        # HUD spans x in [10, 235]; verify all objects start strictly to the right of HUD
        for obj in objects:
            self.assertGreater(obj.x - obj.radius, 235)
            self.assertLess(obj.x + obj.radius, 640)
            obj.draw(frame)

        hud.draw(
            frame=frame,
            hand_detected=True,
            gesture="Open Palm",
            object_count=len(objects),
            fps=30.0,
            finger_states=[True, True, True, True, True],
            hand_count=2,
            target_name="cup",
        )
        self.assertGreater(int(frame.sum()), 0)

    def test_requirements_txt_is_utf8_no_bom(self):
        req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
        raw = req_path.read_bytes()
        self.assertFalse(raw.startswith((b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")))
        text = raw.decode("utf-8")
        self.assertIn("mediapipe==", text)
        self.assertIn("ultralytics==", text)


if __name__ == "__main__":
    unittest.main()
