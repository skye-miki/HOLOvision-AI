import math

from src.gestures.gesture_database import GESTURES


class GestureDetector:

    def __init__(self):
        pass

    @staticmethod
    def _distance(p1, p2):
        return math.hypot(p2[1] - p1[1], p2[2] - p1[2])

    def get_finger_states(self, lmList):

        if len(lmList) < 21:
            return None

        wrist = lmList[0]
        pinky_mcp = lmList[17]

        fingers = []

        # Thumb: handedness- and orientation-agnostic check comparing
        # distance of thumb tip (4) vs thumb IP (3) from pinky MCP (17).
        thumb_tip_dist = self._distance(lmList[4], pinky_mcp)
        thumb_ip_dist = self._distance(lmList[3], pinky_mcp)
        fingers.append(thumb_tip_dist > thumb_ip_dist)

        # Other four fingers: compare tip vs PIP distance from wrist
        # so detection works regardless of hand rotation (e.g., Thumbs Up).
        for tip_id, pip_id in ((8, 6), (12, 10), (16, 14), (20, 18)):
            tip_dist = self._distance(lmList[tip_id], wrist)
            pip_dist = self._distance(lmList[pip_id], wrist)
            fingers.append(tip_dist > pip_dist)

        return fingers

    def get_gesture_from_states(self, finger_states):

        if finger_states is None:
            return "No Hand"

        finger_tuple = tuple(int(finger) for finger in finger_states)

        return GESTURES.get(finger_tuple, "Unknown")

    def get_gesture(self, lmList):

        fingers = self.get_finger_states(lmList)

        return self.get_gesture_from_states(fingers)

    def detect(self, lmList):

        finger_states = self.get_finger_states(lmList)
        gesture = self.get_gesture_from_states(finger_states)

        return gesture, finger_states