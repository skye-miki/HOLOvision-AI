from src.gestures.gesture_database import GESTURES


class GestureDetector:

    def __init__(self):
        pass

    def get_finger_states(self, lmList):

        if len(lmList) == 0:
            return None

        fingers = []

        # Thumb
        fingers.append(lmList[4][1] > lmList[3][1])

        # Index
        fingers.append(lmList[8][2] < lmList[6][2])

        # Middle
        fingers.append(lmList[12][2] < lmList[10][2])

        # Ring
        fingers.append(lmList[16][2] < lmList[14][2])

        # Pinky
        fingers.append(lmList[20][2] < lmList[18][2])

        return fingers

    def get_gesture(self, lmList):

        fingers = self.get_finger_states(lmList)

        if fingers is None:
            return "No Hand"

        finger_tuple = tuple(int(finger) for finger in fingers)

        return GESTURES.get(finger_tuple, "Unknown")