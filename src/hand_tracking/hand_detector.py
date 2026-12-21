import cv2
import mediapipe as mp
import math


class HandDetector:

    def __init__(
        self,
        mode=False,
        maxHands=2,
        detectionCon=0.7,
        trackCon=0.7
    ):

        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            static_image_mode=mode,
            max_num_hands=maxHands,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon,
        )

        self.mpDraw = mp.solutions.drawing_utils
        self.landmarkStyle = self.mpDraw.DrawingSpec(
            color=(255, 235, 130),
            thickness=1,
            circle_radius=2,
        )
        self.connectionStyle = self.mpDraw.DrawingSpec(
            color=(230, 190, 20),
            thickness=1,
            circle_radius=1,
        )

        self.results = None

    # =========================
    # Find Hands
    # =========================

    def findHands(self, frame, draw=True):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        self.results = self.hands.process(rgb)

        if self.results.multi_hand_landmarks:

            for handLms in self.results.multi_hand_landmarks:

                if draw:

                    self.mpDraw.draw_landmarks(
                        frame,
                        handLms,
                        self.mpHands.HAND_CONNECTIONS,
                        self.landmarkStyle,
                        self.connectionStyle,
                    )

        return frame

    # =========================
    # Find One Hand Position
    # =========================

    def findPosition(
        self,
        frame,
        handNo=0
    ):

        lmList = []

        if (
            self.results
            and self.results.multi_hand_landmarks
            and handNo < len(
                self.results.multi_hand_landmarks
            )
        ):

            myHand = (
                self.results.multi_hand_landmarks[
                    handNo
                ]
            )

            h, w, _ = frame.shape

            for id, lm in enumerate(
                myHand.landmark
            ):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                lmList.append(
                    [id, cx, cy]
                )

        return lmList

    # =========================
    # Find All Hands
    # =========================

    def findAllPositions(self, frame):

        allHands = []

        if (
            self.results
            and self.results.multi_hand_landmarks
        ):

            h, w, _ = frame.shape

            for handLms in (
                self.results.multi_hand_landmarks
            ):

                lmList = []

                for id, lm in enumerate(
                    handLms.landmark
                ):

                    cx = int(lm.x * w)
                    cy = int(lm.y * h)

                    lmList.append(
                        [id, cx, cy]
                    )

                allHands.append(lmList)

        return allHands

    # =========================
    # Number of Hands
    # =========================

    def getHandCount(self):

        if (
            self.results
            and self.results.multi_hand_landmarks
        ):

            return len(
                self.results.multi_hand_landmarks
            )

        return 0

    # =========================
    # Distance
    # =========================

    def findDistance(
        self,
        p1,
        p2,
        frame,
        draw=False
    ):

        x1, y1 = p1
        x2, y2 = p2

        length = math.hypot(
            x2 - x1,
            y2 - y1
        )

        if draw:

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 255),
                3,
            )

            cv2.circle(
                frame,
                (x1, y1),
                10,
                (255, 0, 255),
                cv2.FILLED,
            )

            cv2.circle(
                frame,
                (x2, y2),
                10,
                (255, 0, 255),
                cv2.FILLED,
            )

            cv2.circle(
                frame,
                (cx, cy),
                10,
                (0, 255, 0),
                cv2.FILLED,
            )

        return length