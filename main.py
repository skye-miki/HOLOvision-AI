import cv2
import time

from src.hand_tracking.hand_detector import HandDetector
from src.ui.virtual_objects import VirtualObject
from src.ui.hud import HUD
from src.gestures.gesture_detector import GestureDetector
from src.ar.object_detector import ObjectDetector


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# ==========================================
# SYSTEMS
# ==========================================

detector = HandDetector(
    maxHands=2,
    detectionCon=0.7,
    trackCon=0.7
)

hud = HUD()
gesture_detector = GestureDetector()
object_detector = ObjectDetector()


# ==========================================
# VIRTUAL OBJECTS
# ==========================================

objects = [
    VirtualObject(200, 250, color=(0, 0, 255)),
    VirtualObject(400, 250, color=(255, 0, 0)),
    VirtualObject(600, 250, color=(0, 255, 0)),
]


# ==========================================
# FPS
# ==========================================

previous_time = time.time()


# ==========================================
# YOLO OPTIMIZATION
# ==========================================

frame_count = 0
yolo_interval = 4
detections = []


# ==========================================
# WINDOW
# ==========================================

cv2.namedWindow(
    "HoloVision AI",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "HoloVision AI",
    960,
    540
)


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    # --------------------------------------
    # CAMERA
    # --------------------------------------

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)


    # ======================================
    # FPS
    # ======================================

    current_time = time.time()

    fps = 1 / max(
        current_time - previous_time,
        0.0001
    )

    previous_time = current_time


    # ======================================
    # HAND DETECTION
    # ======================================

    frame = detector.findHands(
        frame,
        draw=False
    )

    hand_count = detector.getHandCount()


    # --------------------------------------
    # Draw landmarks only with one hand
    # --------------------------------------

    if hand_count < 2:

        if (
            detector.results
            and detector.results.multi_hand_landmarks
        ):

            for handLms in (
                detector.results.multi_hand_landmarks
            ):

                detector.mpDraw.draw_landmarks(
                    frame,
                    handLms,
                    detector.mpHands.HAND_CONNECTIONS
                )


    # ======================================
    # HAND LANDMARKS
    # ======================================

    lmList = detector.findPosition(
        frame,
        handNo=0
    )


    # ======================================
    # YOLO
    # ======================================

    frame_count += 1

    if frame_count % yolo_interval == 0:

        detections = object_detector.detect(
            frame
        )


    # ======================================
    # GESTURES
    # ======================================

    gesture = gesture_detector.get_gesture(
        lmList
    )

    finger_states = (
        gesture_detector.get_finger_states(
            lmList
        )
    )


    # ======================================
    # TARGET DETECTION
    # ======================================

    target = None

    if len(lmList) != 0:

        index_x = lmList[8][1]
        index_y = lmList[8][2]

        for detection in detections:

            x1, y1, x2, y2 = detection["box"]

            if (
                x1 <= index_x <= x2
                and
                y1 <= index_y <= y2
            ):

                target = detection

                break


    # ======================================
    # PINCH
    # ======================================

    if len(lmList) != 0:

        thumb_x = lmList[4][1]
        thumb_y = lmList[4][2]

        index_x = lmList[8][1]
        index_y = lmList[8][2]

        pinch_distance = detector.findDistance(
            (thumb_x, thumb_y),
            (index_x, index_y),
            frame,
            draw=False
        )


        # ----------------------------------
        # Virtual Objects
        # ----------------------------------

        for obj in objects:

            if (
                pinch_distance < 40
                and
                obj.isTouched(
                    index_x,
                    index_y
                )
            ):

                obj.grabbed = True


            if pinch_distance > 50:

                obj.grabbed = False


            if obj.grabbed:

                obj.move(
                    index_x,
                    index_y
                )


    # ======================================
    # DRAW VIRTUAL OBJECTS
    # ======================================

    for obj in objects:
        obj.draw(frame)


    # ======================================
    # DRAW YOLO DETECTIONS
    # ======================================

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        name = detection["name"]

        confidence = detection["confidence"]


        # ----------------------------------
        # Highlight Target
        # ----------------------------------

        if detection is target:

            box_color = (0, 255, 0)
            thickness = 4

        else:

            box_color = (0, 255, 255)
            thickness = 2


        # ----------------------------------
        # Bounding Box
        # ----------------------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            thickness
        )


        # ----------------------------------
        # Label
        # ----------------------------------

        label = (
            f"{name} "
            f"{confidence:.2f}"
        )

        cv2.putText(
            frame,
            label,
            (
                x1,
                max(y1 - 10, 20)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )


    # ======================================
    # TARGET TEXT
    # ======================================

    if target is not None:

        target_name = target["name"]

        cv2.putText(
            frame,
            f"TARGET: {target_name}",
            (25, 390),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "TARGET: NONE",
            (25, 390),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )


    # ======================================
    # HUD
    # ======================================

    hud.draw(
        frame=frame,
        hand_detected=hand_count > 0,
        gesture=gesture,
        object_count=len(objects),
        fps=fps,
        finger_states=finger_states
    )


    # ======================================
    # HAND STATUS
    # ======================================

    if hand_count == 2:

        cv2.putText(
            frame,
            "2 HANDS DETECTED",
            (25, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    elif hand_count == 1:

        cv2.putText(
            frame,
            "1 HAND DETECTED",
            (25, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "NO HAND DETECTED",
            (25, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


    # ======================================
    # DISPLAY
    # ======================================

    cv2.imshow(
        "HoloVision AI",
        frame
    )


    # ======================================
    # EXIT
    # ======================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break


# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()