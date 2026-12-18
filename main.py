import time

import cv2

from src.ar.object_detector import ObjectDetector
from src.gestures.gesture_detector import GestureDetector
from src.hand_tracking.hand_detector import HandDetector
from src.ui.hud import HUD
from src.ui.virtual_objects import (
    VirtualObject,
    find_target_detection,
    update_virtual_objects,
)


def main():
    # ==========================================
    # CAMERA
    # ==========================================
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam (camera index 0).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # ==========================================
    # SYSTEMS
    # ==========================================
    detector = HandDetector(
        maxHands=2,
        detectionCon=0.7,
        trackCon=0.7,
    )
    hud = HUD()
    gesture_detector = GestureDetector()
    object_detector = ObjectDetector()

    # ==========================================
    # VIRTUAL OBJECTS (positioned clear of HUD and frame edges)
    # ==========================================
    objects = [
        VirtualObject(320, 240, color=(0, 0, 255)),
        VirtualObject(440, 240, color=(255, 0, 0)),
        VirtualObject(560, 240, color=(0, 255, 0)),
    ]

    # ==========================================
    # FPS & YOLO OPTIMIZATION
    # ==========================================
    previous_time = time.time()
    frame_count = 0
    yolo_interval = 4
    detections = []

    # ==========================================
    # WINDOW
    # ==========================================
    cv2.namedWindow("HoloVision AI", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("HoloVision AI", 960, 540)

    # ==========================================
    # MAIN LOOP
    # ==========================================
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)

            # FPS
            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 0.0001)
            previous_time = current_time

            # HAND DETECTION (draw landmarks for all detected hands)
            frame = detector.findHands(frame, draw=True)
            all_hands = detector.findAllPositions(frame)
            hand_count = len(all_hands)

            # YOLO (throttled every N frames)
            frame_count += 1
            if frame_count % yolo_interval == 0:
                detections = object_detector.detect(frame)

            # GESTURES (single-pass on primary hand)
            primary_hand = all_hands[0] if all_hands else []
            gesture, finger_states = gesture_detector.detect(primary_hand)

            # TARGET DETECTION (any detected hand pointing at a YOLO box)
            target = find_target_detection(all_hands, detections)

            # PINCH & VIRTUAL OBJECTS (independent multi-hand support)
            hands_pinch = []
            for lmList in all_hands:
                if len(lmList) <= 8:
                    continue
                thumb_pos = (lmList[4][1], lmList[4][2])
                index_pos = (lmList[8][1], lmList[8][2])
                pinch_distance = detector.findDistance(
                    thumb_pos,
                    index_pos,
                    frame,
                    draw=False,
                )
                hands_pinch.append((index_pos[0], index_pos[1], pinch_distance))

            update_virtual_objects(objects, hands_pinch, frame_shape=frame.shape)

            # DRAW VIRTUAL OBJECTS
            for obj in objects:
                obj.draw(frame)

            # DRAW YOLO DETECTIONS
            for detection in detections:
                x1, y1, x2, y2 = detection["box"]
                name = detection["name"]
                confidence = detection["confidence"]

                if detection is target:
                    box_color = (0, 255, 0)
                    thickness = 4
                else:
                    box_color = (0, 255, 255)
                    thickness = 2

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

                label = f"{name} {confidence:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    box_color,
                    2,
                )

            # HUD (unified status panel including hand count and target)
            hud.draw(
                frame=frame,
                hand_detected=hand_count > 0,
                gesture=gesture,
                object_count=len(objects),
                fps=fps,
                finger_states=finger_states,
                hand_count=hand_count,
                target_name=target["name"] if target is not None else None,
            )

            # DISPLAY & EXIT
            cv2.imshow("HoloVision AI", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
