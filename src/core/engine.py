import cv2

from src.core.camera import Camera
from src.gestures.gesture_detector import GestureDetector
from src.ui.hud import HUD
from src.ui.virtual_objects import (
    VirtualObject,
    find_target_detection,
    update_virtual_objects,
)
from src.utils.fps import FPSCounter


def default_virtual_objects():
    """Create the default virtual objects clear of the HUD and frame edges."""
    return [
        VirtualObject(320, 240, color=(0, 0, 255)),
        VirtualObject(440, 240, color=(255, 0, 0)),
        VirtualObject(560, 240, color=(0, 255, 0)),
    ]


class HoloVisionEngine:
    """Core orchestrator coordinating camera, tracking, YOLO detection, UI, and HUD."""

    def __init__(
        self,
        camera=None,
        hand_detector=None,
        gesture_detector=None,
        object_detector=None,
        hud=None,
        fps_counter=None,
        objects=None,
        yolo_interval=4,
        window_name="HoloVision AI",
        window_size=(960, 540),
    ):
        self.camera = camera or Camera(camera_index=0, width=640, height=480, flip=True)
        self.hand_detector = hand_detector
        self.gesture_detector = gesture_detector or GestureDetector()
        self.object_detector = object_detector
        self.hud = hud or HUD()
        self.fps_counter = fps_counter or FPSCounter()
        self.objects = objects if objects is not None else default_virtual_objects()
        self.yolo_interval = max(1, int(yolo_interval))
        self.window_name = window_name
        self.window_size = window_size

        self.frame_count = 0
        self.detections = []

    def _ensure_detectors(self):
        if self.hand_detector is None:
            from src.hand_tracking.hand_detector import HandDetector

            self.hand_detector = HandDetector(
                maxHands=2,
                detectionCon=0.7,
                trackCon=0.7,
            )

        if self.object_detector is None:
            from src.object_detection.object_detector import ObjectDetector

            self.object_detector = ObjectDetector()

    def _draw_detections(self, frame, target):
        for detection in self.detections:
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

    def process_frame(self, frame):
        """Run one full perception, interaction, and rendering pass on a frame."""
        self._ensure_detectors()

        fps = self.fps_counter.update()

        # Hand tracking (draw landmarks for all detected hands)
        frame = self.hand_detector.findHands(frame, draw=True)
        all_hands = self.hand_detector.findAllPositions(frame)
        hand_count = len(all_hands)

        # Throttled YOLOv8 detection
        self.frame_count += 1
        if self.frame_count % self.yolo_interval == 0:
            self.detections = self.object_detector.detect(frame)

        # Single-pass gesture recognition on primary hand
        primary_hand = all_hands[0] if all_hands else []
        gesture, finger_states = self.gesture_detector.detect(primary_hand)

        # Target detection across all hands
        target = find_target_detection(all_hands, self.detections)

        # Independent multi-hand pinch & virtual object updates
        hands_pinch = []
        for lmList in all_hands:
            if len(lmList) <= 8:
                continue
            thumb_pos = (lmList[4][1], lmList[4][2])
            index_pos = (lmList[8][1], lmList[8][2])
            pinch_distance = self.hand_detector.findDistance(
                thumb_pos,
                index_pos,
                frame,
                draw=False,
            )
            hands_pinch.append((index_pos[0], index_pos[1], pinch_distance))

        update_virtual_objects(self.objects, hands_pinch, frame_shape=frame.shape)

        # Render virtual objects, YOLO detections, and unified HUD
        for obj in self.objects:
            obj.draw(frame)

        self._draw_detections(frame, target)

        self.hud.draw(
            frame=frame,
            hand_detected=hand_count > 0,
            gesture=gesture,
            object_count=len(self.objects),
            fps=fps,
            finger_states=finger_states,
            hand_count=hand_count,
            target_name=target["name"] if target is not None else None,
        )

        state = {
            "fps": fps,
            "hand_count": hand_count,
            "gesture": gesture,
            "finger_states": finger_states,
            "detections": self.detections,
            "target": target,
        }
        return frame, state

    def run(self):
        """Open camera, run the real-time loop, and cleanly release resources."""
        self._ensure_detectors()

        try:
            with self.camera:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(
                    self.window_name,
                    self.window_size[0],
                    self.window_size[1],
                )

                while True:
                    success, frame = self.camera.read()
                    if not success:
                        break

                    frame, _ = self.process_frame(frame)
                    cv2.imshow(self.window_name, frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or key == 27:
                        break

                    if (
                        cv2.getWindowProperty(
                            self.window_name,
                            cv2.WND_PROP_VISIBLE,
                        )
                        < 1
                    ):
                        break
        except RuntimeError as err:
            print(f"Error: {err}")
        finally:
            cv2.destroyAllWindows()
