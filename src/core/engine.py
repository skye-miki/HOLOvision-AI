import cv2

from src.core.camera import Camera
from src.gestures.gesture_detector import GestureDetector
from src.object_detection.object_scanner import ObjectScanner
from src.ui.controls import FloatingControlPanel
from src.ui.hud import HUD
from src.ui.virtual_objects import (
    VirtualObject,
    find_target_detection,
    update_virtual_objects,
)
from src.utils.fps import FPSCounter

MAX_VIRTUAL_OBJECTS = 8
SPAWN_PALETTE = [
    (0, 200, 255),    # Amber
    (255, 0, 255),    # Magenta
    (255, 255, 0),    # Cyan
    (120, 255, 120),  # Mint
    (255, 140, 60),   # Sky Blue
]


def default_virtual_objects():
    """Create the default virtual objects clear of the HUD, toolbar, and frame edges."""
    return [
        VirtualObject(320, 240, color=(0, 0, 255)),
        VirtualObject(440, 240, color=(255, 0, 0)),
        VirtualObject(560, 240, color=(0, 255, 0)),
    ]


class HoloVisionEngine:
    """Core orchestrator coordinating camera, tracking, YOLO detection, scanner, floating UI, and HUD."""

    def __init__(
        self,
        camera=None,
        hand_detector=None,
        gesture_detector=None,
        object_detector=None,
        scanner=None,
        controls=None,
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
        self.scanner = scanner or ObjectScanner()
        self.controls = controls or FloatingControlPanel()
        self.hud = hud or HUD()
        self.fps_counter = fps_counter or FPSCounter()
        self.objects = objects if objects is not None else default_virtual_objects()
        self.yolo_interval = max(1, int(yolo_interval))
        self.window_name = window_name
        self.window_size = window_size

        self.frame_count = 0
        self.detections = []
        self._spawn_index = 0
        self._force_yolo_refresh = False
        self._last_clean_frame = None
        self._last_target = None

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

            self.object_detector = ObjectDetector(
                confidence=self.controls.confidence,
            )

    def spawn_virtual_object(self):
        """Spawn a new virtual object in the clear workspace up to MAX_VIRTUAL_OBJECTS."""
        if len(self.objects) >= MAX_VIRTUAL_OBJECTS:
            return None

        col = self._spawn_index % 3
        row = (self._spawn_index // 3) % 2
        x = 320 + col * 115
        y = 355 if row == 0 else 165
        color = SPAWN_PALETTE[self._spawn_index % len(SPAWN_PALETTE)]
        self._spawn_index += 1

        obj = VirtualObject(x, y, color=color)
        self.objects.append(obj)
        return obj

    def reset_workspace(self):
        """Restore default virtual objects and clear any active scanner lock."""
        self.objects = default_virtual_objects()
        self._spawn_index = 0
        self.scanner.unlock()

    def _apply_control_events(self, controls_state):
        if hasattr(self.object_detector, "confidence"):
            self.object_detector.confidence = self.controls.confidence

        for event in controls_state["triggered"]:
            if event == "toggle_yolo":
                if not self.controls.yolo_enabled:
                    self.detections = []
                    self.scanner.unlock()
                else:
                    self._force_yolo_refresh = True
            elif event == "spawn_object":
                self.spawn_virtual_object()
            elif event == "reset_objects":
                self.reset_workspace()

    def process_frame(self, frame):
        """Run one full perception, floating UI, interaction, scanning, and rendering pass."""
        self._ensure_detectors()

        fps = self.fps_counter.update()

        # Preserve a clean frame copy for YOLO detection and un-annotated object snapshots
        clean_frame = frame.copy()
        self._last_clean_frame = clean_frame

        # Hand tracking (respects live HANDS: ON/OFF toggle)
        frame = self.hand_detector.findHands(frame, draw=self.controls.show_landmarks)
        all_hands = self.hand_detector.findAllPositions(frame)
        hand_count = len(all_hands)

        # Compute fingertip + pinch state for every detected hand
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

        # Update floating UI controls (paused if user is currently dragging a virtual ball)
        any_grabbed_before = any(obj.grabbed for obj in self.objects)
        controls_state = self.controls.update(hands_pinch, paused=any_grabbed_before)
        self._apply_control_events(controls_state)

        # Update virtual objects (paused while interacting with floating UI controls)
        if not controls_state["is_interacting"]:
            update_virtual_objects(self.objects, hands_pinch, frame_shape=frame.shape)

        # Throttled YOLOv8 detection (respects live YOLO: ON/OFF toggle & confidence slider)
        self.frame_count += 1
        if self.controls.yolo_enabled:
            should_detect = (
                self._force_yolo_refresh
                or self.frame_count % self.yolo_interval == 0
            )
            if should_detect:
                self.detections = self.object_detector.detect(clean_frame)
                self._force_yolo_refresh = False
        else:
            self.detections = []

        # Single-pass gesture recognition on primary hand
        primary_hand = all_hands[0] if all_hands else []
        gesture, finger_states = self.gesture_detector.detect(primary_hand)

        # Target detection across all hands
        target = find_target_detection(all_hands, self.detections)
        self._last_target = target

        # Pause scanner gesture triggers while dragging a virtual object or using floating UI
        any_grabbed = any(obj.grabbed for obj in self.objects)
        scanner_state = self.scanner.update(
            detections=self.detections,
            pointed_target=target,
            gesture=gesture,
            clean_frame=clean_frame,
            paused=any_grabbed or controls_state["is_interacting"],
        )

        # Render layers: virtual objects -> scanner/YOLO -> HUD -> floating controls
        for obj in self.objects:
            obj.draw(frame)

        if self.controls.yolo_enabled or self.scanner.locked_detection is not None:
            self.scanner.draw(frame, self.detections, target, scanner_state)

        self.hud.draw(
            frame=frame,
            hand_detected=hand_count > 0,
            gesture=gesture,
            object_count=len(self.objects),
            fps=fps,
            finger_states=finger_states,
            hand_count=hand_count,
            target_name=scanner_state["hud_label"] if self.controls.yolo_enabled else "YOLO OFF",
            scanner_status=scanner_state["status"] if self.controls.yolo_enabled else None,
        )

        self.controls.draw(frame, hands_pinch=hands_pinch)

        state = {
            "fps": fps,
            "hand_count": hand_count,
            "gesture": gesture,
            "finger_states": finger_states,
            "detections": self.detections,
            "target": target,
            "scanner": scanner_state,
            "controls": controls_state,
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
                    elif key == ord("c"):
                        self.scanner.capture_snapshot(
                            self._last_clean_frame,
                            detection=self.scanner.locked_detection or self._last_target,
                        )
                    elif key == ord("x"):
                        self.scanner.unlock()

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
