from collections import Counter
from datetime import datetime
import time

import cv2

from src.ai.gemini_live import GeminiLiveSession
from src.ai.vision_assistant import VisionAssistant
from src.core.camera import Camera
from src.gestures.gesture_detector import GestureDetector
from src.object_detection.object_scanner import ObjectScanner
from src.ui.controls import FloatingControlPanel
from src.ui.holo_effects import (
    draw_ai_response_card,
    draw_hand_cursors,
    draw_holo_frame_overlay,
    draw_voice_help_overlay,
)
from src.ui.hud import HUD
from src.ui.virtual_objects import (
    VirtualObject,
    find_target_detection,
    update_virtual_objects,
)
from src.utils.fps import FPSCounter
from src.utils.smoothing import LandmarkSmoother
from src.voice.speaker import VoiceSpeaker
from src.voice.voice_controller import VoiceController

MAX_VIRTUAL_OBJECTS = 8
SPAWN_PALETTE = [
    (0, 195, 255),    # Amber Gold
    (255, 220, 0),    # Electric Cyan
    (255, 80, 220),   # Plasma Magenta
    (120, 255, 80),   # Emerald
    (255, 145, 50),   # Cobalt Sky
]


def default_virtual_objects(frame_shape=None):
    """Create default virtual orbs positioned comfortably in the open workspace."""
    if frame_shape is not None and frame_shape[1] >= 900:
        h, w = frame_shape[:2]
        y = int(h * 0.62)
        return [
            VirtualObject(int(w * 0.40), y, radius=38, color=(255, 220, 0)),
            VirtualObject(int(w * 0.52), y, radius=38, color=(0, 195, 255)),
            VirtualObject(int(w * 0.64), y, radius=38, color=(120, 255, 80)),
        ]

    return [
        VirtualObject(320, 240, color=(0, 0, 255)),
        VirtualObject(440, 240, color=(255, 0, 0)),
        VirtualObject(560, 240, color=(0, 255, 0)),
    ]


class HoloVisionEngine:
    """Core orchestrator coordinating camera, tracking, smoothing, YOLO detection,
    AI scanner, floating holographic UI, Holo FX, HUD, and Voice Commands.
    """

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
        smoother=None,
        voice_controller=None,
        speaker=None,
        vision_assistant=None,
        gemini_live=None,
        objects=None,
        yolo_interval=4,
        holo_fx=True,
        show_guide=True,
        enable_voice=True,
        window_name="HoloVision AI",
        window_size=(1120, 630),
    ):
        self.camera = camera or Camera(camera_index=0, width=1280, height=720, flip=True)
        self.hand_detector = hand_detector
        self.gesture_detector = gesture_detector or GestureDetector()
        self.object_detector = object_detector
        self.scanner = scanner or ObjectScanner()
        self.controls = controls or FloatingControlPanel()
        self.hud = hud or HUD()
        self.fps_counter = fps_counter or FPSCounter()
        self.smoother = smoother if smoother is not None else LandmarkSmoother()
        self.enable_voice = bool(enable_voice)
        self.voice_controller = (
            voice_controller
            if voice_controller is not None
            else VoiceController(enabled=self.enable_voice)
        )
        self.speaker = (
            speaker
            if speaker is not None
            else VoiceSpeaker(enabled=self.enable_voice)
        )
        self.vision_assistant = (
            vision_assistant
            if vision_assistant is not None
            else VisionAssistant()
        )
        self.gemini_live = (
            gemini_live
            if gemini_live is not None
            else GeminiLiveSession()
        )
        self._voice_was_active_before_live = False
        self._custom_objects = objects is not None
        self.objects = objects if objects is not None else default_virtual_objects()
        self.yolo_interval = max(1, int(yolo_interval))
        self.holo_fx = bool(holo_fx)
        self.show_guide = bool(show_guide)
        self.window_name = window_name
        self.window_size = window_size

        self.frame_count = 0
        self.detections = []
        self._spawn_index = 0
        self._force_yolo_refresh = False
        self._last_clean_frame = None
        self._last_frame_shape = None
        self._last_target = None
        self._initialized_layout_shape = None
        self._should_quit = False
        self._help_until = 0.0
        self._pending_full_screenshot = False
        self.last_screen_capture_path = None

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

    def _show_toast(self, message, duration=2.0):
        now = self.scanner._time()
        self.scanner._toast_text = message
        self.scanner._toast_until = now + duration

    def spawn_virtual_object(self):
        """Spawn a new virtual orb in the clear workspace up to MAX_VIRTUAL_OBJECTS."""
        if len(self.objects) >= MAX_VIRTUAL_OBJECTS:
            return None

        col = self._spawn_index % 3
        row = (self._spawn_index // 3) % 2
        if self._last_frame_shape is not None and self._last_frame_shape[1] >= 900:
            h, w = self._last_frame_shape[:2]
            x = int(w * (0.38 + col * 0.13))
            y = int(h * (0.42 if row == 0 else 0.76))
            radius = 38
        else:
            x = 320 + col * 115
            y = 355 if row == 0 else 165
            radius = 35

        color = SPAWN_PALETTE[self._spawn_index % len(SPAWN_PALETTE)]
        self._spawn_index += 1

        obj = VirtualObject(x, y, radius=radius, color=color)
        self.objects.append(obj)
        return obj

    def reset_workspace(self):
        """Restore default virtual orbs for the active resolution and clear scanner lock."""
        self.objects = default_virtual_objects(self._last_frame_shape)
        self._spawn_index = 0
        self.scanner.unlock()

    def _set_yolo_enabled(self, enabled):
        btn = self.controls._buttons_by_key["toggle_yolo"]
        btn.active = bool(enabled)
        if not btn.active:
            self.detections = []
            self.scanner.unlock()
        else:
            self._force_yolo_refresh = True

    def _set_hands_visible(self, visible):
        btn = self.controls._buttons_by_key["toggle_landmarks"]
        btn.active = bool(visible)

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

    def _find_matching_detections(self, query):
        """Find detections matching a normalized object query (exact or substring match)."""
        if not query:
            return []
        q = query.lower().strip()
        exact = [d for d in self.detections if d["name"].lower() == q]
        if exact:
            return exact
        return [d for d in self.detections if q in d["name"].lower() or d["name"].lower() in q]

    def save_full_screenshot(self, rendered_frame):
        """Save the full rendered holographic UI frame to screenshots/."""
        if rendered_frame is None:
            return None
        out_dir = self.scanner.screenshot_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
        filename = f"holovision_screen_{timestamp}.png"
        out_path = out_dir / filename
        if not cv2.imwrite(str(out_path), rendered_frame):
            return None
        self.last_screen_capture_path = out_path
        now = self.scanner._time()
        self.scanner._flash_until = now + 0.22
        self._show_toast(f"SCREEN SAVED: {filename}", duration=2.2)
        return out_path

    def start_gemini_live(self):
        """Start Gemini 4 Live audio+video streaming, cleanly handing off the mic."""
        if self.gemini_live is None:
            return False
        if self.gemini_live.is_active:
            return True
        if not self.gemini_live.is_configured:
            self._show_toast("ADD GEMINI_API_KEY IN .env FOR LIVE MODE", duration=3.0)
            if self.speaker is not None:
                self.speaker.speak("Please add your Gemini API key in dot env to enable Live mode.")
            return False

        # Hand off mic cleanly from local VoiceController to Gemini Live
        if self.voice_controller is not None and self.voice_controller.available:
            self._voice_was_active_before_live = self.voice_controller.enabled
            self.voice_controller.stop()
        else:
            self._voice_was_active_before_live = False

        started = self.gemini_live.start()
        if started:
            self._show_toast("GEMINI 4 LIVE: CONNECTING...", duration=2.5)
        return started

    def stop_gemini_live(self):
        """Stop Gemini 4 Live and restore local VoiceController if previously active."""
        if self.gemini_live is not None:
            self.gemini_live.stop()
        if (
            self._voice_was_active_before_live
            and self.enable_voice
            and self.voice_controller is not None
        ):
            self.voice_controller.set_enabled(True)
            self.voice_controller.start()
            self._voice_was_active_before_live = False
        self._show_toast("GEMINI 4 LIVE: STOPPED", duration=2.0)

    def toggle_gemini_live(self):
        if self.gemini_live is not None and self.gemini_live.is_active:
            self.stop_gemini_live()
            return False
        return self.start_gemini_live()

    def execute_voice_command(self, cmd, clean_frame=None, target=None, hand_count=0, fps=0.0):
        """Execute a parsed voice command dict and trigger spoken/visual feedback."""
        if not cmd:
            return None

        action = cmd.get("action")
        reply = ""

        if action == "live_on":
            if self.start_gemini_live():
                return "Starting Gemini Live mode"
            return "Gemini API key required for Live mode"

        elif action == "live_off":
            self.stop_gemini_live()
            reply = "Gemini Live stopped"

        elif action == "toggle_live":
            active = self.toggle_gemini_live()
            if not active:
                reply = "Gemini Live stopped"
            else:
                return "Starting Gemini Live mode"

        elif action in ("ask_ai", "ask_ai_analyze", "ask_ai_read"):
            if action == "ask_ai":
                question = cmd.get("question", "Describe what you see.")
            elif action == "ask_ai_read":
                question = "Read any text visible in the image clearly and concisely."
            else:
                focus = self.scanner.locked_detection or target
                if focus is not None:
                    question = f"Describe this {focus['name']} and any notable details."
                else:
                    question = "Briefly describe what you see in front of the camera."

            if clean_frame is not None and self.vision_assistant is not None:
                started = self.vision_assistant.ask(
                    question=question,
                    frame=clean_frame,
                    locked_detection=self.scanner.locked_detection or target,
                    detections=self.detections,
                )
                if started:
                    reply = "Analyzing"
                    self._show_toast("AI VISION: ANALYZING...")
                else:
                    reply = "Still analyzing the previous question"
            else:
                reply = "Camera frame not ready for analysis"

        elif action == "dismiss_ai":
            if self.vision_assistant is not None:
                self.vision_assistant.dismiss()
            reply = "Assistant closed"

        elif action == "full_screenshot":
            self._pending_full_screenshot = True
            reply = "Full screenshot saved"

        elif action == "find_object":
            query = cmd.get("query", "")
            matches = self._find_matching_detections(query)
            if matches:
                best = max(matches, key=lambda d: d["confidence"])
                self.scanner._lock_on(best, self.scanner._time())
                pct = int(round(best["confidence"] * 100))
                reply = f"Found {best['name']} with {pct} percent confidence. Locked on."
                self._show_toast(f"FOUND & LOCKED: {best['name'].upper()} ({pct}%)")
            else:
                reply = f"I don't see a {query} right now"
                self._show_toast(f"NOT FOUND: {query.upper()}")

        elif action == "count_objects":
            query = cmd.get("query")
            if query:
                matches = self._find_matching_detections(query)
                count = len(matches)
                label = matches[0]["name"] if matches else query
                if count == 0:
                    reply = f"I don't see any {label} right now"
                    self._show_toast(f"COUNT: 0 {label.upper()}")
                elif count == 1:
                    reply = f"I see 1 {label}"
                    self._show_toast(f"COUNT: 1 {label.upper()}")
                else:
                    reply = f"I see {count} {label}s"
                    self._show_toast(f"COUNT: {count} {label.upper()}S")
            else:
                if not self.detections:
                    reply = "No objects detected right now"
                    self._show_toast("SCENE: 0 OBJECTS")
                else:
                    counts = Counter(d["name"] for d in self.detections)
                    parts = [
                        f"{n} {name}" if n == 1 else f"{n} {name}s"
                        for name, n in counts.most_common(4)
                    ]
                    total = len(self.detections)
                    noun = "object" if total == 1 else "objects"
                    reply = f"I see {total} {noun}: " + ", ".join(parts)
                    short_toast = ", ".join(f"{n} {name.upper()}" for name, n in counts.most_common(3))
                    self._show_toast(f"SCENE ({total}): {short_toast}")

        elif action == "tell_time":
            now_dt = datetime.now()
            spoken_time = now_dt.strftime("%I:%M %p").lstrip("0")
            reply = f"It is {spoken_time}"
            self._show_toast(f"TIME: {spoken_time}")

        elif action == "tell_date":
            now_dt = datetime.now()
            spoken_date = now_dt.strftime("%A, %B %d, %Y").replace(" 0", " ")
            reply = f"Today is {spoken_date}"
            self._show_toast(f"DATE: {now_dt.strftime('%a, %b %d, %Y').upper()}")

        elif action == "show_help":
            self._help_until = self.scanner._time() + 8.0
            reply = "Voice commands displayed. Try find object, count objects, full screenshot, or spawn orb."

        elif action == "hide_help":
            self._help_until = 0.0
            reply = "Help closed"

        elif action == "snapshot":
            snap_target = self.scanner.locked_detection or target
            if snap_target is not None and clean_frame is not None:
                path = self.scanner.capture_snapshot(clean_frame, detection=snap_target)
                if path is not None:
                    reply = f"Snapshot saved for {snap_target['name']}"
                else:
                    reply = "Please wait before taking another snapshot"
            else:
                reply = "No target detected to capture"
                self._show_toast("VOICE: NO TARGET TO CAPTURE")

        elif action == "lock":
            candidate = target or (
                max(self.detections, key=lambda d: d["confidence"])
                if self.detections
                else None
            )
            if candidate is not None:
                self.scanner._lock_on(candidate, self.scanner._time())
                reply = f"Locked onto {candidate['name']}"
                self._show_toast(f"LOCKED: {candidate['name'].upper()}")
            else:
                reply = "No object detected to lock onto"
                self._show_toast("VOICE: NO OBJECT IN VIEW")

        elif action == "unlock":
            self.scanner.unlock()
            reply = "Target unlocked"
            self._show_toast("TARGET UNLOCKED")

        elif action == "identify":
            focus = self.scanner.locked_detection or target
            if focus is not None:
                pct = int(round(focus["confidence"] * 100))
                reply = f"That is a {focus['name']} with {pct} percent confidence"
                self._show_toast(f"IDENTIFIED: {focus['name'].upper()} ({pct}%)")
            elif self.detections:
                unique_names = []
                for det in self.detections:
                    if det["name"] not in unique_names:
                        unique_names.append(det["name"])
                summary = ", ".join(unique_names[:4])
                reply = f"I can see {summary}"
                self._show_toast(f"VISIBLE: {summary.upper()}")
            else:
                reply = "No objects detected right now"
                self._show_toast("NO OBJECTS DETECTED")

        elif action == "spawn_object":
            obj = self.spawn_virtual_object()
            if obj is not None:
                reply = f"Orb spawned. Total {len(self.objects)}"
                self._show_toast(f"ORB SPAWNED ({len(self.objects)})")
            else:
                reply = "Maximum orbs reached"
                self._show_toast("MAX ORBS REACHED")

        elif action == "reset_objects":
            self.reset_workspace()
            reply = "Workspace reset"
            self._show_toast("WORKSPACE RESET")

        elif action == "yolo_on":
            self._set_yolo_enabled(True)
            reply = "Object detection enabled"
            self._show_toast("YOLO DETECTION: ON")

        elif action == "yolo_off":
            self._set_yolo_enabled(False)
            reply = "Object detection disabled"
            self._show_toast("YOLO DETECTION: OFF")

        elif action == "toggle_yolo":
            new_state = not self.controls.yolo_enabled
            self._set_yolo_enabled(new_state)
            reply = "Object detection enabled" if new_state else "Object detection disabled"
            self._show_toast(f"YOLO DETECTION: {'ON' if new_state else 'OFF'}")

        elif action == "hands_on":
            self._set_hands_visible(True)
            reply = "Hand skeleton visible"

        elif action == "hands_off":
            self._set_hands_visible(False)
            reply = "Hand skeleton hidden"

        elif action == "toggle_hands":
            new_state = not self.controls.show_landmarks
            self._set_hands_visible(new_state)
            reply = "Hand skeleton visible" if new_state else "Hand skeleton hidden"

        elif action == "holo_on":
            self.holo_fx = True
            reply = "Holographic effects enabled"

        elif action == "holo_off":
            self.holo_fx = False
            reply = "Holographic effects disabled"

        elif action == "guide_on":
            self.show_guide = True
            reply = "Guide bar shown"

        elif action == "guide_off":
            self.show_guide = False
            reply = "Guide bar hidden"

        elif action == "toggle_guide":
            self.show_guide = not self.show_guide
            reply = "Guide bar shown" if self.show_guide else "Guide bar hidden"

        elif action == "set_confidence":
            val = float(cmd["value"])
            self.controls.confidence_slider.value = val
            if hasattr(self.object_detector, "confidence"):
                self.object_detector.confidence = val
            pct = int(round(val * 100))
            reply = f"Detection confidence set to {pct} percent"
            self._show_toast(f"YOLO CONFIDENCE: {pct}%")

        elif action == "mute_tts":
            self.speaker.mute()
            self._show_toast("VOICE FEEDBACK MUTED")
            return "Voice feedback muted"

        elif action == "unmute_tts":
            self.speaker.unmute()
            reply = "Voice feedback enabled"
            self._show_toast("VOICE FEEDBACK ON")

        elif action == "status":
            reply = (
                f"System online at {int(fps)} frames per second, "
                f"{hand_count} hand active, {len(self.objects)} orbs, "
                f"and {len(self.detections)} objects detected"
            )
            self._show_toast(f"STATUS: {int(fps)} FPS | {len(self.detections)} OBJECTS")

        elif action == "quit":
            self._should_quit = True
            reply = "Shutting down HoloVision"
            self._show_toast("SHUTTING DOWN...")

        if reply:
            self.speaker.speak(reply)
        return reply

    def process_frame(self, frame):
        """Run one full perception, smoothing, voice, UI, physics, scanning, and rendering pass."""
        self._ensure_detectors()

        fps = self.fps_counter.update()
        tick = time.perf_counter()

        # Sync responsive layout once for the active frame dimensions
        self._last_frame_shape = frame.shape
        self.controls.sync_layout(frame.shape[1])
        if (
            not self._custom_objects
            and self._initialized_layout_shape != frame.shape[:2]
        ):
            self._initialized_layout_shape = frame.shape[:2]
            if frame.shape[1] >= 900:
                self.objects = default_virtual_objects(frame.shape)

        # Preserve a clean frame copy for YOLO detection and un-annotated object snapshots
        clean_frame = frame.copy()
        self._last_clean_frame = clean_frame

        # Hand tracking (respects live HANDS: ON/OFF toggle) + adaptive jitter smoothing
        frame = self.hand_detector.findHands(frame, draw=self.controls.show_landmarks)
        raw_hands = self.hand_detector.findAllPositions(frame)
        all_hands = self.smoother.smooth(raw_hands) if self.smoother else raw_hands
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

        # Update floating UI controls (paused if user is currently dragging a virtual orb)
        any_grabbed_before = any(obj.grabbed for obj in self.objects)
        controls_state = self.controls.update(hands_pinch, paused=any_grabbed_before)
        self._apply_control_events(controls_state)

        # Update virtual orbs (paused while interacting with floating UI controls)
        if not controls_state["is_interacting"]:
            update_virtual_objects(self.objects, hands_pinch, frame_shape=frame.shape)

        # Step smooth inertia glide & edge bounce for released orbs
        for obj in self.objects:
            obj.step_physics(frame_shape=frame.shape)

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

        # Drain & execute any queued voice commands without blocking
        executed_voice = []
        if self.voice_controller is not None:
            for cmd in self.voice_controller.poll_commands():
                reply = self.execute_voice_command(
                    cmd,
                    clean_frame=clean_frame,
                    target=target,
                    hand_count=hand_count,
                    fps=fps,
                )
                executed_voice.append({"command": cmd, "reply": reply})

        # Stream clean webcam frames (~1 FPS internally) to Gemini 4 Live when active
        if self.gemini_live is not None and self.gemini_live.is_active:
            self.gemini_live.push_frame(clean_frame)

        # Drain completed AI Vision Assistant responses and speak answers aloud
        ai_responses = []
        if self.vision_assistant is not None:
            for res in self.vision_assistant.poll_responses():
                ai_responses.append(res)
                if self.speaker is not None and res.get("answer"):
                    self.speaker.speak(res["answer"])

        # Pause scanner gesture triggers while dragging a virtual orb or using floating UI
        any_grabbed = any(obj.grabbed for obj in self.objects)
        scanner_state = self.scanner.update(
            detections=self.detections,
            pointed_target=target,
            gesture=gesture,
            clean_frame=clean_frame,
            paused=any_grabbed or controls_state["is_interacting"],
        )

        # Render layers: virtual orbs -> scanner/YOLO -> visor overlay -> HUD -> controls -> cursors
        for obj in self.objects:
            obj.draw(frame, holo_mode=self.holo_fx)

        if self.controls.yolo_enabled or self.scanner.locked_detection is not None:
            self.scanner.draw(
                frame,
                self.detections,
                target,
                scanner_state,
                tick=tick,
                toolbar_rect=self.controls.panel_rect,
            )

        if self.holo_fx:
            draw_holo_frame_overlay(frame, tick=tick, show_guide=self.show_guide)

        live_ui = self.gemini_live.get_ui_state() if self.gemini_live else None
        if live_ui and live_ui["visible"]:
            voice_ui = {
                "enabled": True,
                "available": True,
                "status": live_ui["status"],
                "mic_level": live_ui.get("mic_level", 0.0),
                "transcript": (
                    self.gemini_live.user_transcript
                    if self.gemini_live and self.gemini_live.user_transcript
                    else "Gemini 4 Live | L: Stop"
                ),
            }
        else:
            voice_ui = self.voice_controller.get_ui_state() if self.voice_controller else None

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
            tick=tick,
            voice_state=voice_ui,
        )

        self.controls.draw(frame, hands_pinch=hands_pinch)

        if self.holo_fx and all_hands and hands_pinch:
            draw_hand_cursors(frame, all_hands, hands_pinch, tick=tick)

        ai_ui = (
            live_ui
            if (live_ui and live_ui["visible"])
            else (self.vision_assistant.get_ui_state() if self.vision_assistant else None)
        )
        if ai_ui and ai_ui["visible"]:
            draw_ai_response_card(frame, ai_ui, tick=tick)

        help_visible = self.scanner._time() < self._help_until
        if help_visible:
            draw_voice_help_overlay(frame)

        full_screenshot_path = None
        if self._pending_full_screenshot:
            self._pending_full_screenshot = False
            full_screenshot_path = self.save_full_screenshot(frame)

        state = {
            "fps": fps,
            "hand_count": hand_count,
            "gesture": gesture,
            "finger_states": finger_states,
            "detections": self.detections,
            "target": target,
            "scanner": scanner_state,
            "controls": controls_state,
            "holo_fx": self.holo_fx,
            "show_guide": self.show_guide,
            "help_visible": help_visible,
            "full_screenshot_path": full_screenshot_path,
            "voice": voice_ui,
            "executed_voice": executed_voice,
            "ai": ai_ui,
            "ai_responses": ai_responses,
            "should_quit": self._should_quit,
        }
        return frame, state

    def run(self):
        """Open camera, start voice listener, run real-time loop, and release resources."""
        self._ensure_detectors()
        self._should_quit = False

        if self.enable_voice and self.voice_controller is not None:
            mic_started = self.voice_controller.start()
            if mic_started:
                self.speaker.speak("HoloVision online. Voice commands ready.")

        try:
            with self.camera:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(
                    self.window_name,
                    self.window_size[0],
                    self.window_size[1],
                )

                while not self._should_quit:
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
                    elif key == ord("h"):
                        self.holo_fx = not self.holo_fx
                    elif key == ord("g"):
                        self.show_guide = not self.show_guide
                    elif key == ord("v") and self.voice_controller is not None:
                        enabled = self.voice_controller.toggle_enabled()
                        self._show_toast(f"VOICE MIC: {'ON' if enabled else 'MUTED'}")
                    elif key == ord("m") and self.speaker is not None:
                        if self.speaker.muted:
                            self.speaker.unmute()
                            self._show_toast("VOICE FEEDBACK: ON")
                        else:
                            self.speaker.mute()
                            self._show_toast("VOICE FEEDBACK: MUTED")
                    elif key in (ord("?"), ord("/")):
                        now = self.scanner._time()
                        self._help_until = 0.0 if now < self._help_until else now + 8.0
                    elif key == ord("l"):
                        self.toggle_gemini_live()
                    elif key == ord("a") and self.vision_assistant is not None:
                        focus = self.scanner.locked_detection or self._last_target
                        prompt_q = (
                            f"Describe this {focus['name']} and any notable details."
                            if focus is not None
                            else "Briefly describe what you see in front of the camera."
                        )
                        started = self.vision_assistant.ask(
                            question=prompt_q,
                            frame=self._last_clean_frame,
                            locked_detection=focus,
                            detections=self.detections,
                        )
                        if started:
                            self._show_toast("AI VISION: ANALYZING...")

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
            if self.gemini_live is not None:
                self.gemini_live.stop()
            if self.voice_controller is not None:
                self.voice_controller.stop()
            if self.speaker is not None:
                self.speaker.close()
            cv2.destroyAllWindows()
