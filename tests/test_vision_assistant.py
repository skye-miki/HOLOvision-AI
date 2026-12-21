import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from src.ai.vision_assistant import VisionAssistant, load_env_file
from src.core.engine import HoloVisionEngine, default_virtual_objects
from src.ui.holo_effects import draw_ai_response_card
from src.utils.fps import FPSCounter
from src.voice.command_parser import parse_voice_command
from src.voice.speaker import VoiceSpeaker
from src.voice.voice_controller import VoiceController


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeResponse:
    def __init__(self, payload, status_error=None):
        self._payload = payload
        self._status_error = status_error

    def raise_for_status(self):
        if self._status_error:
            raise self._status_error

    def json(self):
        return self._payload


class FakeHandDetector:
    def findHands(self, frame, draw=True):
        return frame

    def findAllPositions(self, frame):
        return []

    def findDistance(self, p1, p2, frame, draw=False):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


class FakeObjectDetector:
    def __init__(self, detections=None):
        self.detections = detections or []
        self.confidence = 0.5

    def detect(self, frame):
        return list(self.detections)


class TestVisionAssistant(unittest.TestCase):
    def test_env_loader_and_provider_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nGEMINI_API_KEY="gem-123"\nOPENAI_API_KEY=oa-456\n',
                encoding="utf-8",
            )
            parsed = load_env_file(env_file)
            self.assertEqual(parsed["GEMINI_API_KEY"], "gem-123")
            self.assertEqual(parsed["OPENAI_API_KEY"], "oa-456")

            va_gem = VisionAssistant(gemini_api_key="gem-123", openai_api_key="oa-456")
            self.assertEqual(va_gem.provider_name, "GEMINI")

            va_oa = VisionAssistant(gemini_api_key="", openai_api_key="oa-456")
            self.assertEqual(va_oa.provider_name, "OPENAI")

            va_local = VisionAssistant(gemini_api_key="", openai_api_key="")
            self.assertEqual(va_local.provider_name, "LOCAL")

    def test_gemini_request_and_parsing(self):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "That is a blue stainless steel bottle."}]}}
                    ]
                }
            )

        va = VisionAssistant(
            gemini_api_key="test-gem-key",
            openai_api_key="",
            gemini_model="gemini-2.5-flash",
            request_func=fake_post,
        )
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        res = va.ask_sync("What color is this bottle?", frame)

        self.assertEqual(res["provider"], "GEMINI")
        self.assertIn("gemini-2.5-flash:generateContent", captured["url"])
        self.assertEqual(captured["headers"]["x-goog-api-key"], "test-gem-key")
        self.assertEqual(res["answer"], "That is a blue stainless steel bottle.")

    def test_openai_request_and_parsing(self):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse(
                {
                    "choices": [
                        {"message": {"content": "There is a laptop and a coffee mug on the desk."}}
                    ]
                }
            )

        va = VisionAssistant(
            gemini_api_key="",
            openai_api_key="test-oa-key",
            openai_model="gpt-4o-mini",
            request_func=fake_post,
        )
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)
        res = va.ask_sync("Summarize my desk", frame)

        self.assertEqual(res["provider"], "OPENAI")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer test-oa-key")
        self.assertEqual(res["answer"], "There is a laptop and a coffee mug on the desk.")

    def test_local_fallback_and_network_error_handling(self):
        va_local = VisionAssistant(gemini_api_key="", openai_api_key="")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        locked = {"name": "bottle", "confidence": 0.92, "box": (100, 100, 200, 260)}

        res_locked = va_local.ask_sync("What is this?", frame, locked_detection=locked)
        self.assertEqual(res_locked["provider"], "LOCAL")
        self.assertIn("bottle", res_locked["answer"].lower())
        self.assertIn(".env", res_locked["answer"])

        def broken_post(*args, **kwargs):
            raise ConnectionError("offline")

        va_err = VisionAssistant(gemini_api_key="k", openai_api_key="", request_func=broken_post)
        res_err = va_err.ask_sync("Describe", frame)
        self.assertIn("ConnectionError", res_err["answer"])

    def test_async_ask_poll_dismiss_and_voice_integration(self):
        clock = FakeClock(5.0)
        spoken = []
        vc = VoiceController(time_func=clock)
        speaker = VoiceSpeaker(enabled=True, say_func=spoken.append)

        def fake_post(*args, **kwargs):
            return FakeResponse(
                {"candidates": [{"content": {"parts": [{"text": "It is a matte black wireless mouse."}]}}]}
            )

        va = VisionAssistant(
            gemini_api_key="gem-key",
            openai_api_key="",
            card_duration=8.0,
            request_func=fake_post,
            time_func=clock,
        )

        # Verify parser for AI commands
        c_ask = parse_voice_command("Hey HoloVision ask what kind of mouse is this")
        self.assertEqual(c_ask["action"], "ask_ai")
        self.assertEqual(c_ask["question"], "what kind of mouse is this")
        self.assertEqual(parse_voice_command("analyze scene")["action"], "ask_ai_analyze")
        self.assertEqual(parse_voice_command("read this")["action"], "ask_ai_read")
        self.assertEqual(parse_voice_command("close assistant")["action"], "dismiss_ai")

        engine = HoloVisionEngine(
            hand_detector=FakeHandDetector(),
            object_detector=FakeObjectDetector(
                [{"name": "mouse", "confidence": 0.88, "box": (320, 200, 420, 300)}]
            ),
            voice_controller=vc,
            speaker=speaker,
            vision_assistant=va,
            fps_counter=FPSCounter(time_func=clock),
            objects=default_virtual_objects(),
            yolo_interval=1,
        )

        vc.submit_transcript("ask what kind of mouse is this")
        clock.advance(0.1)
        engine.process_frame(np.full((480, 640, 3), 60, dtype=np.uint8))

        # Wait briefly for fast mocked background thread to enqueue result
        deadline = time.perf_counter() + 2.0
        while va.is_busy and time.perf_counter() < deadline:
            time.sleep(0.01)

        clock.advance(0.2)
        frame_out, state = engine.process_frame(np.full((480, 640, 3), 60, dtype=np.uint8))
        self.assertEqual(len(state["ai_responses"]), 1)
        self.assertEqual(state["ai"]["status"], "READY")
        self.assertTrue(state["ai"]["visible"])
        self.assertIn("wireless mouse", state["ai"]["answer"])
        self.assertTrue(any("wireless mouse" in s for s in spoken))
        self.assertGreater(int(frame_out.sum()), 0)

        # Voice "close assistant" dismisses card cleanly
        vc.submit_transcript("close assistant")
        clock.advance(0.2)
        _, state_dismissed = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(state_dismissed["ai"]["visible"])

    def test_ai_card_renders_analyzing_and_ready_states(self):
        for busy in (True, False):
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            draw_ai_response_card(
                frame,
                {
                    "visible": True,
                    "busy": busy,
                    "provider": "GEMINI",
                    "question": "What is on my desk right now?",
                    "answer": "You have a stainless steel water bottle, a silver laptop, and a ceramic coffee mug.",
                    "remaining_ratio": 0.75,
                },
                tick=1.5,
            )
            self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()
