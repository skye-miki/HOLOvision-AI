import math
import tempfile
import time
from types import SimpleNamespace
import unittest
from pathlib import Path

import numpy as np

from src.ai.gemini_live import GeminiLiveSession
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


class FakeInteractionsAPI:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        idx = len(self.calls)
        text = self.replies[min(idx - 1, len(self.replies) - 1)]
        return SimpleNamespace(id=f"inter_{idx}", output_text=text)


class FakeGeminiClient:
    def __init__(self, replies):
        self.interactions = FakeInteractionsAPI(replies)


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

            va_gem = VisionAssistant(
                gemini_api_key="gem-123",
                openai_api_key="oa-456",
                env_path=Path(tmp) / "missing.env",
            )
            self.assertEqual(va_gem.provider_name, "GEMINI")
            self.assertEqual(va_gem.gemini_model, "gemini-4-hydrogen")

            # Deprecated 2.5 model auto-upgrades to gemini-4-hydrogen
            va_legacy = VisionAssistant(
                gemini_api_key="gem-123",
                gemini_model="gemini-2.5-flash",
                env_path=Path(tmp) / "missing.env",
            )
            self.assertEqual(va_legacy.gemini_model, "gemini-4-hydrogen")

            va_oa = VisionAssistant(
                gemini_api_key="",
                openai_api_key="oa-456",
                env_path=Path(tmp) / "missing.env",
            )
            self.assertEqual(va_oa.provider_name, "OPENAI")

            va_local = VisionAssistant(
                gemini_api_key="",
                openai_api_key="",
                env_path=Path(tmp) / "missing.env",
            )
            self.assertEqual(va_local.provider_name, "LOCAL")

    def test_gemini_interactions_sdk_and_multiturn_chain(self):
        fake_client = FakeGeminiClient(
            [
                "That is a blue stainless steel bottle.",
                "Yes, it looks about 750ml in size.",
            ]
        )

        va = VisionAssistant(
            gemini_api_key="test-gem-key",
            openai_api_key="",
            gemini_client=fake_client,
        )
        frame = np.full((480, 640, 3), 80, dtype=np.uint8)

        res1 = va.ask_sync("What color is this bottle?", frame)
        self.assertEqual(res1["provider"], "GEMINI")
        self.assertEqual(res1["answer"], "That is a blue stainless steel bottle.")
        call1 = fake_client.interactions.calls[0]
        self.assertEqual(call1["model"], "gemini-4-hydrogen")
        self.assertEqual(call1["input"][0]["type"], "text")
        self.assertEqual(call1["input"][1]["type"], "image")
        self.assertEqual(call1["input"][1]["mime_type"], "image/jpeg")
        self.assertNotIn("previous_interaction_id", call1)

        # Second turn automatically chains previous_interaction_id
        res2 = va.ask_sync("How big is it?", frame)
        self.assertEqual(res2["answer"], "Yes, it looks about 750ml in size.")
        call2 = fake_client.interactions.calls[1]
        self.assertEqual(call2["previous_interaction_id"], "inter_1")

        # Reset clears chain
        va.reset_conversation()
        self.assertIsNone(va._last_interaction_id)

    def test_openai_fallback_request_and_parsing(self):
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

    def test_local_fallback_and_sdk_error_handling(self):
        va_local = VisionAssistant(gemini_api_key="", openai_api_key="")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        locked = {"name": "bottle", "confidence": 0.92, "box": (100, 100, 200, 260)}

        res_locked = va_local.ask_sync("What is this?", frame, locked_detection=locked)
        self.assertEqual(res_locked["provider"], "LOCAL")
        self.assertIn("bottle", res_locked["answer"].lower())
        self.assertIn(".env", res_locked["answer"])

        class BrokenClient:
            class interactions:
                @staticmethod
                def create(**kwargs):
                    raise ConnectionError("offline")

        va_err = VisionAssistant(gemini_api_key="k", openai_api_key="", gemini_client=BrokenClient())
        res_err = va_err.ask_sync("Describe", frame)
        self.assertIn("ConnectionError", res_err["answer"])

    def test_async_ask_poll_dismiss_and_voice_integration(self):
        clock = FakeClock(5.0)
        spoken = []
        vc = VoiceController(time_func=clock)
        speaker = VoiceSpeaker(enabled=True, say_func=spoken.append)

        fake_client = FakeGeminiClient(["It is a matte black wireless mouse."])
        va = VisionAssistant(
            gemini_api_key="gem-key",
            openai_api_key="",
            card_duration=8.0,
            gemini_client=fake_client,
            time_func=clock,
        )

        # Verify parser for AI & Live commands
        c_ask = parse_voice_command("Hey HoloVision ask what kind of mouse is this")
        self.assertEqual(c_ask["action"], "ask_ai")
        self.assertEqual(c_ask["question"], "what kind of mouse is this")
        self.assertEqual(parse_voice_command("analyze scene")["action"], "ask_ai_analyze")
        self.assertEqual(parse_voice_command("read this")["action"], "ask_ai_read")
        self.assertEqual(parse_voice_command("close assistant")["action"], "dismiss_ai")
        self.assertEqual(parse_voice_command("live mode on")["action"], "live_on")
        self.assertEqual(parse_voice_command("stop live")["action"], "live_off")
        self.assertEqual(parse_voice_command("toggle live")["action"], "toggle_live")

        engine = HoloVisionEngine(
            hand_detector=FakeHandDetector(),
            object_detector=FakeObjectDetector(
                [{"name": "mouse", "confidence": 0.88, "box": (320, 200, 420, 300)}]
            ),
            voice_controller=vc,
            speaker=speaker,
            vision_assistant=va,
            gemini_live=GeminiLiveSession(api_key="", enable_audio_io=False),
            fps_counter=FPSCounter(time_func=clock),
            objects=default_virtual_objects(),
            yolo_interval=1,
        )

        vc.submit_transcript("ask what kind of mouse is this")
        clock.advance(0.1)
        engine.process_frame(np.full((480, 640, 3), 60, dtype=np.uint8))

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


class TestGeminiLiveSession(unittest.TestCase):
    def test_live_config_builds_with_real_google_genai_types(self):
        from google.genai import types

        live = GeminiLiveSession(api_key="test-key", voice_name="Kore", enable_audio_io=False)
        self.assertEqual(live.model, "gemini-4-live")
        self.assertTrue(live.is_configured)

        cfg = live._build_live_config(types)
        self.assertEqual(cfg.response_modalities, [types.Modality.AUDIO])
        self.assertIsNotNone(cfg.input_audio_transcription)
        self.assertIsNotNone(cfg.output_audio_transcription)
        self.assertEqual(cfg.speech_config.voice_config.prebuilt_voice_config.voice_name, "Kore")

    def test_playback_buffer_server_events_interrupt_and_go_away(self):
        live = GeminiLiveSession(api_key="test-key", enable_audio_io=False)

        # Server event containing both audio bytes and transcriptions
        event = SimpleNamespace(
            go_away=None,
            server_content=SimpleNamespace(
                interrupted=False,
                turn_complete=False,
                model_turn=SimpleNamespace(
                    parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"\x01\x02\x03\x04"))]
                ),
                input_transcription=SimpleNamespace(text="What is this?"),
                output_transcription=SimpleNamespace(text="It looks like a keyboard."),
            ),
        )
        self.assertIsNone(live._handle_server_message(event))
        self.assertEqual(live.user_transcript, "What is this?")
        self.assertEqual(live.model_transcript, "It looks like a keyboard.")
        self.assertEqual(live._read_playback_bytes(6), b"\x01\x02\x03\x04\x00\x00")

        # Interruption clears pending audio immediately
        live._enqueue_playback_audio(b"\x09\x09\x09\x09")
        interrupt_event = SimpleNamespace(
            go_away=None,
            server_content=SimpleNamespace(
                interrupted=True,
                turn_complete=False,
                model_turn=None,
                input_transcription=None,
                output_transcription=None,
            ),
        )
        live._handle_server_message(interrupt_event)
        self.assertEqual(live._read_playback_bytes(4), b"\x00\x00\x00\x00")

        # GoAway triggers graceful reconnect signal
        go_away_event = SimpleNamespace(go_away=SimpleNamespace(time_left="30s"), server_content=None)
        self.assertEqual(live._handle_server_message(go_away_event), "go_away")
        self.assertEqual(live.status, "RECONNECTING")

    def test_live_start_without_key_fails_gracefully_and_jpeg_encodes(self):
        live = GeminiLiveSession(api_key="", enable_audio_io=False)
        self.assertFalse(live.is_configured)
        self.assertFalse(live.start())
        self.assertEqual(live.status, "NO KEY")

        jpeg = GeminiLiveSession.encode_live_frame_jpeg(np.full((720, 1280, 3), 100, dtype=np.uint8))
        self.assertIsNotNone(jpeg)
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))

    def test_ai_card_renders_live_and_analyzing_states(self):
        for status, busy in (("LIVE", False), ("CONNECTING", True), ("READY", False)):
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            draw_ai_response_card(
                frame,
                {
                    "visible": True,
                    "busy": busy,
                    "status": status,
                    "provider": "GEMINI 4 LIVE",
                    "question": "What am I holding right now?",
                    "answer": "You are holding a metallic water bottle near your laptop.",
                    "remaining_ratio": 1.0,
                },
                tick=1.5,
            )
            self.assertGreater(int(frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()
