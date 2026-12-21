import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.core.engine import HoloVisionEngine, default_virtual_objects
from src.object_detection.object_scanner import ObjectScanner
from src.ui.holo_effects import draw_voice_help_overlay
from src.ui.hud import HUD
from src.utils.fps import FPSCounter
from src.voice.command_parser import (
    normalize_object_query,
    normalize_transcript,
    parse_voice_command,
)
from src.voice.speaker import VoiceSpeaker
from src.voice.voice_controller import VoiceController


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeHandDetector:
    def findHands(self, frame, draw=True):
        return frame

    def findAllPositions(self, frame):
        return []

    def findDistance(self, p1, p2, frame, draw=False):
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


class FakeObjectDetector:
    def __init__(self, detections=None, confidence=0.50):
        self.detections = detections or []
        self.confidence = confidence
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return list(self.detections)


class TestVoiceCommandParser(unittest.TestCase):
    def test_wake_prefix_stripping_and_core_commands(self):
        self.assertEqual(normalize_transcript("Hey HoloVision, spawn orb!"), "spawn orb")
        self.assertEqual(parse_voice_command("Hey HoloVision spawn orb")["action"], "spawn_object")
        self.assertEqual(parse_voice_command("holo take a photo")["action"], "snapshot")
        self.assertEqual(parse_voice_command("what is this")["action"], "identify")
        self.assertEqual(parse_voice_command("lock target")["action"], "lock")
        self.assertEqual(parse_voice_command("unlock")["action"], "unlock")
        self.assertEqual(parse_voice_command("turn off detection")["action"], "yolo_off")
        self.assertEqual(parse_voice_command("enable yolo")["action"], "yolo_on")
        self.assertEqual(parse_voice_command("hide skeleton")["action"], "hands_off")
        self.assertEqual(parse_voice_command("show hands")["action"], "hands_on")
        self.assertEqual(parse_voice_command("holo off")["action"], "holo_off")
        self.assertEqual(parse_voice_command("hide guide")["action"], "guide_off")
        self.assertEqual(parse_voice_command("be quiet")["action"], "mute_tts")
        self.assertEqual(parse_voice_command("unmute")["action"], "unmute_tts")
        self.assertEqual(parse_voice_command("system status")["action"], "status")
        self.assertEqual(parse_voice_command("shut down")["action"], "quit")

    def test_confidence_parsing_and_clamping(self):
        c1 = parse_voice_command("set confidence to 75 percent")
        self.assertEqual(c1["action"], "set_confidence")
        self.assertAlmostEqual(c1["value"], 0.75, places=2)

        c_low = parse_voice_command("confidence 5")
        self.assertAlmostEqual(c_low["value"], 0.15, places=2)

        c_high = parse_voice_command("threshold 99%")
        self.assertAlmostEqual(c_high["value"], 0.90, places=2)

    def test_unrecognized_and_empty_return_none(self):
        self.assertIsNone(parse_voice_command(""))
        self.assertIsNone(parse_voice_command("hey holovision"))
        self.assertIsNone(parse_voice_command("the weather is nice today"))

    def test_smart_scene_and_scanner_commands_and_aliases(self):
        self.assertEqual(normalize_object_query("my phones"), "cell phone")
        self.assertEqual(normalize_object_query("the water bottles"), "bottle")
        self.assertEqual(normalize_object_query("people right now"), "person")

        find_phone = parse_voice_command("hey holovision find my phone")
        self.assertEqual(find_phone["action"], "find_object")
        self.assertEqual(find_phone["query"], "cell phone")

        lock_bottle = parse_voice_command("lock bottle")
        self.assertEqual(lock_bottle["action"], "find_object")
        self.assertEqual(lock_bottle["query"], "bottle")

        # Word boundary regression: "unlock bottle" must unlock, NOT find_object
        self.assertEqual(parse_voice_command("unlock bottle")["action"], "unlock")

        count_all = parse_voice_command("count objects")
        self.assertEqual(count_all["action"], "count_objects")
        self.assertIsNone(count_all["query"])

        count_people = parse_voice_command("how many people are there")
        self.assertEqual(count_people["action"], "count_objects")
        self.assertEqual(count_people["query"], "person")

        self.assertEqual(parse_voice_command("full screenshot")["action"], "full_screenshot")
        self.assertEqual(parse_voice_command("save screen")["action"], "full_screenshot")
        self.assertEqual(parse_voice_command("what time is it")["action"], "tell_time")
        self.assertEqual(parse_voice_command("what is the date")["action"], "tell_date")
        self.assertEqual(parse_voice_command("help")["action"], "show_help")
        self.assertEqual(parse_voice_command("what can you do")["action"], "show_help")
        self.assertEqual(parse_voice_command("hide help")["action"], "hide_help")


class TestVoiceControllerAndSpeaker(unittest.TestCase):
    def test_speaker_mute_and_speak(self):
        spoken = []
        speaker = VoiceSpeaker(enabled=True, say_func=spoken.append)

        self.assertTrue(speaker.speak("HoloVision online"))
        self.assertEqual(spoken, ["HoloVision online"])

        speaker.mute()
        self.assertFalse(speaker.speak("Should not speak"))
        self.assertEqual(len(spoken), 1)

        speaker.unmute()
        self.assertTrue(speaker.speak("Back online"))
        self.assertEqual(spoken[-1], "Back online")

    def test_controller_transcribes_queues_and_expires_transcript(self):
        clock = FakeClock(10.0)
        vc = VoiceController(
            transcribe_func=lambda pcm: "Hey Holo spawn orb",
            time_func=clock,
        )

        cmd = vc.process_audio_bytes(b"\x00\x01" * 100)
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd["action"], "spawn_object")

        ui_now = vc.get_ui_state()
        self.assertEqual(ui_now["transcript"], "Hey Holo spawn orb")

        queued = vc.poll_commands()
        self.assertEqual(len(queued), 1)
        self.assertEqual(queued[0]["action"], "spawn_object")
        self.assertEqual(vc.poll_commands(), [])

        # Transcript fades out from HUD after 3.5s
        clock.advance(4.0)
        self.assertEqual(vc.get_ui_state()["transcript"], "")


class TestEngineVoiceIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_voice_commands_drive_engine_scanner_controls_and_tts(self):
        clock = FakeClock(1.0)
        spoken = []
        vc = VoiceController(time_func=clock)
        speaker = VoiceSpeaker(enabled=True, say_func=spoken.append)
        bottle = {"name": "bottle", "confidence": 0.93, "box": (400, 150, 500, 320)}
        fake_yolo = FakeObjectDetector([bottle], confidence=0.50)

        engine = HoloVisionEngine(
            hand_detector=FakeHandDetector(),
            object_detector=fake_yolo,
            scanner=ObjectScanner(screenshot_dir=self.temp_dir.name, time_func=clock),
            voice_controller=vc,
            speaker=speaker,
            fps_counter=FPSCounter(time_func=clock),
            objects=default_virtual_objects(),
            yolo_interval=1,
        )

        # Frame 1: detect bottle + voice "lock target" + "what is this"
        vc.submit_transcript("lock target")
        vc.submit_transcript("what is this")
        clock.advance(0.1)
        _, s1 = engine.process_frame(np.full((480, 640, 3), 90, dtype=np.uint8))
        self.assertIsNotNone(engine.scanner.locked_detection)
        self.assertEqual(engine.scanner.locked_detection["name"], "bottle")
        self.assertTrue(any("bottle" in msg.lower() for msg in spoken))

        # Frame 2: voice "snapshot" saves clean PNG, "spawn orb" adds 4th orb, "set confidence 75" updates slider & detector
        vc.submit_transcript("take a photo")
        vc.submit_transcript("spawn orb")
        vc.submit_transcript("set confidence 75")
        clock.advance(0.1)
        engine.process_frame(np.full((480, 640, 3), 90, dtype=np.uint8))
        self.assertIsNotNone(engine.scanner.last_snapshot_path)
        self.assertTrue(Path(engine.scanner.last_snapshot_path).exists())
        self.assertEqual(len(engine.objects), 4)
        self.assertAlmostEqual(engine.controls.confidence, 0.75, places=2)
        self.assertAlmostEqual(fake_yolo.confidence, 0.75, places=2)

        # Frame 3: voice "yolo off" disables detection & unlocks; "mute" silences speaker; "quit" sets should_quit
        vc.submit_transcript("yolo off")
        vc.submit_transcript("mute")
        vc.submit_transcript("shut down")
        clock.advance(0.1)
        _, s3 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(engine.controls.yolo_enabled)
        self.assertIsNone(engine.scanner.locked_detection)
        self.assertTrue(speaker.muted)
        self.assertTrue(s3["should_quit"])

    def test_hud_renders_all_voice_states_cleanly(self):
        hud = HUD()
        for status, level, transcript in (
            ("LISTENING", 0.1, ""),
            ("HEARING", 0.85, ""),
            ("THINKING", 0.4, "spawn orb"),
            ("MUTED", 0.0, ""),
        ):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            hud.draw(
                frame=frame,
                hand_detected=False,
                gesture="No Hand",
                object_count=3,
                fps=28.0,
                voice_state={
                    "status": status,
                    "mic_level": level,
                    "transcript": transcript,
                },
            )
            self.assertGreater(int(frame.sum()), 0)

    def test_smart_scene_find_count_full_screenshot_time_and_help(self):
        clock = FakeClock(10.0)
        spoken = []
        vc = VoiceController(time_func=clock)
        speaker = VoiceSpeaker(enabled=True, say_func=spoken.append)
        detections = [
            {"name": "bottle", "confidence": 0.72, "box": (260, 150, 320, 300)},
            {"name": "bottle", "confidence": 0.94, "box": (380, 150, 440, 310)},
            {"name": "cell phone", "confidence": 0.91, "box": (490, 200, 560, 340)},
        ]
        fake_yolo = FakeObjectDetector(detections, confidence=0.50)

        engine = HoloVisionEngine(
            hand_detector=FakeHandDetector(),
            object_detector=fake_yolo,
            scanner=ObjectScanner(screenshot_dir=self.temp_dir.name, time_func=clock),
            voice_controller=vc,
            speaker=speaker,
            fps_counter=FPSCounter(time_func=clock),
            objects=default_virtual_objects(),
            yolo_interval=1,
        )

        # Frame 1: find phone (alias -> cell phone), count objects, how many bottles
        vc.submit_transcript("find phone")
        vc.submit_transcript("count objects")
        vc.submit_transcript("how many bottles")
        clock.advance(0.1)
        engine.process_frame(np.full((480, 640, 3), 50, dtype=np.uint8))

        self.assertIsNotNone(engine.scanner.locked_detection)
        self.assertEqual(engine.scanner.locked_detection["name"], "cell phone")
        self.assertTrue(any("3 objects" in s for s in spoken))
        self.assertTrue(any("2 bottles" in s for s in spoken))

        # Frame 2: find missing object + time + date + show help + full screenshot
        vc.submit_transcript("find dog")
        vc.submit_transcript("what time is it")
        vc.submit_transcript("what is the date")
        vc.submit_transcript("help")
        vc.submit_transcript("full screenshot")
        clock.advance(0.1)
        _, state2 = engine.process_frame(np.full((480, 640, 3), 50, dtype=np.uint8))

        self.assertTrue(any("don't see a dog" in s.lower() for s in spoken))
        self.assertTrue(any(s.startswith("It is ") for s in spoken))
        self.assertTrue(any(s.startswith("Today is ") for s in spoken))
        self.assertTrue(state2["help_visible"])
        self.assertIsNotNone(state2["full_screenshot_path"])
        self.assertTrue(Path(state2["full_screenshot_path"]).exists())

        # Frame 3: hide help hides immediately
        vc.submit_transcript("hide help")
        clock.advance(0.1)
        _, state3 = engine.process_frame(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertFalse(state3["help_visible"])

        # Help overlay renders cleanly on 720p too
        frame_hd = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_voice_help_overlay(frame_hd)
        self.assertGreater(int(frame_hd.sum()), 0)


if __name__ == "__main__":
    unittest.main()
