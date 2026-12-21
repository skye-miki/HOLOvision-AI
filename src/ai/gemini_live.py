import asyncio
from collections import deque
import contextlib
import os
import threading
import time

import cv2
import numpy as np

from src.ai.vision_assistant import load_env_file


class GeminiLiveSession:
    """Real-time bidirectional Gemini 4 Live (audio + live webcam video) session.

    Uses the official google-genai SDK with api_version='v1beta' and model='gemini-4-live':
    - Input audio: 16kHz 16-bit LE mono PCM via sounddevice.InputStream
    - Input video: ~1 FPS JPEG camera frames via send_realtime_input(video=...)
    - Output audio: 24kHz 16-bit LE mono PCM played via sounddevice.OutputStream
    - Live input & output transcriptions surfaced cleanly for the HoloVision HUD.
    """

    DEFAULT_MODEL = "gemini-4-live"
    INPUT_SAMPLE_RATE = 16000
    OUTPUT_SAMPLE_RATE = 24000
    SYSTEM_INSTRUCTION = (
        "You are HoloVision AI, a crisp, helpful real-time spatial vision assistant "
        "seeing the user's live webcam feed and hearing their microphone. "
        "Keep spoken answers concise, direct, and friendly."
    )

    def __init__(
        self,
        api_key=None,
        model=None,
        voice_name=None,
        video_fps=1.0,
        env_path=".env",
        client=None,
        enable_audio_io=True,
        time_func=None,
    ):
        env_file = load_env_file(env_path)

        def _get(name, default=""):
            return os.environ.get(name) or env_file.get(name) or default

        self.api_key = (api_key if api_key is not None else _get("GEMINI_API_KEY")).strip()
        self.model = model or _get("GEMINI_LIVE_MODEL", self.DEFAULT_MODEL)
        self.voice_name = (voice_name if voice_name is not None else _get("GEMINI_LIVE_VOICE")).strip()
        self.video_fps = max(0.2, min(5.0, float(video_fps)))
        self._client = client
        self._enable_audio_io = bool(enable_audio_io)
        self._time = time_func or time.perf_counter

        self._thread = None
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_frame = None

        # Thread-safe audio playback buffer (24kHz int16 mono bytes)
        self._playback_lock = threading.Lock()
        self._playback_chunks = deque()
        self._playback_remainder = b""

        # Live UI telemetry
        self.status = "OFF"
        self.mic_level = 0.0
        self.user_transcript = ""
        self.model_transcript = ""
        self.last_error = None

    @property
    def is_configured(self):
        return bool(self._client is not None or self.api_key)

    @property
    def is_active(self):
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def push_frame(self, frame):
        """Store the latest clean BGR webcam frame for ~1 FPS Live video streaming."""
        if frame is None or not self.is_active:
            return
        with self._frame_lock:
            self._latest_frame = frame.copy()

    @staticmethod
    def encode_live_frame_jpeg(frame, max_width=640, quality=70):
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(frame, (max_width, max(1, int(h * scale))))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None

    def _enqueue_playback_audio(self, pcm_bytes):
        if not pcm_bytes:
            return
        with self._playback_lock:
            self._playback_chunks.append(bytes(pcm_bytes))

    def _clear_playback_audio(self):
        with self._playback_lock:
            self._playback_chunks.clear()
            self._playback_remainder = b""

    def _read_playback_bytes(self, num_bytes):
        """Pull exactly num_bytes of 24kHz PCM from the playback queue (zero-padded if idle)."""
        out = bytearray()
        with self._playback_lock:
            if self._playback_remainder:
                take = min(num_bytes, len(self._playback_remainder))
                out.extend(self._playback_remainder[:take])
                self._playback_remainder = self._playback_remainder[take:]

            while len(out) < num_bytes and self._playback_chunks:
                chunk = self._playback_chunks.popleft()
                need = num_bytes - len(out)
                if len(chunk) <= need:
                    out.extend(chunk)
                else:
                    out.extend(chunk[:need])
                    self._playback_remainder = chunk[need:]

        if len(out) < num_bytes:
            out.extend(b"\x00" * (num_bytes - len(out)))
        return bytes(out)

    def _build_live_config(self, types):
        kwargs = {
            "response_modalities": [types.Modality.AUDIO],
            "system_instruction": types.Content(
                parts=[types.Part(text=self.SYSTEM_INSTRUCTION)]
            ),
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
        }
        if self.voice_name:
            kwargs["speech_config"] = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.voice_name
                    )
                )
            )
        return types.LiveConnectConfig(**kwargs)

    def _handle_server_message(self, response):
        """Process a single Live API server event (all parts + transcripts + interrupts)."""
        if getattr(response, "go_away", None):
            self.status = "RECONNECTING"
            return "go_away"

        content = getattr(response, "server_content", None)
        if not content:
            return None

        if getattr(content, "interrupted", False) is True:
            self._clear_playback_audio()

        model_turn = getattr(content, "model_turn", None)
        if model_turn and getattr(model_turn, "parts", None):
            for part in model_turn.parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    self._enqueue_playback_audio(inline.data)

        in_tx = getattr(content, "input_transcription", None)
        if in_tx and getattr(in_tx, "text", None):
            self.user_transcript = (self.user_transcript + in_tx.text).strip()[-140:]

        out_tx = getattr(content, "output_transcription", None)
        if out_tx and getattr(out_tx, "text", None):
            self.model_transcript = (self.model_transcript + out_tx.text).strip()[-240:]

        if getattr(content, "turn_complete", False):
            # Keep last turn visible until next turn starts speaking
            pass

        return None

    async def _run_async_session(self):
        from google import genai
        from google.genai import types

        client = self._client or genai.Client(
            api_key=self.api_key,
            http_options={"api_version": "v1beta"},
        )
        config = self._build_live_config(types)
        loop = asyncio.get_running_loop()
        audio_in_queue = asyncio.Queue(maxsize=32)

        in_stream = None
        out_stream = None

        if self._enable_audio_io:
            import sounddevice as sd

            def _in_cb(indata, frames, time_info, status):
                if self._stop_event.is_set():
                    return
                samples = indata[:, 0].astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
                self.mic_level = 0.35 * min(1.0, rms * 12.0) + 0.65 * self.mic_level
                pcm_bytes = indata.tobytes()

                def _enqueue():
                    if not audio_in_queue.full():
                        audio_in_queue.put_nowait(pcm_bytes)

                loop.call_soon_threadsafe(_enqueue)

            def _out_cb(outdata, frames, time_info, status):
                pcm = self._read_playback_bytes(frames * 2)
                arr = np.frombuffer(pcm, dtype=np.int16).reshape(-1, 1)
                outdata[:] = arr

            in_stream = sd.InputStream(
                samplerate=self.INPUT_SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=1600,
                callback=_in_cb,
            )
            out_stream = sd.OutputStream(
                samplerate=self.OUTPUT_SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=1200,
                callback=_out_cb,
            )

        self.status = "CONNECTING"
        try:
            async with client.aio.live.connect(model=self.model, config=config) as session:
                self.status = "LIVE"
                self.last_error = None
                if in_stream is not None:
                    in_stream.start()
                if out_stream is not None:
                    out_stream.start()

                async def _send_audio():
                    while not self._stop_event.is_set():
                        try:
                            chunk = await asyncio.wait_for(audio_in_queue.get(), timeout=0.2)
                        except asyncio.TimeoutError:
                            continue
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=chunk,
                                mime_type=f"audio/pcm;rate={self.INPUT_SAMPLE_RATE}",
                            )
                        )

                async def _send_video():
                    interval = 1.0 / self.video_fps
                    while not self._stop_event.is_set():
                        frame = None
                        with self._frame_lock:
                            if self._latest_frame is not None:
                                frame = self._latest_frame
                                self._latest_frame = None
                        if frame is not None:
                            jpeg = self.encode_live_frame_jpeg(frame)
                            if jpeg:
                                await session.send_realtime_input(
                                    video=types.Blob(data=jpeg, mime_type="image/jpeg")
                                )
                        await asyncio.sleep(interval)

                async def _receive_loop():
                    # Wrap session.receive() in while True for continuous multi-turn Live streaming
                    while not self._stop_event.is_set():
                        turn_got_output = False
                        async for response in session.receive():
                            if self._stop_event.is_set():
                                return
                            sc = getattr(response, "server_content", None)
                            if sc and getattr(sc, "output_transcription", None) and not turn_got_output:
                                self.model_transcript = ""
                                turn_got_output = True
                            if sc and getattr(sc, "input_transcription", None) and turn_got_output:
                                self.user_transcript = ""
                                turn_got_output = False
                            signal = self._handle_server_message(response)
                            if signal == "go_away":
                                return

                tasks = [
                    asyncio.create_task(_send_audio()),
                    asyncio.create_task(_send_video()),
                    asyncio.create_task(_receive_loop()),
                ]
                try:
                    while not self._stop_event.is_set():
                        if any(t.done() for t in tasks):
                            break
                        await asyncio.sleep(0.1)
                finally:
                    for task in tasks:
                        task.cancel()
                    for task in tasks:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
        except Exception as err:
            self.last_error = f"{type(err).__name__}: {err}"
            self.status = "ERROR"
        finally:
            self._clear_playback_audio()
            self.mic_level = 0.0
            if in_stream is not None:
                with contextlib.suppress(Exception):
                    in_stream.stop()
                    in_stream.close()
            if out_stream is not None:
                with contextlib.suppress(Exception):
                    out_stream.stop()
                    out_stream.close()
            if self.status != "ERROR":
                self.status = "OFF"

    def _thread_main(self):
        asyncio.run(self._run_async_session())

    def start(self):
        """Start the Gemini 4 Live session in a background asyncio thread."""
        if not self.is_configured:
            self.last_error = "GEMINI_API_KEY not configured in .env"
            self.status = "NO KEY"
            return False

        if self.is_active:
            return True

        self._stop_event.clear()
        self.user_transcript = ""
        self.model_transcript = ""
        self.last_error = None
        self.status = "CONNECTING"
        self._thread = threading.Thread(
            target=self._thread_main,
            daemon=True,
            name="HoloVisionGeminiLive",
        )
        self._thread.start()
        return True

    def stop(self):
        """Gracefully close the Live session and audio streams."""
        self._stop_event.set()
        self._clear_playback_audio()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.mic_level = 0.0
        if self.status not in ("ERROR", "NO KEY"):
            self.status = "OFF"

    def get_ui_state(self):
        active = self.is_active or self.status in ("CONNECTING", "LIVE", "RECONNECTING")
        return {
            "visible": active or self.status == "ERROR",
            "busy": self.status in ("CONNECTING", "RECONNECTING"),
            "status": self.status,
            "provider": "GEMINI 4 LIVE",
            "question": self.user_transcript or "Streaming live mic & camera (press L to stop)...",
            "answer": (
                self.last_error
                if self.status == "ERROR" and self.last_error
                else (self.model_transcript or "Speak naturally — Gemini sees your live camera.")
            ),
            "remaining_ratio": 1.0,
            "mic_level": self.mic_level,
        }
