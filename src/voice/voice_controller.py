from collections import deque
import queue
import threading
import time

import numpy as np

from src.voice.command_parser import parse_voice_command


class VoiceController:
    """Non-blocking microphone listener with voice-activity detection (VAD),
    live audio level metering, and background speech-to-text command parsing.
    """

    def __init__(
        self,
        enabled=True,
        sample_rate=16000,
        block_duration=0.1,
        energy_threshold=0.018,
        silence_duration=0.65,
        max_utterance_seconds=4.0,
        transcribe_func=None,
        time_func=None,
    ):
        self.enabled = bool(enabled)
        self.sample_rate = int(sample_rate)
        self.block_duration = float(block_duration)
        self.block_size = max(160, int(self.sample_rate * self.block_duration))
        self.energy_threshold = float(energy_threshold)
        self.silence_duration = float(silence_duration)
        self.max_utterance_seconds = float(max_utterance_seconds)
        self._transcribe_func = transcribe_func
        self._time = time_func or time.perf_counter

        self._command_queue = queue.Queue()
        self._audio_queue = queue.Queue(maxsize=40)
        self._stop_event = threading.Event()
        self._stream = None
        self._worker_thread = None

        self.available = False
        self.status = "STANDBY"
        self.mic_level = 0.0
        self.last_transcript = ""
        self.last_transcript_time = -1e9
        self.last_error = None

    def _default_transcribe(self, pcm_bytes):
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        audio_data = sr.AudioData(pcm_bytes, self.sample_rate, 2)
        try:
            return recognizer.recognize_google(audio_data)
        except sr.UnknownValueError:
            return ""
        except Exception as err:
            self.last_error = str(err)
            return ""

    def _audio_callback(self, indata, frames, time_info, status):
        if not self.enabled or self._stop_event.is_set():
            self.mic_level = 0.0
            return

        samples = indata[:, 0].astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        # Smooth visual audio meter in [0.0, 1.0]
        target_level = min(1.0, rms * 12.0)
        self.mic_level = 0.35 * target_level + 0.65 * self.mic_level

        try:
            self._audio_queue.put_nowait((indata.copy(), rms))
        except queue.Full:
            pass

    def _worker_loop(self):
        pre_roll = deque(maxlen=max(1, int(round(0.3 / self.block_duration))))
        speech_chunks = []
        recording = False
        silent_time = 0.0
        recorded_time = 0.0
        calib_samples = []
        calibrated = False
        active_threshold = self.energy_threshold

        while not self._stop_event.is_set():
            if not self.enabled:
                self.status = "MUTED"
                self.mic_level = 0.0
                recording = False
                speech_chunks.clear()
                time.sleep(0.1)
                continue

            if not recording:
                self.status = "LISTENING"

            try:
                chunk, rms = self._audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            # Brief ambient noise calibration (ignore first 200ms mic-open pop, sample next 400ms)
            if not calibrated:
                calib_samples.append(rms)
                if len(calib_samples) >= 6:
                    ambient = float(np.median(calib_samples[2:]))
                    active_threshold = min(0.12, max(self.energy_threshold, ambient * 2.4))
                    calibrated = True
                continue

            if not recording:
                pre_roll.append(chunk)
                if rms >= active_threshold:
                    recording = True
                    self.status = "HEARING"
                    speech_chunks = list(pre_roll)
                    silent_time = 0.0
                    recorded_time = len(speech_chunks) * self.block_duration
            else:
                speech_chunks.append(chunk)
                recorded_time += self.block_duration
                if rms < active_threshold * 0.75:
                    silent_time += self.block_duration
                else:
                    silent_time = 0.0

                if silent_time >= self.silence_duration or recorded_time >= self.max_utterance_seconds:
                    pcm_bytes = np.concatenate(speech_chunks, axis=0).tobytes()
                    speech_chunks.clear()
                    pre_roll.clear()
                    recording = False

                    self.status = "THINKING"
                    self.process_audio_bytes(pcm_bytes)
                    self.status = "LISTENING" if self.enabled else "MUTED"

    def process_audio_bytes(self, pcm_bytes):
        """Transcribe raw 16-bit mono PCM bytes and enqueue any recognized command."""
        transcriber = self._transcribe_func or self._default_transcribe
        text = transcriber(pcm_bytes) or ""
        return self.submit_transcript(text)

    def submit_transcript(self, text):
        """Parse a text transcript directly and enqueue its command if valid."""
        cleaned = str(text).strip()
        if not cleaned:
            return None

        self.last_transcript = cleaned
        self.last_transcript_time = self._time()

        cmd = parse_voice_command(cleaned)
        if cmd is not None:
            self._command_queue.put(cmd)
        return cmd

    def start(self):
        """Start the microphone capture stream and background VAD/STT worker."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return self.available

        self._stop_event.clear()
        try:
            import sounddevice as sd

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.block_size,
                callback=self._audio_callback,
            )
            self._stream.start()
            self.available = True
            self.status = "LISTENING" if self.enabled else "MUTED"
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="HoloVisionVoice",
            )
            self._worker_thread.start()
            return True
        except Exception as err:
            self.available = False
            self.last_error = str(err)
            self.status = "MIC N/A"
            self.mic_level = 0.0
            return False

    def stop(self):
        """Cleanly stop the microphone stream and background thread."""
        self._stop_event.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
        self._worker_thread = None
        self.mic_level = 0.0
        if self.available:
            self.status = "OFF"

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        if not self.enabled:
            self.mic_level = 0.0
            if self.available:
                self.status = "MUTED"
        elif self.available:
            self.status = "LISTENING"

    def toggle_enabled(self):
        self.set_enabled(not self.enabled)
        return self.enabled

    def poll_commands(self):
        """Drain and return all pending parsed voice commands without blocking."""
        commands = []
        while True:
            try:
                commands.append(self._command_queue.get_nowait())
            except queue.Empty:
                break
        return commands

    def get_ui_state(self):
        now = self._time()
        recent_transcript = (
            self.last_transcript
            if self.last_transcript and (now - self.last_transcript_time) <= 3.5
            else ""
        )
        return {
            "enabled": self.enabled,
            "available": self.available,
            "status": self.status,
            "mic_level": self.mic_level,
            "transcript": recent_transcript,
        }
