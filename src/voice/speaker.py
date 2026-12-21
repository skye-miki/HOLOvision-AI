import queue
import threading


class VoiceSpeaker:
    """Non-blocking background text-to-speech speaker using offline Windows SAPI (pyttsx3)."""

    def __init__(self, enabled=True, rate=178, volume=0.9, say_func=None):
        self.enabled = bool(enabled)
        self.muted = not self.enabled
        self.rate = int(rate)
        self.volume = float(volume)
        self._say_func = say_func

        self._queue = queue.Queue(maxsize=4)
        self._stop_event = threading.Event()
        self._thread = None
        self.last_spoken = None

        if self._say_func is None:
            self._start_worker()

    def _start_worker(self):
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="HoloVisionTTS")
        self._thread.start()

    def _worker_loop(self):
        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
        except Exception:
            engine = None

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if text is None:
                break

            if engine is not None and not self.muted:
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception:
                    pass

        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

    def speak(self, text):
        """Queue a short spoken response without blocking the video loop."""
        if not text or self.muted:
            return False

        self.last_spoken = str(text)

        if self._say_func is not None:
            self._say_func(self.last_spoken)
            return True

        # Keep latency crisp: if queue is full, drop oldest stale message
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        try:
            self._queue.put_nowait(self.last_spoken)
            return True
        except queue.Full:
            return False

    def mute(self):
        self.muted = True

    def unmute(self):
        self.muted = False

    def close(self):
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
