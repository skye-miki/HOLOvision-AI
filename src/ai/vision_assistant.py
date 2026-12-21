import base64
from collections import Counter
import os
from pathlib import Path
import queue
import threading
import time

import cv2
import requests


def load_env_file(env_path=".env"):
    """Read key=value pairs from a local .env file without requiring extra packages."""
    values = {}
    path = Path(env_path)
    if not path.is_file():
        return values

    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    except OSError:
        pass
    return values


class VisionAssistant:
    """Non-blocking multimodal AI Vision Assistant using the official google-genai
    Interactions API (gemini-4-hydrogen), OpenAI Vision fallback, and Local YOLO
    fallback when no API key is configured.
    """

    DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
    DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        gemini_api_key=None,
        openai_api_key=None,
        gemini_model=None,
        openai_model=None,
        env_path=".env",
        timeout=15.0,
        card_duration=10.0,
        gemini_client=None,
        request_func=None,
        time_func=None,
    ):
        env_file = load_env_file(env_path)

        def _get(name, default=""):
            return os.environ.get(name) or env_file.get(name) or default

        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else _get("GEMINI_API_KEY")
        ).strip()
        self.openai_api_key = (
            openai_api_key if openai_api_key is not None else _get("OPENAI_API_KEY")
        ).strip()
        raw_gemini_model = gemini_model or _get("GEMINI_MODEL", self.DEFAULT_GEMINI_MODEL)
        if str(raw_gemini_model).startswith(("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")):
            raw_gemini_model = self.DEFAULT_GEMINI_MODEL
        self.gemini_model = raw_gemini_model
        self.openai_model = openai_model or _get("OPENAI_MODEL", self.DEFAULT_OPENAI_MODEL)
        self.timeout = float(timeout)
        self.card_duration = float(card_duration)
        self._gemini_client = gemini_client
        self._request_func = request_func or requests.post
        self._time = time_func or time.perf_counter

        self._response_queue = queue.Queue()
        self._lock = threading.Lock()
        self._busy = False
        self._last_interaction_id = None

        self.status = "IDLE"
        self.active_question = ""
        self.last_question = ""
        self.last_answer = ""
        self.last_provider = self.provider_name
        self._card_until = 0.0

    @property
    def provider_name(self):
        if self._gemini_client is not None or self.gemini_api_key:
            return "GEMINI"
        if self.openai_api_key:
            return "OPENAI"
        return "LOCAL"

    @property
    def is_busy(self):
        with self._lock:
            return self._busy

    def reset_conversation(self):
        """Clear server-side Interactions API conversation chain."""
        self._last_interaction_id = None

    def _get_gemini_client(self):
        if self._gemini_client is None:
            from google import genai

            self._gemini_client = genai.Client(api_key=self.gemini_api_key)
        return self._gemini_client

    @staticmethod
    def encode_frame_jpeg_b64(frame, max_width=768, quality=80):
        """Resize frame cleanly and encode to base64 JPEG for fast API upload."""
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(frame, (max_width, max(1, int(h * scale))))

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for vision assistant.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _build_prompt(question, locked_detection=None, detections=None):
        context_parts = []
        if locked_detection is not None:
            pct = int(round(locked_detection["confidence"] * 100))
            context_parts.append(
                f"The user has locked onto a '{locked_detection['name']}' ({pct}% confidence)."
            )
        elif detections:
            names = ", ".join(sorted({d["name"] for d in detections}))
            context_parts.append(f"Visible detected objects include: {names}.")

        context = (" " + " ".join(context_parts)) if context_parts else ""
        return (
            "You are HoloVision AI, a concise real-time spatial vision assistant."
            f"{context} Answer the user's question directly in 1 to 2 short sentences "
            "suitable for a compact HUD card and spoken feedback.\n"
            f"User question: {question}"
        )

    def _query_gemini(self, prompt, image_b64):
        """Call Gemini via the official google-genai Interactions API."""
        client = self._get_gemini_client()
        kwargs = {
            "model": self.gemini_model,
            "input": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "data": image_b64,
                    "mime_type": "image/jpeg",
                },
            ],
        }
        if self._last_interaction_id:
            kwargs["previous_interaction_id"] = self._last_interaction_id

        interaction = client.interactions.create(**kwargs)
        interaction_id = getattr(interaction, "id", None)
        if interaction_id:
            self._last_interaction_id = interaction_id

        text = (getattr(interaction, "output_text", None) or "").strip()
        return text or "I could not generate a visual answer right now."

    def _query_openai(self, prompt, image_b64):
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.openai_api_key}",
        }
        payload = {
            "model": self.openai_model,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                    ],
                }
            ],
        }
        resp = self._request_func(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return "I could not generate a visual answer right now."
        text = str(choices[0].get("message", {}).get("content", "")).strip()
        return text or "I could not generate a visual answer right now."

    @staticmethod
    def _query_local_fallback(question, locked_detection=None, detections=None):
        if locked_detection is not None:
            name = locked_detection["name"]
            pct = int(round(locked_detection["confidence"] * 100))
            x1, y1, x2, y2 = locked_detection["box"]
            return (
                f"Local vision sees a locked {name} ({pct}% conf, {x2 - x1}x{y2 - y1}px). "
                "Add GEMINI_API_KEY or OPENAI_API_KEY in .env for full AI Q&A."
            )

        if detections:
            counts = Counter(d["name"] for d in detections)
            items = ", ".join(
                f"{n} {name}" if n == 1 else f"{n} {name}s"
                for name, n in counts.most_common(4)
            )
            return (
                f"Local vision detects {items}. "
                "Add GEMINI_API_KEY or OPENAI_API_KEY in .env for full AI Q&A."
            )

        return (
            "No YOLO objects in view right now. "
            "Add GEMINI_API_KEY or OPENAI_API_KEY in .env for full AI Vision Q&A."
        )

    def ask_sync(self, question, frame, locked_detection=None, detections=None):
        """Synchronously analyze a frame and return a structured result dict."""
        question = str(question or "Describe what you see.").strip()
        provider = self.provider_name
        prompt = self._build_prompt(question, locked_detection, detections)

        try:
            if provider == "GEMINI":
                image_b64 = self.encode_frame_jpeg_b64(frame)
                answer = self._query_gemini(prompt, image_b64)
            elif provider == "OPENAI":
                image_b64 = self.encode_frame_jpeg_b64(frame)
                answer = self._query_openai(prompt, image_b64)
            else:
                answer = self._query_local_fallback(question, locked_detection, detections)
        except Exception as err:
            answer = f"AI Vision error ({provider}): {type(err).__name__}. Check network or API key."

        return {
            "question": question,
            "answer": " ".join(answer.split()),
            "provider": provider,
            "timestamp": self._time(),
        }

    def ask(self, question, frame, locked_detection=None, detections=None):
        """Launch a non-blocking background vision analysis request.

        Returns False if another request is already in flight.
        """
        if frame is None:
            return False

        with self._lock:
            if self._busy:
                return False
            self._busy = True

        self.status = "ANALYZING"
        self.active_question = str(question or "Describe what you see.").strip()
        self._card_until = self._time() + self.card_duration

        frame_copy = frame.copy()
        locked_copy = dict(locked_detection) if locked_detection is not None else None
        dets_copy = [dict(d) for d in (detections or [])]

        def _worker():
            try:
                result = self.ask_sync(
                    self.active_question,
                    frame_copy,
                    locked_detection=locked_copy,
                    detections=dets_copy,
                )
                self._response_queue.put(result)
            finally:
                with self._lock:
                    self._busy = False

        thread = threading.Thread(target=_worker, daemon=True, name="HoloVisionAI")
        thread.start()
        return True

    def poll_responses(self):
        """Drain completed AI responses and update card state without blocking."""
        results = []
        while True:
            try:
                res = self._response_queue.get_nowait()
            except queue.Empty:
                break

            self.last_question = res["question"]
            self.last_answer = res["answer"]
            self.last_provider = res["provider"]
            self.status = "READY"
            self._card_until = self._time() + self.card_duration
            results.append(res)

        if not self.is_busy and self._time() >= self._card_until:
            self.status = "IDLE"

        return results

    def dismiss(self):
        """Hide the active AI response card."""
        self._card_until = 0.0
        if not self.is_busy:
            self.status = "IDLE"

    def get_ui_state(self):
        now = self._time()
        busy = self.is_busy
        visible = busy or (bool(self.last_answer) and now < self._card_until)
        remaining = max(0.0, self._card_until - now) if visible and not busy else 0.0
        return {
            "visible": visible,
            "busy": busy,
            "status": "ANALYZING" if busy else ("READY" if visible else "IDLE"),
            "provider": self.last_provider if not busy else self.provider_name,
            "question": self.active_question if busy else self.last_question,
            "answer": "" if busy else self.last_answer,
            "remaining_ratio": min(1.0, remaining / max(0.1, self.card_duration)) if not busy else 1.0,
        }
