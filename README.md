# HoloVision AI

A real-time computer vision system combining **two-hand tracking**, **gesture recognition**, **pinch-draggable virtual objects**, **YOLOv8 object detection**, and an **interactive HUD**.

## Features

- Real-time 21-landmark hand detection & two-hand tracking (MediaPipe)
- Handedness- and rotation-agnostic gesture recognition (`Open Palm`, `Fist`, `Point`, `Peace`, `Thumbs Up`)
- Independent multi-hand pinch-to-grab virtual objects with boundary clamping
- Real-time YOLOv8 object detection with holographic AI Scanner (lock-on reticle, floating object info card, and gesture-triggered cropped snapshots)
- Interactive air UI: pinch- or hover-clickable floating buttons (`YOLO`, `HANDS`, `+ OBJECT`, `RESET`) and a live pinch-draggable YOLO confidence slider
- Velocity-adaptive hand landmark smoothing (eliminates jitter while keeping fast drags lag-free)
- Multimodal AI Vision Assistant (`"ask <question>"`, `"analyze scene"`, `"read this"`, or press `a`) using the official **`google-genai` SDK** (`gemini-4-hydrogen` Interactions API with multi-turn memory, OpenAI fallback, and automatic Local YOLO fallback when no API key is set)
- Real-time **Gemini 4 Live** (`gemini-4-live` over `v1beta` WebSockets) bidirectional voice + live webcam video streaming (press `l` or say `"live mode on"`) with 16kHz mic streaming, 24kHz native audio playback, interruption handling, and live captions on the holographic HUD
- Non-blocking hands-free Voice Commands & offline spoken TTS feedback (`"find phone"`, `"count objects"`, `"how many cups"`, `"full screenshot"`, `"what is this"`, `"take a photo"`, `"spawn orb"`, `"set confidence 70"`, `"what time is it"`, `"help"`, `"status"`, `"shut down"`) with a live HUD audio level visualizer and floating Voice Help card
- Holographic HD widescreen interface (`1280×720` capture): compact chamfered telemetry dock with spinning ring emblem, visual 5-finger bar matrix, rotating targeting reticles, cyan holographic hand skeleton, glowing virtual orbs with motion trails & inertia physics, and a bottom Quick-Guide bar
- Smoothed real-time FPS counter and unified semi-transparent HUD
- Modular architecture (`Camera`, `HoloVisionEngine`, `FPSCounter`) with automated unit tests

## Tech Stack

- **Python** 3.12
- **OpenCV** (`opencv-python`)
- **MediaPipe** (`0.10.21`)
- **Ultralytics YOLOv8** (`ultralytics` + `torch`)
- **Gemini SDK & AI APIs:** Official `google-genai` (`gemini-4-hydrogen` Interactions API + `gemini-4-live` Live API over `v1beta`), optional OpenAI fallback via `.env`
- **Speech & Audio:** `sounddevice`, `SpeechRecognition`, `pyttsx3`
- **NumPy**

## Project Structure

```text
HoloVision AI/
├── main.py
├── requirements.txt
├── .env.example               # Optional Gemini/OpenAI API key template (copy to .env)
├── yolov8n.pt                 # Auto-downloaded by Ultralytics if missing
├── src/
│   ├── ai/
│   │   ├── gemini_live.py      # Real-time Gemini 4 Live bidirectional audio+video stream
│   │   └── vision_assistant.py # Official google-genai Interactions API + OpenAI/Local Q&A
│   ├── core/
│   │   ├── camera.py          # Webcam capture & cleanup wrapper
│   │   └── engine.py          # Main HoloVisionEngine pipeline
│   ├── hand_tracking/
│   │   └── hand_detector.py   # MediaPipe hand landmark detector
│   ├── gestures/
│   │   ├── gesture_database.py
│   │   └── gesture_detector.py
│   ├── object_detection/
│   │   ├── object_detector.py # YOLOv8 detector wrapper
│   │   └── object_scanner.py  # Holographic scanner, lock-on info card & snapshots
│   ├── ui/
│   │   ├── controls.py        # Air buttons, confidence slider & floating toolbar
│   │   ├── holo_effects.py    # Fingertip targeting cursors, pinch arcs & viewport HUD
│   │   ├── hud.py             # Neon holographic Heads-Up Display
│   │   └── virtual_objects.py # Glowing virtual orbs with trails, physics & targeting
│   ├── utils/
│   │   ├── fps.py             # Smoothed FPS counter
│   │   └── smoothing.py       # Velocity-adaptive multi-hand landmark smoother
│   └── voice/
│       ├── command_parser.py  # Natural-language voice command parser
│       ├── speaker.py         # Non-blocking offline TTS speaker
│       └── voice_controller.py # Background sounddevice VAD + STT listener
├── tests/
├── assets/
└── doc/
    └── PROJECT_DOCUMENTATION.md
```

## Installation & Running (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/skye-miki/HOLOvision-AI.git
cd HOLOvision-AI

# 2. Create and activate a Python 3.12 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. (Optional) Enable full AI Vision Q&A by copying .env.example to .env and adding a Gemini or OpenAI API key
Copy-Item .env.example .env

# 5. Run HoloVision AI (yolov8n.pt downloads automatically on first run if absent)
python main.py
```

### Controls

- **Show 1 or 2 hands:** Tracks landmarks and updates the HUD gesture & finger states.
- **Pinch (thumb + index) over a virtual circle:** Grab and drag it (each hand can grab its own object).
- **Point index finger at a YOLO object (hold ~0.75s) or show `Thumbs Up`:** Scans and locks onto the object with a holographic reticle and floating info card.
- **Show `Peace` gesture (or press `c`):** Saves a clean cropped snapshot of the locked/targeted object to `screenshots/`.
- **Hold `Fist` gesture (or press `x`):** Unlocks the current target.
- **Top-right Floating Controls:** Hover (`~0.45s` dwell) or pinch over `YOLO: ON/OFF`, `HANDS: ON/OFF`, `+ OBJECT`, or `RESET`; pinch and slide `YOLO CONF` (`15%–90%`) to adjust detection confidence live.
- **AI Vision Assistant:** Say `"ask <any question>"` (e.g. `"ask what is on my desk"`), `"analyze scene"`, `"read this"`, or press `a` to query `gemini-4-hydrogen` (multi-turn context preserved; say `"close assistant"` to dismiss).
- **Gemini 4 Live Mode:** Press `l` or say `"live mode on"` to stream live webcam video + bidirectional audio directly to `gemini-4-live` (press `l` again to stop and seamlessly restore local voice commands).
- **Voice Commands:** Speak commands hands-free (optionally prefixed with `"HoloVision"`): `"find <object>"` (e.g. `"find phone"`, `"lock bottle"`), `"count objects"` / `"how many <object>"`, `"what is this"`, `"take a photo"`, `"full screenshot"`, `"unlock"`, `"spawn orb"`, `"reset"`, `"yolo on/off"`, `"hands on/off"`, `"set confidence 70"`, `"what time is it"`, `"what is the date"`, `"help"` / `"hide help"`, `"status"`, `"mute/unmute"`, or `"shut down"`.
- **Press `?`:** Toggle the floating Voice Command Cheat Sheet card.
- **Press `v`:** Toggle voice microphone listening on/off.
- **Press `m`:** Mute/unmute spoken TTS feedback.
- **Press `g`:** Toggle the bottom Quick-Guide bar on/off live.
- **Press `h`:** Toggle holographic visual effects (`Holo FX`) on/off live.
- **Press `q` or `Esc`** (or close the window): Exit cleanly.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Status

Active development — see [doc/PROJECT_DOCUMENTATION.md](doc/PROJECT_DOCUMENTATION.md) for the milestone journal and roadmap.
