# 🚀 HoloVision AI
### Version: 0.18.0
**Developer:** Akash.p(skye)

---

# 📖 Project Overview

## What is HoloVision AI?

HoloVision AI is a futuristic computer vision project built using Python that allows users to interact with virtual objects using hand gestures.

The long-term vision is to create an AI-powered interface similar to science fiction systems where users can manipulate digital objects in the air, scan real-world items, and interact with floating user interfaces using only their hands.

This project is being built completely from scratch, milestone by milestone, while documenting every engineering decision.

---

# 🎯 Project Goals

### Primary Goals

- Real-time Hand Tracking
- Gesture Recognition
- Virtual Object Interaction
- AI Object Detection
- Interactive HUD
- Voice Commands
- AR-style Interface

### Long-Term Vision

Create a futuristic AI operating system that combines:

- Computer Vision
- Artificial Intelligence
- Gesture Recognition
- Voice Control
- Interactive Virtual Objects

---

# 🛠 Technologies

| Technology | Purpose |
|------------|----------|
| Python | Main Programming Language |
| OpenCV | Camera Processing |
| MediaPipe | Hand Tracking |
| NumPy | Mathematical Operations |
| YOLO | Real-Time Object Detection |
| `google-genai` SDK | Gemini 4 Interactions (`gemini-4-hydrogen`) & Live API (`gemini-4-live`) |

---

# 📂 Project Structure

```
HoloVision AI/
├── main.py
├── requirements.txt
├── src/
│   ├── ai/
│   │   ├── gemini_live.py
│   │   └── vision_assistant.py
│   ├── core/
│   │   ├── camera.py
│   │   └── engine.py
│   ├── hand_tracking/
│   │   └── hand_detector.py
│   ├── gestures/
│   │   ├── gesture_database.py
│   │   └── gesture_detector.py
│   ├── object_detection/
│   │   ├── object_detector.py
│   │   └── object_scanner.py
│   ├── ui/
│   │   ├── controls.py
│   │   ├── holo_effects.py
│   │   ├── hud.py
│   │   └── virtual_objects.py
│   ├── utils/
│   │   ├── fps.py
│   │   └── smoothing.py
│   └── voice/
│       ├── command_parser.py
│       ├── speaker.py
│       └── voice_controller.py
├── tests/
├── assets/
│   ├── images/
│   ├── models/
│   └── sounds/
├── doc/
│   └── PROJECT_DOCUMENTATION.md
└── README.md
```

---

# 🔄 System Workflow

```
Camera
    │
    ▼
OpenCV
    │
    ▼
MediaPipe
    │
    ▼
Hand Detection
    │
    ▼
21 Hand Landmarks
    │
    ▼
Gesture Recognition
    │
    ▼
Virtual Object Engine
    │
    ▼
HUD Interface
    │
    ▼
Future AI Features
```

---

# ✅ Milestones

---

# ✅ Milestone 1 — Project Setup

## Goal

Prepare the development environment for HoloVision AI.

## Completed

- Installed Python 3.12
- Created Virtual Environment
- Installed OpenCV
- Installed MediaPipe
- Installed NumPy

## Problems

- Python 3.14 compatibility issues.
- MediaPipe API mismatch.

## Solution

- Switched to Python 3.12.
- Installed MediaPipe 0.10.14.

## Lessons Learned

- Virtual environments isolate dependencies.
- Library versions matter.

---

# ✅ Milestone 2 — Hand Detection

## Goal

Detect human hands in real time.

## Theory

MediaPipe analyses every camera frame and predicts 21 landmarks for each detected hand.

## Input

Camera Frame

## Output

21 Hand Landmark Coordinates

## Files Modified

- main.py
- hand_detector.py

## Result

Real-time hand skeleton displayed on webcam.

---

# ✅ Milestone 3 — Finger Tracking

## Goal

Track individual fingertips.

## Theory

Each landmark has a unique ID.

Example:

0 = Wrist

4 = Thumb Tip

8 = Index Finger Tip

12 = Middle Finger Tip

16 = Ring Finger Tip

20 = Pinky Tip

## Result

Successfully tracked the index finger in real time.

---

# ✅ Milestone 4 — Pinch Detection

## Goal

Detect a pinch gesture.

## Theory

Measure the distance between:

Thumb Tip (4)

↓

Index Tip (8)

If distance < 40 pixels

↓

Pinch Detected

## Result

Real-time pinch gesture detection.

---

# ✅ Milestone 5 — Virtual Object Interaction

## Goal

Grab and move a virtual object.

## Logic

Pinch

AND

Finger near object

↓

Grab

↓

Move

↓

Release

## Result

Interactive draggable virtual ball.

---

# ✅ Milestone 6 — Virtual Object Engine

## Goal

Refactor the application using Object-Oriented Programming (OOP) so that virtual objects manage their own behaviour.

---

## Problem

The original implementation used separate variables:

- ball_x
- ball_y
- radius
- grabbed

This works for one object but becomes difficult to maintain when more objects are added.

---

## Solution

Created a reusable `VirtualObject` class.

The class stores:

- Position
- Radius
- Colour
- Grab State

The class also provides methods to:

- draw()
- move()
- isTouched()

---

## Engineering Concept

Object-Oriented Programming (OOP)

Instead of storing unrelated variables, all information about one virtual object is grouped into a single class.

This makes the project modular and scalable.

---

## Files Modified

- src/ui/virtual_objects.py
- main.py

---

## Result

The application behaves exactly the same from the user's perspective, but the internal architecture is now cleaner and ready for multiple interactive objects.

---

## Lessons Learned

- Classes group related data and behaviour.
- Objects can manage themselves.
- Refactoring improves maintainability without changing functionality.



# ✅ Milestone 7 — Multi-Object Engine

## Goal

Support multiple virtual objects using a single reusable system.

## Engineering Concept

Python Lists

Instead of storing each object in its own variable, all virtual objects are stored inside a list and processed using loops.

## New Concepts Learned

- Lists
- for loops
- Iterating over objects
- Reusable systems

## Result

Three independently draggable virtual objects were added without duplicating the interaction logic.


# ✅ Milestone 8 — HoloVision HUD

## Goal
Build a professional HUD (Heads-Up Display) to show real-time system information.

## Features Added
- HoloVision AI title
- Hand detection status
- Current gesture
- Object counter
- Live FPS

## Files
- Created: `src/ui/hud.py`
- Modified: `main.py`

## Concepts Learned
- HUD (Heads-Up Display)
- FPS Calculation
- Separation of Concerns
- Modular Programming

## Result
The application now displays a futuristic information panel while running, making HoloVision AI look more like a real interactive system.

## Status
✅ Completed

**Version:** `v0.8.0`

**Next Milestone:** Gesture Recognition System


# ✅ Milestone 9 — Core Engine Refactor

## Goal
Prepare HoloVision AI for future expansion by improving the project architecture.

## Features Added
- Core folder
- Camera module
- Engine module
- FPS utility module

## Concepts Learned
- Software Architecture
- Separation of Concerns
- Modular Programming

## Result
The project structure is now prepared for advanced AI features like object detection, voice commands, and a holographic interface.

## Status
✅ Completed

Version: v0.9.0

Next Milestone: AI Object Detection (YOLO)

# ✅ Milestone 10 — Basic Gesture Recognition

## Goal
Detect common hand gestures and display them on the HUD.

## Features Added
- Open Palm Detection
- Fist Detection
- Point Detection
- Peace Detection

## Files
- Created: `src/gestures/gesture_detector.py`
- Modified: `main.py`

## Concepts Learned
- Finger State Detection
- Gesture Recognition
- Boolean Logic

## Result
HoloVision can now recognize basic hand gestures and display them in real time.

## Status
✅ Completed

Version: v0.10.0

Next Milestone: Gesture Database


# ✅ Milestone 11 — Gesture Database

## Goal
Separate gesture definitions from gesture detection.

## Features Added
- Gesture Database
- Cleaner Detection Logic
- Easy Gesture Expansion

## Files
- Created: src/gestures/gesture_database.py
- Updated: src/gestures/gesture_detector.py

## Concepts Learned
- Dictionaries
- Data-Driven Design
- Modular Programming

## Result
New gestures can now be added by editing one database file instead of changing the detection algorithm.

## Status
✅ Completed

Version: v0.11.0

Next: Advanced Thumb Detection

# ✅ Milestone 12 — AI Object Detection

## Goal
Integrate YOLOv8 into HoloVision AI for real-time object recognition.

## Features Added
- YOLOv8 Object Detection
- Bounding Boxes
- Object Labels
- Confidence Scores

## Files
- Created: `src/object_detection/object_detector.py`
- Modified: `src/core/engine.py`, `main.py`

## Concepts Learned
- Deep Learning
- YOLOv8
- Object Detection
- Bounding Boxes

## Result
HoloVision AI can now detect and identify real-world objects in real time.

## Status
✅ Completed

Version: v0.12.0

---

# ✅ v0.12.1 — Bug Fixes, Core Engine Implementation & Tests

## Goal
Resolve interaction/detection bugs, complete the modular core architecture, and add automated test coverage.

## Improvements Completed
- Fixed multi-object stacking during pinch drag and stuck grabs when hands leave the frame.
- Wired full two-hand interaction (independent grabs, target pointing, and landmark drawing for all hands).
- Upgraded `GestureDetector` to be handedness- and rotation-agnostic (both left/right hands and sideways Thumbs Up).
- Compacted `HUD` and repositioned virtual objects to eliminate UI overlap.
- Implemented `Camera` (`src/core/camera.py`), `HoloVisionEngine` (`src/core/engine.py`), and smoothed `FPSCounter` (`src/utils/fps.py`).
- Consolidated `ObjectDetector` into `src/object_detection/object_detector.py`, cleaned up misnamed/empty scaffold files, and converted `requirements.txt` to UTF-8.
- Added automated unit tests in `tests/`.

## Status
✅ Completed

Version: v0.12.1

Next: Milestone 13 — Gesture + Real-World Object Interaction

---

# ✅ Milestone 13 — Gesture + Real-World Object Interaction (AI Scanner)

## Goal
Connect hand gestures with real-world YOLOv8 object detections to scan, lock onto, inspect, and capture physical objects in real time.

## Features Added
- Animated cyan holographic scan sweep (`0% -> 100%`) when pointing at a detected object (`~0.75s` dwell)
- Instant target lock-on with `Thumbs Up` gesture while pointing
- Continuous locked-object tracking across YOLO refresh intervals with brief occlusion grace period
- Floating HUD-safe Holographic Info Card displaying class name, confidence bar, pixel dimensions, screen area percentage, and center coordinates
- Clean cropped object snapshots saved to `screenshots/` via `Peace` gesture (or `c` key) with anti-spam cooldown and visual capture toast
- Target unlock via held `Fist` gesture (or `x` key)
- Automatic scanner pause while dragging virtual objects to prevent gesture conflicts

## Files
- Created: `src/object_detection/object_scanner.py`
- Created: `tests/test_scanner.py`
- Modified: `src/core/engine.py`, `src/ui/hud.py`, `README.md`

## Concepts Learned
- State Machines & Dwell Timers
- Object Tracking Across Detection Frames
- Non-Overlapping Dynamic UI Placement
- Clean Frame Buffering for Image Capture

## Result
Users can now scan and lock onto real-world objects with a holographic reticle, inspect live object metadata on a floating card, and snap clean cropped photos using hand gestures.

## Status
✅ Completed

Version: v0.13.0

Next: Milestone 14 — Interactive Floating UI (Virtual Buttons & Sliders)

---

# ✅ Milestone 14 — Interactive Floating UI (Virtual Buttons & Sliders)

## Goal
Add gesture-controlled floating buttons and sliders so users can control detection, visuals, and virtual objects directly in mid-air.

## Features Added
- `VirtualButton` supporting both instant **pinch-click** and hands-free **hover-dwell** (`0.45s`) with visual progress bar, press flash, and anti-spam cooldown
- `VirtualSlider` supporting live **pinch-drag** adjustment of YOLOv8 confidence (`15%–90%`) synced directly to `ObjectDetector`
- `FloatingControlPanel` positioned cleanly in the top-right bar (`YOLO: ON/OFF`, `HANDS: ON/OFF`, `+ OBJECT`, `RESET`, and `YOLO CONF` slider) with zero overlap against the HUD, virtual objects, and scanner info cards
- Fingertip cursor ring feedback when aiming at floating controls
- Mutual exclusion between virtual-object dragging, floating UI interaction, and object scanning so controls never conflict

## Files
- Created: `src/ui/controls.py`
- Created: `tests/test_controls.py`
- Modified: `src/core/engine.py`, `src/object_detection/object_scanner.py`, `README.md`

## Concepts Learned
- Air-UI Hit Testing & Dwell Interaction
- Pinch-Drag Value Mapping & Hysteresis
- Interaction Priority & Conflict Prevention
- Non-Overlapping Multi-Panel Layout

## Result
Phase 2 of the HoloVision AI roadmap is complete: users can toggle YOLO/hand landmarks, spawn or reset virtual objects, and tune YOLO confidence live in mid-air.

## Status
✅ Completed

Version: v0.14.0

Next: Milestone 15 — Sci-Fi Holographic Visuals & Smooth Tracking

---

# ✅ Milestone 15 — Sci-Fi Holographic Visuals & Smooth Tracking

## Goal
Eliminate raw landmark jitter and upgrade HoloVision AI's interface to a cohesive, responsive sci-fi holographic experience.

## Features Added
- `LandmarkSmoother` (`src/utils/smoothing.py`): velocity-adaptive exponential filter that dampens small webcam jitter while ramping smoothly to zero lag on fast gestures, with cross-frame multi-hand identity matching
- `holo_effects.py` (`src/ui/holo_effects.py`): pulsing cyan fingertip targeting cursors, live pinch-proximity energy arcs & thumb-index tether, viewport corner brackets, and active status indicator
- Upgraded `VirtualObject` (`src/ui/virtual_objects.py`): fast ROI-blended glowing holographic orbs with specular highlight, grabbed double halo, fading motion trails, and smooth post-release inertia glide + edge bounce physics
- Upgraded neon `HUD` (`src/ui/hud.py`): dark-navy translucent glass panel with electric cyan corner accents, live color-coded FPS performance bar, and holographic per-finger status pills
- Live `h` keyboard shortcut to toggle Holo FX mode on/off

## Files
- Created: `src/utils/smoothing.py`
- Created: `src/ui/holo_effects.py`
- Created: `tests/test_holo_and_smoothing.py`
- Modified: `src/ui/virtual_objects.py`, `src/ui/hud.py`, `src/core/engine.py`, `README.md`

## Concepts Learned
- Velocity-Adaptive Signal Filtering (Jitter vs. Lag Tradeoff)
- Multi-Object Track Matching
- Lightweight ROI Alpha Blending for Real-Time Glow
- 2D Friction Inertia & Wall Bounce Physics

## Result
HoloVision AI now feels rock-steady under real webcams and renders a cohesive sci-fi holographic dashboard, glowing orbs with trails/inertia, and live fingertip pinch rings.

## Status
✅ Completed

Version: v0.15.0

Next: Milestone 16 — Voice Commands / AI Object Assistant

---

# ✅ Milestone 16 — Voice Commands & Spoken Feedback

## Goal
Enable hands-free voice control and spoken responses in real time without blocking the webcam processing loop.

## Features Added
- `command_parser.py` (`src/voice/command_parser.py`): natural-language command matcher with optional wake-word stripping (`"Hey HoloVision..."`), synonym support, and numeric confidence parsing (`"set confidence 70%"`)
- `speaker.py` (`src/voice/speaker.py`): non-blocking background TTS worker using offline Windows SAPI (`pyttsx3`) with mute/unmute support
- `voice_controller.py` (`src/voice/voice_controller.py`): daemon `sounddevice` microphone stream with energy-based Voice Activity Detection (VAD), 300ms pre-roll buffering, real-time RMS audio level metering, and background `SpeechRecognition` transcription
- Live Voice Telemetry pill below the HUD dock showing mic state (`LISTENING`, `HEARING`, `THINKING`, `MUTED`), a 6-bar real-time audio meter, and the most recent heard transcript
- Full voice control over scanner lock/unlock, object identification (`"what is this"`), clean snapshots, orb spawning/reset, YOLO & skeleton toggles, confidence adjustment, system status reports, and clean shutdown
- Smart Scene & Scanner voice pack (`v0.16.1`): `"find <object>"` / `"lock <object>"` with natural COCO synonym matching (`phone -> cell phone`, `people -> person`, etc.), `"count objects"` / `"how many <object>"`, `"full screenshot"` (saves full holographic UI view), spoken local `"time"` & `"date"`, and a centered holographic `"help"` command cheat sheet card (also toggled via `?`)
- Live keyboard shortcuts: `v` (toggle voice mic), `m` (mute/unmute spoken feedback), `?` (toggle voice help card), plus `g` (toggle bottom Quick-Guide bar)

## Files
- Created: `src/voice/command_parser.py`, `src/voice/speaker.py`, `src/voice/voice_controller.py`
- Created: `tests/test_voice.py`
- Modified: `src/core/engine.py`, `src/ui/hud.py`, `src/ui/holo_effects.py`, `src/object_detection/object_scanner.py`, `requirements.txt`, `README.md`

## Concepts Learned
- Multi-Threaded Audio Streaming & Producer-Consumer Queues
- Energy-Based Voice Activity Detection (VAD) & Pre-Roll Buffering
- Non-Blocking Background Text-to-Speech (TTS)
- Natural-Language Intent & Parameter Parsing

## Result
Users can now control HoloVision AI completely hands-free with natural voice commands and hear spoken answers about detected real-world objects while maintaining smooth real-time video FPS.

## Status
✅ Completed

Version: v0.16.0

Next: Milestone 17 — Gesture Shortcuts / Face & Gaze Tracking / AI Vision Assistant

---

# ✅ Milestone 17 — Multimodal AI Vision Assistant

## Goal
Allow users to ask open-ended visual questions about anything in front of the camera and receive spoken answers plus a floating holographic Q&A card without dropping video FPS.

## Features Added
- `VisionAssistant` (`src/ai/vision_assistant.py`): non-blocking background multimodal vision worker supporting **Google Gemini Vision** (`GEMINI_API_KEY`), **OpenAI Vision** (`OPENAI_API_KEY`), and an automatic **Local YOLO fallback** when no key is configured
- Built-in `.env` loader + `.env.example` template (with `.env` safely git-ignored)
- Fast JPEG resizing/base64 encoding + context-aware prompts incorporating any scanner-locked object
- New voice triggers (`"ask <question>"`, `"analyze scene"`, `"read this"`, `"close assistant"`) and `a` keyboard shortcut
- Bottom-right holographic `AI VISION` Q&A card (`draw_ai_response_card`) with provider badge, spinning loader ring while analyzing, clean word-wrapped answers, countdown bar, and automatic spoken TTS readout

## Files
- Created: `src/ai/vision_assistant.py`, `.env.example`, `tests/test_vision_assistant.py`
- Modified: `src/core/engine.py`, `src/ui/holo_effects.py`, `src/voice/command_parser.py`, `README.md`

## Concepts Learned
- Asynchronous REST Multimodal Vision Inference
- Context-Aware Prompting from Live Detection State
- Graceful Offline Fallbacks & Secret Isolation (`.env`)
- Dynamic Word-Wrapped HUD Card Rendering

## Result
Phase 3 of the HoloVision AI roadmap is now 100% complete: users can ask open-ended questions about their live camera view by voice or hotkey and receive real-time spoken & visual holographic answers.

## Status
✅ Completed

Version: v0.17.0

Next: Milestone 18 — Gesture Shortcuts / Face & Eye-Gaze Tracking -> HoloVision v1.0

---

# ✅ Milestone 18 — Official `google-genai` SDK & Gemini 4 Live Streaming

## Goal
Upgrade AI Vision Q&A to the official `google-genai` Interactions API (`gemini-4-hydrogen`) and add real-time bidirectional **Gemini 4 Live** (`gemini-4-live`) voice + webcam video streaming.

## Features Added
- Upgraded `VisionAssistant` (`src/ai/vision_assistant.py`) to use `from google import genai` and `client.interactions.create(model="gemini-4-hydrogen", ...)` with automatic server-side multi-turn memory via `previous_interaction_id`
- Built `GeminiLiveSession` (`src/ai/gemini_live.py`) using `genai.Client(http_options={"api_version": "v1beta"})` and `client.aio.live.connect(model="gemini-4-live", ...)` in a dedicated background `asyncio` thread:
  - Streams 16kHz 16-bit LE mono PCM microphone audio via `send_realtime_input(audio=...)`
  - Streams live webcam JPEG frames (~1 FPS) via `send_realtime_input(video=...)`
  - Plays 24kHz native Gemini audio output via `sounddevice.OutputStream` with instant buffer flush on `interrupted=True`
  - Displays live input/output transcriptions on the holographic HUD card and handles `GoAway` signals cleanly
- Seamless microphone handoff between local `VoiceController` and `GeminiLiveSession` via `l` hotkey or `"live mode on/off"` voice commands
- Updated `.env.example` (`GEMINI_MODEL=gemini-4-hydrogen`, `GEMINI_LIVE_MODEL=gemini-4-live`, optional `GEMINI_LIVE_VOICE`) and synced `requirements.txt` with `google-genai`

## Files
- Created: `src/ai/gemini_live.py`
- Modified: `src/ai/vision_assistant.py`, `src/core/engine.py`, `src/ui/holo_effects.py`, `src/voice/command_parser.py`, `tests/test_vision_assistant.py`, `.env.example`, `requirements.txt`, `README.md`

## Concepts Learned
- Official `google-genai` Interactions API & Stateful Multi-Turn IDs
- Bidirectional Asyncio WebSocket Audio/Video Streaming (`v1beta` Live API)
- Full-Duplex PCM Audio I/O & Interruption Handling (Barge-In)
- Clean Resource Handoff Between Concurrent Audio Pipelines

## Result
HoloVision AI now supports both stateful Gemini 4 multimodal Q&A (`gemini-4-hydrogen`) and full-duplex real-time Gemini 4 Live voice + camera streaming (`gemini-4-live`).

## Status
✅ Completed

Version: v0.18.0

Next: Milestone 19 — Gesture Shortcuts / Face & Gaze Tracking -> HoloVision v1.0

# 📚 Engineering Concepts Learned

✔ Virtual Environments

✔ Python Packages

✔ OpenCV

✔ MediaPipe

✔ Camera Processing

✔ Image Frames

✔ Landmark Detection

✔ Euclidean Distance

✔ Gesture Recognition

✔ Object Interaction

---

# 🧩 Challenges Solved

- Python Compatibility
- MediaPipe Compatibility
- Webcam Setup
- Landmark Tracking
- Pinch Recognition
- Object Dragging

---

# 🚀 Roadmap

## Phase 1 (Completed)

- [x] Hand Detection
- [x] Finger Tracking
- [x] Pinch Detection
- [x] Virtual Object Interaction

---

## Phase 2 (Completed)

- [x] HUD Interface
- [x] Multiple Objects
- [x] Buttons
- [x] Sliders

---

## Phase 3 (Completed)

- [x] YOLO Object Detection
- [x] AI Scanner
- [x] Object Information
- [x] AI Assistant

---

## Phase 4 (In Progress)

- [x] Voice Commands
- [ ] Face Recognition
- [ ] Eye Tracking
- [ ] Gesture Shortcuts

---

## Phase 5 (In Progress)

- [x] Holographic Interface
- [x] AI Dashboard
- [x] AR-style UI
- [ ] HoloVision v1.0

---

# 📈 Current Progress

```
███████████████████░ 95%
```

Version: **0.18.0**

---

# 📝 Development Notes

Every completed milestone is documented before moving to the next one.

The objective is not only to build HoloVision AI, but also to understand and explain every engineering decision behind it.

This document serves as both technical documentation and a development journal, making the project easier to maintain, demonstrate, and present.