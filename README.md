# HoloVision AI

A real-time computer vision system combining **two-hand tracking**, **gesture recognition**, **pinch-draggable virtual objects**, **YOLOv8 object detection**, and an **interactive HUD**.

## Features

- Real-time 21-landmark hand detection & two-hand tracking (MediaPipe)
- Handedness- and rotation-agnostic gesture recognition (`Open Palm`, `Fist`, `Point`, `Peace`, `Thumbs Up`)
- Independent multi-hand pinch-to-grab virtual objects with boundary clamping
- Real-time YOLOv8 object detection with finger-pointing target highlight
- Smoothed real-time FPS counter and unified semi-transparent HUD
- Modular architecture (`Camera`, `HoloVisionEngine`, `FPSCounter`) with automated unit tests

## Tech Stack

- **Python** 3.12
- **OpenCV** (`opencv-python`)
- **MediaPipe** (`0.10.21`)
- **Ultralytics YOLOv8** (`ultralytics` + `torch`)
- **NumPy**

## Project Structure

```text
HoloVision AI/
├── main.py
├── requirements.txt
├── yolov8n.pt                 # Auto-downloaded by Ultralytics if missing
├── src/
│   ├── core/
│   │   ├── camera.py          # Webcam capture & cleanup wrapper
│   │   └── engine.py          # Main HoloVisionEngine pipeline
│   ├── hand_tracking/
│   │   └── hand_detector.py   # MediaPipe hand landmark detector
│   ├── gestures/
│   │   ├── gesture_database.py
│   │   └── gesture_detector.py
│   ├── object_detection/
│   │   └── object_detector.py # YOLOv8 detector wrapper
│   ├── ui/
│   │   ├── hud.py             # Unified Heads-Up Display
│   │   └── virtual_objects.py # Draggable virtual objects & targeting
│   └── utils/
│       └── fps.py             # Smoothed FPS counter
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

# 4. Run HoloVision AI (yolov8n.pt downloads automatically on first run if absent)
python main.py
```

### Controls

- **Show 1 or 2 hands:** Tracks landmarks and updates the HUD gesture & finger states.
- **Pinch (thumb + index) over a virtual circle:** Grab and drag it (each hand can grab its own object).
- **Point index finger at a YOLO bounding box:** Highlights the target in green and shows it in the HUD.
- **Press `q` or `Esc`** (or close the window): Exit cleanly.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Status

Active development — see [doc/PROJECT_DOCUMENTATION.md](doc/PROJECT_DOCUMENTATION.md) for the milestone journal and roadmap.
