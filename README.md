# Facial Recognition System

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Face%20Detection-5C3EE8?logo=opencv&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-005CED)
![CUDA](https://img.shields.io/badge/CUDA-Supported-76B900?logo=nvidia&logoColor=white)
![Flutter](https://img.shields.io/badge/Flutter-Planned-02569B?logo=flutter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

## Overview

An AI-powered facial recognition system designed to automate attendance marking through a Flutter mobile application. The project aims to combine real-time face detection, anti-spoofing, facial recognition and a backend API into a unified attendance solution.

The system is currently in its initial development phase, with SCRFD-based face detection implemented as the foundation for subsequent modules.

## Currently Implemented

- Real-time face detection using the SCRFD-10G model.
- Live webcam feed with yellow bounding boxes and detection confidence scores.
- ONNX Runtime inference with automatic CUDA acceleration and CPU fallback.
- Automatic model downloading, local storage and reuse on subsequent runs.
- Image preprocessing, bounding box decoding and non-maximum suppression (NMS).
- Modular Python architecture for maintainability and future integration.
- Real-time FPS, device and detected face count display.

## Development Roadmap

| Phase | Component | Status |
| --- | --- | --- |
| 1 | SCRFD face detection | ✅ Initial implementation complete |
| 2 | Anti-spoofing and liveness detection | ⏳ Planned |
| 3 | Facial recognition and user enrollment | ⏳ Planned |
| 4 | Backend API and attendance management | ⏳ Planned |
| 5 | Flutter mobile application and API integration | ⏳ Planned |
| 6 | End-to-end testing and optimization | ⏳ Planned |

## Future Scope

- **Anti-spoofing:** Detect presentation attacks involving printed photographs and screen replays to help verify that a real person is present.
- **Facial recognition:** Generate and compare facial embeddings to verify enrolled users.
- **Backend API:** Integrate detection, liveness checks, identity verification and attendance processing into a unified service.
- **Attendance management:** Record verified attendance with timestamps and prevent duplicate entries.
- **Flutter application:** Develop a mobile interface for user enrollment, camera-based attendance marking and attendance history.
- **Security and privacy:** Protect biometric data, obtain appropriate consent, implement access controls and provide an alternative attendance method.

## Proposed System Workflow

```text
Flutter Mobile Application
            │
            ▼
       Backend API
            │
            ▼
    SCRFD Face Detection
            │
            ▼
 Anti-Spoofing / Liveness Detection
            │
            ▼
    Liveness Verified? ─── No ──► Reject / Retry
            │
           Yes
            ▼
     Facial Recognition
            │
            ▼
    Identity Verified? ─── No ──► Reject / Retry
            │
           Yes
            ▼
     Record Attendance
            │
            ▼
 Return Attendance Status to App
```

The above workflow represents the planned end-to-end system. Currently, only the local face detection component is implemented; the HTTP API and mobile application are not yet available.

## Current Project Structure

```text
Facial-Recognition-System/
├── detection/
│   ├── __init__.py
│   ├── config.py
│   ├── detector.py
│   ├── model.py
│   ├── runtime.py
│   ├── preprocessing.py
│   └── postprocessing.py
├── models/
│   └── face_detection/
│       └── det_10g.onnx   # Automatically downloaded
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Requires Python 3.12. The following commands are for Windows PowerShell:

```powershell
git clone https://github.com/saadnawazchatha/Facial-Recognition-System.git
cd Facial-Recognition-System
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python main.py
```

On the first run, the SCRFD model is downloaded automatically into `models/face_detection/`. The application opens the default webcam and detects faces in real time. CUDA is used when operational; otherwise, inference falls back to the CPU. Press `Q` or `Esc` to close the application.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.12 | AI backend and processing |
| SCRFD-10G | Face detection |
| OpenCV | Camera access and image processing |
| ONNX Runtime | Model inference |
| NVIDIA CUDA | GPU acceleration |
| NumPy | Numerical processing |
| Flutter / Dart | Planned mobile application |

## Model Usage

The current pretrained SCRFD weights are obtained from the [InsightFace model package](https://github.com/deepinsight/insightface). The pretrained weights are intended for non-commercial research use; review the upstream licensing terms and obtain appropriate rights or alternative weights before production or commercial deployment.

---

**Project Status:** In active development — Phase 1 (Face Detection).
