# RoadGuard AI — Intelligent Road Accident Prevention System

An educational computer-vision prototype that detects road users in uploaded images/videos using YOLO and displays approximate visual proximity warnings.

## Features
- Detects people, bicycles, motorcycles, cars, buses and trucks.
- Draws bounding boxes and confidence scores.
- Generates LOW / MEDIUM / HIGH image-space proximity warnings.
- Processes uploaded videos and exports a CSV event report.
- Streamlit web interface.

## Important safety limitation
This is **not** a certified Advanced Driver Assistance System (ADAS). The risk indicator is a transparent heuristic based on apparent object size and image position. It does not estimate real-world distance, speed, collision probability or true time-to-collision. A reliable production system would need camera calibration, object tracking, ego-motion estimation, depth/distance sensing, temporal prediction, extensive validation and functional-safety engineering. Never use this prototype while driving.

## Requirements
- Windows 10/11, macOS or Linux
- Python 3.10 or 3.11 recommended
- Internet connection for the first model download
- 8 GB RAM recommended; CPU works, GPU is optional

## Windows installation (PowerShell)
1. Install Python from https://www.python.org/downloads/ . During installation, enable **Add Python to PATH**.
2. Open PowerShell in this project folder.
3. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If script activation is blocked, use:
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Otherwise run:
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit will show a local address, usually http://localhost:8501 .

## First run
Ultralytics downloads the selected pretrained YOLO model file (for example `yolo11n.pt`) automatically. This requires an internet connection. Model weights are not bundled in this repository.

## Use
- **Image analysis:** upload a JPG/PNG road scene.
- **Video analysis:** upload an MP4/AVI/MOV/MKV clip and select Analyze video.
- Download the generated CSV report from the video tab.

## Project structure
```text
Intelligent_Road_Accident_Prevention_System/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── detector.py
│   ├── risk.py
│   └── video_utils.py
└── assets/
    └── (optional sample road images/videos)
```

## GitHub upload
Create a new empty GitHub repository. Extract this ZIP, open the repository in your browser, choose **Add file → Upload files**, and upload the extracted project contents. Do not upload `.venv`, downloaded model weights, or large private videos.

## Suggested future research upgrades
1. Add persistent object tracking (ByteTrack).
2. Calibrate the camera and estimate distance using known scene geometry or stereo/depth sensors.
3. Estimate relative velocity across frames and validate collision-warning thresholds.
4. Add lane detection and road-boundary awareness.
5. Evaluate on a labelled public road-scene dataset and report precision, recall, mAP and false-alarm rate.
