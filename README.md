# Drone-Based Inspection of a Data Centre

Ontario Tech University Software Engineering capstone project (2024–2025).

A small drone flies down a simulated data centre aisle, finds its way using printed markers, and uses a trained computer vision model to spot **broken wires**. The goal was to show that routine visual inspections of server rows could be done by a drone instead of a person walking every aisle.

## How it works

```
 DJI Tello drone camera
          │  live video
          ▼
 ┌─────────────────────────┐
 │ OpenCV ArUco detection  │  finds the target marker, draws it,
 │ (navigation + distance) │  estimates distance from the camera
 └───────────┬─────────────┘
             ▼
 ┌─────────────────────────┐
 │ YOLO model (best.pt)    │  detects broken wires in each frame
 │ trained on our dataset  │  and labels them with a confidence score
 └───────────┬─────────────┘
             ▼
     Live annotated feed
```

1. **Navigation with ArUco markers.** Each aisle position has a printed ArUco marker (OpenCV `DICT_6X6_250`). The drone's video is scanned for the target marker, and its distance is estimated from the marker's width in pixels, the camera's focal length (780.26 px) and the real marker size (10 cm).
2. **Fault detection with YOLO.** A YOLO model (Ultralytics, starting from the `yolo11n` pre-trained weights) was trained on our own labelled images of broken wires for 50 epochs at 640×640. The trained weights are `best.pt`.
3. **Live feed.** Every frame shows the marker outline, the distance, and a box around each detected fault with its confidence score.

The full system also used **ESP32 microcontrollers** so the drones could share completed rows, battery level and status with each other, and **heat sensors** to flag overheating equipment. That hardware code is not included in this repository.

## Files

| File | What it does |
|---|---|
| `tello-nofly.py` | Connects to the Tello, streams video, detects ArUco markers and runs the YOLO model on each frame, **without flying** (safe for bench testing) |
| `python-train.py` | Trains the YOLO model on the labelled dataset |
| `python-yolo.py` | Runs the trained model on a folder of test images and shows the results one by one |
| `best.pt` | Trained YOLO weights |
| `train19/` | Training output from the final training run (metrics and plots) |

## How to run

Requirements: Python 3.10+, a DJI Tello drone (for the live script), and:

```bash
pip install ultralytics opencv-contrib-python djitellopy numpy
```

- **Test the model on images:** put test images in `datasets/test/images` (or change `folder_path` in `python-yolo.py`), then run `python python-yolo.py`.
- **Live detection (no flying):** connect your computer to the Tello's Wi-Fi, then run `python tello-nofly.py`. Press `q` to quit.
- **Retrain the model:** put your dataset in `datasets/` with a `data.yaml` (or change `data=` in `python-train.py`), then run `python python-train.py`.

## My role

I worked across all parts of the project: the drone software, the camera and detection pipeline, and the backend. I focused on **system and integration testing**, checking that the drone hardware, camera feed and detection software worked together, finding problems where the parts met, and writing the project documentation.

## Tech

Python, OpenCV (ArUco markers), Ultralytics YOLO, djitellopy (DJI Tello SDK), NumPy, ESP32 microcontrollers, heat sensors

## What I learned

- **Integration is where the hard problems are.** Each part could work on its own, but the real testing happened when the drone, camera stream and model ran together.
- **Test without flying first.** The no-fly script let us test marker and fault detection safely on the bench before flights.
- **A custom dataset makes the model useful.** Starting from pre-trained weights and training on our own labelled images of broken wires is what made detection work for this setup.
