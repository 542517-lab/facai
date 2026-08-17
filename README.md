# Focus AI — Real-time Concentration Measurement

An AI system that measures study concentration in real time using a webcam, and displays it as a live "concentration curve".

Built from scratch by a 14-year-old student in Otawara, Tochigi, Japan.

## Why I built this

I am studying to get into MIT, but I often lose focus without noticing it.
I wanted to know when I actually concentrate best, so I could improve how I use my study time.

## How it works

Chromebook webcam captures a frame every 2 seconds, sends it to a Flask
server running on a Mac mini. MediaPipe Pose detects 33 body landmarks,
features are extracted, and a Random Forest classifier predicts a
concentration score from 0 to 100 percent, which is plotted live.

The Mac mini has no built-in camera, so the Chromebook's webcam is used
through the browser, and video frames are sent over the local network.

## Results

Trained on 2,640 samples I collected myself (1,790 focused / 850 resting):

- Accuracy: 97.7 percent on held-out test data
- Most important feature: head_forward (38.5 percent) — how far the head
  leans forward relative to the shoulder

This confirmed my own hypothesis: when I lose focus, I lean back.

### Feature importance

| Feature | Importance |
|---|---|
| head_forward | 38.5% |
| nose_x | 23.7% |
| head_drop | 13.9% |
| shoulder_y | 11.5% |
| nose_y | 7.6% |
| shoulder_x | 4.9% |

## Tech stack

- Backend: Python, Flask
- Computer Vision: OpenCV, MediaPipe Pose
- Machine Learning: scikit-learn (Random Forest)
- Frontend: HTML, CSS, JavaScript, Chart.js

## Files

| File | Description |
|---|---|
| app.py | Flask server, pose detection, real-time prediction |
| train.py | Trains the Random Forest model from collected data |
| templates/index.html | Frontend: camera, chart, data collection UI |
| training_data.json | The labeled dataset I collected |
| model.joblib | Trained model |

## Setup

Create a virtual environment with Python 3.11, then install the
dependencies: flask, opencv-python-headless, mediapipe, scikit-learn,
numpy, joblib.

Run train.py to train the model, then app.py to start the server.
Open http://your-mac-ip:5000 from another device on the same network.

Note: Chrome blocks camera access over plain HTTP. Add your server URL to
the chrome flag "unsafely-treat-insecure-origin-as-secure" to allow it.

## What I learned

- Python 3.14 was too new for MediaPipe. I had to install Python 3.11
  alongside it and manage both versions.
- Smoothing matters. A single frame is noisy, so I use a 10-frame moving
  average. I also compared EMA, median filter, and state machines.
- Class imbalance is real. My first dataset was 1790:70, which would have
  taught the model to always answer "focused". I collected more resting
  data and used class_weight="balanced".
  - Removing a feature can be the right call. I implemented a real-time
  skeleton overlay on the camera feed. It looked impressive, but the
  2-second update interval made it lag visibly, and it did not help the
  user understand their focus level at all. I removed it. A feature that
  only looks good is not worth the screen space.

## Future work

- Detect gaze direction and blink rate
- Distinguish "stretching my neck" from "actually losing focus" using a
  state machine
- Sound alert when focus drops for a sustained period
- Long-term analysis: what time of day do I focus best?


