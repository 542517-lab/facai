# facai (フェイシア) — Real-time Concentration Measurement

An AI system that measures study concentration in real time using a webcam, and displays it as a live "concentration curve".

Built from scratch by a 14-year-old student in Japan.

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

Trained on 2,640 samples I collected myself (1,790 focused / 850 resting).

| How it was tested | Accuracy |
|---|---|
| Random split into training and test frames | 97.7% |
| Whole recordings held out, one at a time (12 recordings) | 86.4% |
| Same held-out test, but with one rule instead of the forest: "focused if head_forward is above about 0.1" | 92.5% |
| Always answering "focused" (baseline) | 67.8% |

The first number is too optimistic. Frames are only 2 seconds apart, so 93.8%
of the test frames have an almost identical neighbor in the training data.
The second number is closer to what happens on a recording the model has
never seen.

On unseen recordings, the single rule does better than the 100 trees. Most of
that gap comes from one long recording (714 frames), so more recordings are
needed before deciding which is better.

The file now holds 2,647 samples, so running train.py prints 97.2%, not 97.7%.

The most important feature is head_forward (38.5%): how far the nose is in
front of the shoulder. On average it was 0.236 of the image width when I was
focused and -0.016 when I was resting. This fits my hypothesis: when I lose
focus, I lean back.

### Feature importance

| Feature | Importance |
|---|---|
| head_forward | 38.5% |
| nose_x | 23.7% |
| head_drop | 13.9% |
| shoulder_y | 11.5% |
| nose_y | 7.6% |
| shoulder_x | 4.9% |

## Limits

- The labels are my own button presses. The model learned "the posture I had
  when I judged myself to be focused", not focus itself.
- Almost all focused samples come from one day, so this is not yet proven for
  other days or other people.
- The camera has to stay on the same side. With the data mirrored left to
  right, none of the focused samples were recognized.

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
| analyze.py | Summarizes the log: by hour, by session, and how long focus lasted |
| templates/index.html | Frontend: camera, chart, data collection UI |
| training_data.json | The labeled dataset I collected |
| session_log.jsonl | Scores from real study sessions |
| model.joblib | Trained model |
| requirements.txt | Library versions that are known to work |
| EXPLANATION.md | Line-by-line explanation of all the code (Japanese) |

## Setup

Use Python 3.11. Newer MediaPipe releases removed the `mp.solutions` API that
app.py uses, so install the versions listed in requirements.txt.

```bash
git clone https://github.com/542517-lab/facai.git
cd facai
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

A trained model is included. After collecting new data, run train.py to train
it again. Open http://your-mac-ip:5000 from another device on the same network.

Note: Chrome blocks camera access over plain HTTP. Add your server URL to
the chrome flag "unsafely-treat-insecure-origin-as-secure" to allow it.

## What I learned

- Python 3.14 was too new for MediaPipe. I had to install Python 3.11
  alongside it and manage both versions.
- Smoothing matters. A single frame is noisy, so I use a 10-frame moving
  average. I chose it after comparing the pros and cons of EMA, median
  filters, and state machines.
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
- Collect focused data on more days
- Long-term analysis: what time of day do I focus best?
