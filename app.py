from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
import cv2
import mediapipe as mp
import json
import os
import joblib
from datetime import datetime

app = Flask(__name__)
pose = mp.solutions.pose.Pose(min_detection_confidence=0.5)

model = joblib.load("model.joblib")
FEATURE_NAMES = ["nose_x", "nose_y", "shoulder_x", "shoulder_y", "head_drop", "head_forward"]


def save_record(features, label):
    record = {
        "time": datetime.now().isoformat(),
        "features": features,
        "label": label
    }

    records = []
    if os.path.exists("training_data.json"):
        with open("training_data.json", "r") as f:
            records = json.load(f)

    records.append(record)

    with open("training_data.json", "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return len(records)
def save_session(score):
    entry = {
        "time": datetime.now().isoformat(),
        "score": score
    }
    with open("session_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    image_data = data["image"]
    header, encoded = image_data.split(",", 1)
    binary_data = base64.b64decode(encoded)
    np_arr = np.frombuffer(binary_data, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb_frame)

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark
        nose = lm[0]
        left_shoulder = lm[11]
        right_shoulder = lm[12]

        if left_shoulder.visibility > right_shoulder.visibility:
            shoulder = left_shoulder
        else:
            shoulder = right_shoulder

        features = {
            "nose_x": round(nose.x, 3),
            "nose_y": round(nose.y, 3),
            "shoulder_x": round(shoulder.x, 3),
            "shoulder_y": round(shoulder.y, 3),
            "head_drop": round(nose.y - shoulder.y, 3),
            "head_forward": round(nose.x - shoulder.x, 3)
        }
        detected = True
    else:
        features = {}
        detected = False

    score = None
    if detected:
        row = [[features[name] for name in FEATURE_NAMES]]
        proba = model.predict_proba(row)[0][1]
        score = round(proba * 100)
        save_session(score)
    mode = data.get("mode")
    count = None
    if detected and mode in ["1", "0"]:
        count = save_record(features, int(mode))

    return jsonify({
        "detected": detected,
        "features": features,
        "count": count,
        "score": score
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
