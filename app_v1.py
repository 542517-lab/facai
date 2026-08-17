from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
import cv2
import mediapipe as mp

app = Flask(__name__)
face_mesh = mp.solutions.face_mesh.FaceMesh()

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
    result = face_mesh.process(rgb_frame)

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark
        nose = landmarks[1]
        offset_x = abs(nose.x - 0.5)
        offset_y = abs(nose.y - 0.5)
        offset = (offset_x ** 2 + offset_y ** 2) ** 0.5
        score = max(0, 100 - offset * 300)
    else:
        score = 0

    print("集中度:", round(score))
    return jsonify({"score": round(score)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
