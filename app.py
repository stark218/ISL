# -----------------------------------------
# Realtime ISL Detector (Browser Webcam → Flask API)
# -----------------------------------------

from flask import Flask, render_template, request, jsonify
import mediapipe as mp
import numpy as np
import pickle
import cv2
import base64
from io import BytesIO
from PIL import Image
import warnings

warnings.filterwarnings("ignore")

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
try:
    model_data = pickle.load(open("model.p", "rb"))
    model = model_data["model"]
    print("✅ Model loaded")
except Exception as e:
    print("❌ Could not load model:", e)

labels_dict = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
    10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
    19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z',
    26: 'Hello', 27: 'Done', 28: 'Thank You', 29: 'I Love You',
    30: 'Sorry', 31: 'Please', 32: 'You are welcome.'
}

mp_hands = mp.solutions.hands
mp_hands_detector = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)


# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        img_data = request.json["image"]
        img_bytes = base64.b64decode(img_data.split(",")[1])

        image = Image.open(BytesIO(img_bytes)).convert("RGB")
        img_array = np.array(image)

        results = mp_hands_detector.process(cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))

        if not results.multi_hand_landmarks:
            return jsonify({"text": None, "confidence": 0})

        x_, y_, features = [], [], []
        H, W, _ = img_array.shape
        hand = results.multi_hand_landmarks[0]

        for lm in hand.landmark:
            x_.append(lm.x)
            y_.append(lm.y)
        for lm in hand.landmark:
            features.append(lm.x - min(x_))
            features.append(lm.y - min(y_))

        prediction = model.predict([np.asarray(features)])
        proba = model.predict_proba([np.asarray(features)])
        confidence = float(np.max(proba[0]))
        label = labels_dict[int(prediction[0])]

        return jsonify({"text": label, "confidence": confidence})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"text": None, "confidence": 0})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7000)
