# python -m venv venv
# source venv/bin/activate
# pip install -r requirements.txt

from flask import Flask, render_template, Response
from flask_socketio import SocketIO
import pickle
import cv2
import mediapipe as mp
import numpy as np
import warnings

# Suppress warnings from protobuf
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype() is deprecated. Please use message_factory.GetMessageClass() instead.")

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)

# ---------------------- LOAD MODEL ----------------------
try:
    model_dict = pickle.load(open('./model.p', 'rb'))
    model = model_dict['model']
    print("✅ Model loaded successfully.")
except Exception as e:
    print("❌ Error loading the model:", e)
    model = None

# ---------------------- ROUTES ----------------------
@app.route('/')
def index():
    return render_template('index.html')


@socketio.on('connect')
def handle_connect():
    print('🟢 Client connected')


# ---------------------- FRAME GENERATOR ----------------------
def generate_frames():
    cap = cv2.VideoCapture(0)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.3)

    labels_dict = {
        0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J',
        10: 'K', 11: 'L', 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S',
        19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X', 24: 'Y', 25: 'Z',
        26: 'Hello', 27: 'Done', 28: 'Thank You', 29: 'I Love You', 30: 'Sorry',
        31: 'Please', 32: 'You are welcome.'
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(frame_rgb)
        predictions = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                # Collect landmarks
                data_aux = []
                x_ = []
                y_ = []
                for landmark in hand_landmarks.landmark:
                    x_.append(landmark.x)
                    y_.append(landmark.y)

                for landmark in hand_landmarks.landmark:
                    data_aux.append(landmark.x - min(x_))
                    data_aux.append(landmark.y - min(y_))

                # Prediction
                try:
                    prediction = model.predict([np.asarray(data_aux)])
                    prediction_proba = model.predict_proba([np.asarray(data_aux)])
                    confidence = float(np.max(prediction_proba[0]))
                    predicted_character = labels_dict[int(prediction[0])]
                    predictions.append({'text': predicted_character, 'confidence': confidence})
                except Exception as e:
                    predictions.append({'text': None, 'confidence': 0.0})

            # Always send exactly 2 outputs
            if len(predictions) == 1:
                predictions.append({'text': None, 'confidence': 0.0})
            elif len(predictions) == 0:
                predictions = [{'text': None, 'confidence': 0.0}, {'text': None, 'confidence': 0.0}]

            # Emit predictions for both hands
            socketio.emit('prediction', {'hands': predictions})

            # Draw predictions on frame
            for i, pred in enumerate(predictions):
                if pred['text']:
                    cv2.putText(frame, f"Hand {i+1}: {pred['text']} ({pred['confidence']*100:.1f}%)",
                                (10, 40 + i * 40), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 0, 0), 3, cv2.LINE_AA)

        # Stream frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ---------------------- VIDEO FEED ----------------------
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------------- RUN ----------------------
if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
