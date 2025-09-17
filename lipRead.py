import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import StringLookup

# -----------------------
# Custom CTC Loss
# -----------------------
def CTCLoss(y_true, y_pred):
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

# -----------------------
# Load Model
# -----------------------
model = load_model("models/checkpoint", custom_objects={"CTCLoss": CTCLoss})

# -----------------------
# Character Mapping (num_to_char)
# -----------------------
# Make sure this matches the vocab used in your training!
vocab = [c for c in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
num_to_char = StringLookup(vocabulary=vocab, mask_token=None, invert=True)

# -----------------------
# Preprocess Frame (adapted from load_video)
# -----------------------
def preprocess_frame(frame):
    # Convert to grayscale
    frame = tf.image.rgb_to_grayscale(frame)
    # Crop mouth region (adjust if needed)
    frame = frame[190:236, 80:220, :]
    return frame

def normalize_frames(frames):
    mean = tf.math.reduce_mean(frames)
    std = tf.math.reduce_std(tf.cast(frames, tf.float32))
    return tf.cast((frames - mean), tf.float32) / std

# -----------------------
# Decode Prediction
# -----------------------
def decode_prediction(yhat):
    decoded, _ = tf.keras.backend.ctc_decode(yhat, input_length=[yhat.shape[1]], greedy=True)
    decoded = decoded[0].numpy()
    text = tf.strings.reduce_join(num_to_char(decoded[0])).numpy().decode("utf-8")
    return text

# -----------------------
# Real-time Lip Reading from Webcam
# -----------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:  # fallback if camera doesn't provide FPS
    fps = 12
window_size = int(2 * fps)  # 2 seconds worth of frames

frame_buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess
    processed = preprocess_frame(frame)
    frame_buffer.append(processed)

    if len(frame_buffer) >= window_size:
        # Normalize and prepare for model
        clip = normalize_frames(tf.convert_to_tensor(frame_buffer[-window_size:]))
        clip = tf.expand_dims(clip, axis=0)  # add batch dimension

        # Predict
        yhat = model.predict(clip)
        text = decode_prediction(yhat)

        # Display prediction
        cv2.putText(frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2, cv2.LINE_AA)

        frame_buffer = []  # reset buffer

    cv2.imshow("Real-time Lip Reading", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
