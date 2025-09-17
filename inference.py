import os
import tkinter as tk
from tkinter import ttk, filedialog
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import StringLookup
from PIL import Image, ImageTk
from typing import List
import threading
import imageio

# --- Helper Functions from your Notebook ---

def CTCLoss(y_true, y_pred):
    """Custom CTC Loss function required to load the trained model."""
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss

def load_video(path: str) -> tf.Tensor:
    """Loads and preprocesses a video file, ensuring it has exactly 75 frames."""
    cap = cv2.VideoCapture(path)
    frames = []
    for _ in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame.shape[-1] != 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        frame = tf.image.rgb_to_grayscale(frame)
        frames.append(frame[190:236, 80:220, :])
    cap.release()

    if not frames:
        # If video is empty, return a tensor of zeros.
        return tf.zeros((75, 46, 140, 1), dtype=tf.float32)

    # --- CORRECTED NORMALIZATION AND PADDING LOGIC ---
    
    # 1. Convert original frames to a tensor.
    frames_tensor = tf.convert_to_tensor(frames, dtype=tf.uint8)
    
    # 2. Normalize based on the original frames ONLY.
    mean = tf.math.reduce_mean(frames_tensor)
    std = tf.math.reduce_std(tf.cast(frames_tensor, tf.float32))
    normalized_frames = tf.cast((frames_tensor - mean), tf.float32) / std
    
    # 3. Pad or truncate the NORMALIZED frames to 75.
    num_frames = normalized_frames.shape[0]
    if num_frames < 75:
        # We need to add (75 - num_frames) frames.
        paddings = [[0, 75 - num_frames], [0, 0], [0, 0], [0, 0]]
        processed_frames = tf.pad(normalized_frames, paddings, "CONSTANT", constant_values=0)
    else:
        processed_frames = normalized_frames[:75, :, :, :]
        
    return processed_frames


# --- Main GUI Application Class ---

class LipReaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Lip Reading Predictor")
        self.root.geometry("800x600")

        self.model = None
        self.video_path = None
        self.video_files = []
        self.num_to_char = None
        self.cap = None
        self.playing_video = False

        self.setup_vocab()
        self.create_widgets()
        self.populate_video_files()

    def setup_vocab(self):
        """Sets up the character to number mapping."""
        vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
        char_to_num = StringLookup(vocabulary=vocab, oov_token="")
        self.num_to_char = StringLookup(
            vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
        )

    def create_widgets(self):
        """Creates and places all the GUI widgets."""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- Top Controls ---
        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(fill=tk.X, pady=5)

        # Video selection
        ttk.Label(controls_frame, text="Select Video:").pack(side=tk.LEFT, padx=(0, 5))
        self.video_selection = ttk.Combobox(controls_frame, state="readonly", width=40)
        self.video_selection.pack(side=tk.LEFT, padx=5)
        self.video_selection.bind("<<ComboboxSelected>>", self.on_video_select)

        # Model selection
        self.model_button = ttk.Button(controls_frame, text="Select Model", command=self.select_model)
        self.model_button.pack(side=tk.LEFT, padx=5)
        self.model_label = ttk.Label(controls_frame, text="No model selected.")
        self.model_label.pack(side=tk.LEFT, padx=5)

        # --- Video Display ---
        self.video_canvas = tk.Canvas(main_frame, bg="black")
        self.video_canvas.pack(pady=10, fill=tk.BOTH, expand=True)

        # --- Prediction Controls ---
        predict_frame = ttk.Frame(main_frame)
        predict_frame.pack(fill=tk.X, pady=5)

        self.predict_button = ttk.Button(predict_frame, text="Predict", command=self.predict, state=tk.DISABLED)
        self.predict_button.pack(side=tk.LEFT, padx=5)
        self.prediction_label = ttk.Label(predict_frame, text="Prediction: ", font=("Helvetica", 12))
        self.prediction_label.pack(side=tk.LEFT, padx=5)

    def populate_video_files(self):
        """Finds all .mpg files in the data/s1 directory."""
        video_dir = os.path.join('data', 's1')
        if os.path.exists(video_dir):
            self.video_files = [f for f in os.listdir(video_dir) if f.endswith('.mpg')]
            self.video_selection['values'] = self.video_files
        else:
            self.prediction_label.config(text="Error: 'data/s1' directory not found.")

    def on_video_select(self, event):
        """Handles the selection of a new video."""
        selected_file = self.video_selection.get()
        self.video_path = os.path.join('data', 's1', selected_file)
        self.check_predict_button_state()
        self.play_video()

    def play_video(self):
        """Plays the selected video in the canvas."""
        if self.video_path and os.path.exists(self.video_path):
            self.playing_video = True
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.video_path)
            self.update_video_frame()

    def update_video_frame(self):
        """Updates the video frame on the canvas."""
        if self.playing_video and self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame)
                
                # Resize image to fit canvas while maintaining aspect ratio
                canvas_width = self.video_canvas.winfo_width()
                canvas_height = self.video_canvas.winfo_height()
                if canvas_width > 1 and canvas_height > 1:
                    img.thumbnail((canvas_width, canvas_height), Image.LANCZOS)

                self.photo = ImageTk.PhotoImage(image=img)
                self.video_canvas.create_image(canvas_width/2, canvas_height/2, image=self.photo, anchor=tk.CENTER)
                self.root.after(30, self.update_video_frame)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
                self.update_video_frame()


    def select_model(self):
        """Opens a file dialog to select a Keras model."""
        model_path = filedialog.askopenfilename(
            title="Select a Keras Model",
            filetypes=(("Keras Models", "*.keras *.h5"), ("All files", "*.*"))
        )
        if model_path:
            try:
                self.model = load_model(model_path, custom_objects={'CTCLoss': CTCLoss})
                self.model_label.config(text=os.path.basename(model_path))
                self.check_predict_button_state()
            except Exception as e:
                self.model_label.config(text="Error loading model.")
                self.prediction_label.config(text=f"Error: {e}")

    def check_predict_button_state(self):
        """Enables the predict button if a model and video are selected."""
        if self.model and self.video_path:
            self.predict_button.config(state=tk.NORMAL)
        else:
            self.predict_button.config(state=tk.DISABLED)

    def predict(self):
        """Performs prediction on the selected video and model."""
        if not self.model or not self.video_path:
            return

        self.prediction_label.config(text="Prediction: Processing...")
        self.root.update_idletasks()

        # Run prediction in a separate thread to avoid freezing the GUI
        threading.Thread(target=self._run_prediction).start()

    def _run_prediction(self):
        """The actual prediction logic."""
        try:
            # Preprocess the video
            frames = load_video(self.video_path)
            frames_expanded = tf.expand_dims(frames, axis=0)

            # Get prediction
            yhat = self.model.predict(frames_expanded)
            
            # Decode the prediction
            decoded = tf.keras.backend.ctc_decode(yhat, input_length=[75], greedy=True)[0][0].numpy()
            
            # Convert to text
            predicted_text = tf.strings.reduce_join([self.num_to_char(word) for word in decoded]).numpy().decode('utf-8')

            self.prediction_label.config(text=f"Prediction: {predicted_text}")
        except Exception as e:
            self.prediction_label.config(text=f"Prediction Error: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = LipReaderApp(root)
    root.mainloop()

