import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import tensorflow as tf
import numpy as np
import threading
import time
from PIL import Image, ImageTk
import os
import tempfile

class LipReadingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Lip Reading Application")
        self.root.geometry("800x600")
        
        # Initialize variables
        self.cap = None
        self.recording = False
        self.frames_recorded = []
        self.model = None
        self.model_loaded = False
        
        # Vocabulary setup (same as in training)
        self.vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
        self.char_to_num = tf.keras.layers.StringLookup(vocabulary=self.vocab, oov_token="")
        self.num_to_char = tf.keras.layers.StringLookup(
            vocabulary=self.char_to_num.get_vocabulary(), oov_token="", invert=True
        )
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Model loading section
        model_frame = ttk.LabelFrame(main_frame, text="Model", padding="10")
        model_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(model_frame, text="Load Model", command=self.load_model).grid(row=0, column=0, padx=(0, 10))
        self.model_status_label = ttk.Label(model_frame, text="No model loaded")
        self.model_status_label.grid(row=0, column=1)
        
        # Camera section
        camera_frame = ttk.LabelFrame(main_frame, text="Camera Feed", padding="10")
        camera_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Video display
        self.video_label = ttk.Label(camera_frame)
        self.video_label.grid(row=0, column=0, columnspan=3, pady=(0, 10))
        
        # Camera controls
        ttk.Button(camera_frame, text="Start Camera", command=self.start_camera).grid(row=1, column=0, padx=(0, 5))
        ttk.Button(camera_frame, text="Stop Camera", command=self.stop_camera).grid(row=1, column=1, padx=5)
        
        # Recording section
        record_frame = ttk.LabelFrame(main_frame, text="Recording", padding="10")
        record_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(10, 0), pady=(0, 10))
        
        self.record_button = ttk.Button(record_frame, text="Start Recording (5s)", command=self.start_recording)
        self.record_button.grid(row=0, column=0, pady=(0, 10))
        
        self.recording_status_label = ttk.Label(record_frame, text="Ready to record")
        self.recording_status_label.grid(row=1, column=0, pady=(0, 10))
        
        self.progress_bar = ttk.Progressbar(record_frame, length=200, mode='determinate')
        self.progress_bar.grid(row=2, column=0, pady=(0, 10))
        
        ttk.Button(record_frame, text="Process Recording", command=self.process_recording).grid(row=3, column=0)
        
        # Results section
        results_frame = ttk.LabelFrame(main_frame, text="Results", padding="10")
        results_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.results_text = tk.Text(results_frame, height=8, width=70)
        self.results_text.grid(row=0, column=0)
        
        # Scrollbar for results
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.results_text.configure(yscrollcommand=scrollbar.set)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
    def auto_load_model(self):
        """Automatically try to load model from known paths"""
        for model_path in self.model_paths:
            if os.path.exists(model_path):
                try:
                    # Define custom CTC loss function
                    def CTCLoss(y_true, y_pred):
                        batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
                        input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
                        label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

                        input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
                        label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

                        loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
                        return loss
                    
                    self.log_result(f"Attempting to load model from: {model_path}")
                    self.model = tf.keras.models.load_model(model_path, custom_objects={'CTCLoss': CTCLoss})
                    self.model_loaded = True
                    self.model_status_label.config(text=f"✓ Auto-loaded: {os.path.basename(model_path)}")
                    self.log_result(f"✓ Model loaded successfully from: {model_path}")
                    return
                    
                except Exception as e:
                    self.log_result(f"✗ Failed to load from {model_path}: {str(e)}")
                    continue
        
        # If no model found in any path
        self.model_status_label.config(text="No model found - use 'Load Model' button")
        self.log_result("No model found in default paths. Please use 'Load Model' to browse.")
    
    def load_model(self):
        model_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Keras Model", "*.keras"), ("All files", "*.*")]
        )
        
        if model_path:
            try:
                # Define custom CTC loss function
                def CTCLoss(y_true, y_pred):
                    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
                    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
                    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

                    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
                    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

                    loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
                    return loss
                
                self.model = tf.keras.models.load_model(model_path, custom_objects={'CTCLoss': CTCLoss})
                self.model_loaded = True
                self.model_status_label.config(text=f"Model loaded: {os.path.basename(model_path)}")
                self.log_result("Model loaded successfully!")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
                self.log_result(f"Error loading model: {str(e)}")
    
    def start_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Cannot access camera")
                return
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.update_video_feed()
    
    def stop_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.video_label.config(image='')
    
    def update_video_feed(self):
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Convert to PIL Image and then to PhotoImage
                image = Image.fromarray(frame_rgb)
                image = image.resize((320, 240))  # Resize for display
                photo = ImageTk.PhotoImage(image)
                
                self.video_label.config(image=photo)
                self.video_label.image = photo
                
                # Store frame for recording if active
                if self.recording:
                    # Store the original frame for processing
                    self.frames_recorded.append(frame.copy())
            
            # Schedule next update
            self.root.after(30, self.update_video_feed)
    
    def start_recording(self):
        if not self.model_loaded:
            messagebox.showwarning("Warning", "Please load a model first")
            return
            
        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning("Warning", "Please start camera first")
            return
        
        if self.recording:
            return
            
        self.recording = True
        self.frames_recorded = []
        self.record_button.config(state='disabled')
        self.recording_status_label.config(text="Recording...")
        self.progress_bar.config(value=0)
        
        # Record for 5 seconds (approximately 75 frames at 15 fps)
        recording_thread = threading.Thread(target=self.record_frames)
        recording_thread.start()
    
    def record_frames(self):
        target_frames = 75  # 5 seconds at 15 fps
        start_time = time.time()
        
        while self.recording and len(self.frames_recorded) < target_frames:
            progress = (len(self.frames_recorded) / target_frames) * 100
            self.progress_bar.config(value=progress)
            
            # Check if 5 seconds have passed
            if time.time() - start_time > 5:
                break
                
            time.sleep(1/15)  # 15 fps
        
        self.recording = False
        self.record_button.config(state='normal')
        self.recording_status_label.config(text=f"Recorded {len(self.frames_recorded)} frames")
        self.progress_bar.config(value=100)
        
        self.log_result(f"Recording complete: {len(self.frames_recorded)} frames captured")
    
    def load_video_frames(self, frames):
        """Process frames similar to the training data preprocessing"""
        processed_frames = []
        
        for frame in frames:
            # Convert to grayscale
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize to match training dimensions (you may need to adjust these)
            # The original training used frames[190:236,80:220,:] which is 46x140
            height, width = frame.shape
            
            # Calculate crop region to focus on mouth area (adjust as needed)
            mouth_y_start = int(height * 0.4)  # Start at 40% of height
            mouth_y_end = int(height * 0.75)   # End at 75% of height
            mouth_x_start = int(width * 0.125) # Start at 12.5% of width  
            mouth_x_end = int(width * 0.875)   # End at 87.5% of width
            
            # Crop to mouth region
            cropped = frame[mouth_y_start:mouth_y_end, mouth_x_start:mouth_x_end]
            
            # Resize to expected dimensions (46x140)
            cropped = cv2.resize(cropped, (140, 46))
            
            # Add channel dimension
            cropped = np.expand_dims(cropped, axis=-1)
            
            processed_frames.append(cropped)
        
        # Ensure we have exactly 75 frames
        if len(processed_frames) < 75:
            # Pad with last frame
            while len(processed_frames) < 75:
                processed_frames.append(processed_frames[-1])
        elif len(processed_frames) > 75:
            # Truncate to 75 frames
            processed_frames = processed_frames[:75]
        
        # Convert to numpy array and normalize
        frames_array = np.array(processed_frames, dtype=np.float32)
        
        # Normalize (same as training)
        mean = np.mean(frames_array)
        std = np.std(frames_array)
        normalized_frames = (frames_array - mean) / (std + 1e-8)  # Add small epsilon to avoid division by zero
        
        return normalized_frames
    
    def process_recording(self):
        if not self.model_loaded:
            messagebox.showwarning("Warning", "Please load a model first")
            return
        
        # Safety check for recording_method
        if not hasattr(self, 'recording_method') or self.recording_method is None:
            messagebox.showerror("Error", "Recording method not initialized")
            return
        
        try:
            if self.recording_method.get() == "camera":
                # Process camera recording
                if not self.frames_recorded:
                    messagebox.showwarning("Warning", "No recording available. Please record first.")
                    return
                
                self.log_result("Processing camera recording...")
                processed_frames = self.load_video_frames(self.frames_recorded)
                
            else:
                # Process selected MPG file
                if not self.mpg_var.get():
                    messagebox.showwarning("Warning", "Please select an MPG file")
                    return
                
                # Find the full path of selected file
                selected_file = self.mpg_var.get()
                file_path = None
                for name, path in self.available_mpg_files:
                    if name == selected_file:
                        file_path = path
                        break
                
                if not file_path:
                    messagebox.showerror("Error", "Selected file not found")
                    return
                
                self.log_result(f"Processing MPG file: {selected_file}")
                processed_frames = self.load_video_from_file(file_path)
            
            # Add batch dimension
            input_data = np.expand_dims(processed_frames, axis=0)
            self.log_result(f"Input shape: {input_data.shape}")
            
            # Make prediction
            prediction = self.model.predict(input_data)
            
            # Decode prediction using CTC
            decoded = tf.keras.backend.ctc_decode(
                prediction, 
                input_length=[75], 
                greedy=True
            )[0][0].numpy()
            
            # Convert to text
            result_text = tf.strings.reduce_join([
                self.num_to_char(word) for word in decoded[0]
            ]).numpy().decode('utf-8')
            
            # Clean up result (remove extra spaces, etc.)
            result_text = ' '.join(result_text.split())
            
            self.log_result("="*50)
            if hasattr(self, 'recording_method') and self.recording_method.get() == "camera":
                self.log_result("CAMERA RECORDING PREDICTION:")
            else:
                self.log_result(f"MPG FILE PREDICTION ({self.mpg_var.get() if hasattr(self, 'mpg_var') else 'unknown'}):")
            self.log_result(f"'{result_text}'")
            self.log_result("="*50)
            
        except Exception as e:
            error_msg = f"Error processing: {str(e)}"
            self.log_result(error_msg)
            messagebox.showerror("Error", error_msg)
    
    def log_result(self, message):
        """Add message to results text area"""
        self.results_text.insert(tk.END, f"{message}\n")
        self.results_text.see(tk.END)
        self.root.update_idletasks()

def main():
    # Check if required libraries are available
    try:
        import cv2
        import tensorflow as tf
        print("All required libraries are available")
    except ImportError as e:
        print(f"Missing required library: {e}")
        print("Please install required packages:")
        print("pip install opencv-python tensorflow pillow")
        return
    
    root = tk.Tk()
    app = LipReadingApp(root)
    
    # Handle window close event
    def on_closing():
        if app.cap is not None:
            app.cap.release()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()