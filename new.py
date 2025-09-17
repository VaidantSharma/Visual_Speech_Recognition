#!/usr/bin/env python3
"""
Lip Reading Desktop Application
A comprehensive GUI application for lip reading using pre-trained models.
Supports both TensorFlow/Keras and PyTorch models with flexible input methods.
"""

import os
import sys
import time
import threading
import traceback
from datetime import datetime
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# Core libraries
import numpy as np
import cv2
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk

# Deep learning frameworks
import tensorflow as tf
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not installed. Only .keras models will be supported.")

# Configure TensorFlow
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    try:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
    except:
        pass

class LipReadingApp:
    """Main application class for lip reading GUI"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Lip Reading Application - Professional Edition")
        self.root.geometry("1400x900")
        
        # Application state
        self.model = None
        self.model_type = None  # 'keras' or 'pytorch'
        self.model_path = None
        self.data_directory = None
        self.mpg_files = []
        self.recording_mode = tk.StringVar(value="file")  # "camera" or "file"
        self.is_recording = False
        self.camera = None
        self.recorded_frames = []
        self.results_history = []
        
        # Vocabulary setup (from notebook)
        self.vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
        self.char_to_num = tf.keras.layers.StringLookup(vocabulary=self.vocab, oov_token="")
        self.num_to_char = tf.keras.layers.StringLookup(
            vocabulary=self.char_to_num.get_vocabulary(), oov_token="", invert=True
        )
        
        # Setup GUI
        self.setup_gui()
        self.setup_styles()
        
        # Initial scan for models and data
        self.scan_for_models()
        self.scan_for_data_directories()
        
        # Logging
        self.log_message("Application initialized successfully", "INFO")
        self.log_message(f"TensorFlow version: {tf.__version__}", "INFO")
        if TORCH_AVAILABLE:
            self.log_message(f"PyTorch available: {torch.__version__}", "INFO")
        
    def setup_styles(self):
        """Configure ttk styles for professional appearance"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('Title.TLabel', font=('Helvetica', 14, 'bold'))
        style.configure('Header.TLabel', font=('Helvetica', 11, 'bold'))
        style.configure('Success.TLabel', foreground='green')
        style.configure('Error.TLabel', foreground='red')
        style.configure('Recording.TButton', background='#ff4444')
        
    def setup_gui(self):
        """Setup the main GUI layout"""
        # Create main container with padding
        main_container = ttk.Frame(self.root, padding="10")
        main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_container.columnconfigure(0, weight=1)
        main_container.columnconfigure(1, weight=2)
        
        # Left Panel - Controls
        left_panel = ttk.Frame(main_container, padding="5")
        left_panel.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        
        # Right Panel - Display and Results
        right_panel = ttk.Frame(main_container, padding="5")
        right_panel.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Setup sections
        self.setup_model_section(left_panel)
        self.setup_data_section(left_panel)
        self.setup_input_section(left_panel)
        self.setup_control_section(left_panel)
        self.setup_display_section(right_panel)
        self.setup_results_section(right_panel)
        self.setup_log_section(right_panel)
        
        # Menu bar
        self.setup_menu()
        
    def setup_menu(self):
        """Setup application menu bar"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Export Results", command=self.export_results)
        file_menu.add_command(label="Clear History", command=self.clear_history)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Batch Process", command=self.batch_process)
        tools_menu.add_command(label="Model Info", command=self.show_model_info)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About", command=self.show_about)
        help_menu.add_command(label="Usage Guide", command=self.show_usage_guide)
        
    def setup_model_section(self, parent):
        """Setup model selection section"""
        frame = ttk.LabelFrame(parent, text="Model Selection", padding="10")
        frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Browse button
        ttk.Button(frame, text="Browse Model", command=self.browse_model).grid(
            row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 5)
        )
        
        # Model dropdown
        ttk.Label(frame, text="Available Models:").grid(row=1, column=0, sticky=tk.W)
        self.model_var = tk.StringVar()
        self.model_dropdown = ttk.Combobox(frame, textvariable=self.model_var, state="readonly")
        self.model_dropdown.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 5))
        self.model_dropdown.bind('<<ComboboxSelected>>', self.on_model_selected)
        
        # Load button
        ttk.Button(frame, text="Load Model", command=self.load_model).grid(
            row=3, column=0, columnspan=2, sticky=(tk.W, tk.E)
        )
        
        # Status label
        self.model_status = ttk.Label(frame, text="No model loaded", style='Error.TLabel')
        self.model_status.grid(row=4, column=0, columnspan=2, pady=(5, 0))
        
    def setup_data_section(self, parent):
        """Setup data directory section"""
        frame = ttk.LabelFrame(parent, text="Data Directory", padding="10")
        frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Browse button
        ttk.Button(frame, text="Browse Directory", command=self.browse_data_directory).grid(
            row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 5)
        )
        
        # Directory path display
        self.data_dir_var = tk.StringVar(value="No directory selected")
        ttk.Label(frame, textvariable=self.data_dir_var, wraplength=300).grid(
            row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 5)
        )
        
        # File count
        self.file_count_var = tk.StringVar(value="0 MPG files found")
        ttk.Label(frame, textvariable=self.file_count_var).grid(
            row=2, column=0, sticky=tk.W
        )
        
    def setup_input_section(self, parent):
        """Setup input method selection"""
        frame = ttk.LabelFrame(parent, text="Input Method", padding="10")
        frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Radio buttons for input method
        ttk.Radiobutton(frame, text="Use Camera", variable=self.recording_mode, 
                       value="camera", command=self.on_input_method_changed).grid(
            row=0, column=0, sticky=tk.W, pady=(0, 5)
        )
        ttk.Radiobutton(frame, text="Use Video File", variable=self.recording_mode, 
                       value="file", command=self.on_input_method_changed).grid(
            row=1, column=0, sticky=tk.W
        )
        
        # Dynamic content frame
        self.input_content_frame = ttk.Frame(frame)
        self.input_content_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Initialize with file selection
        self.setup_file_input()
        
    def setup_file_input(self):
        """Setup file input controls"""
        # Clear frame
        for widget in self.input_content_frame.winfo_children():
            widget.destroy()
        
        # File selection dropdown
        ttk.Label(self.input_content_frame, text="Select MPG File:").grid(
            row=0, column=0, sticky=tk.W, pady=(0, 5)
        )
        
        self.file_var = tk.StringVar()
        self.file_dropdown = ttk.Combobox(self.input_content_frame, textvariable=self.file_var, 
                                         state="readonly", width=30)
        self.file_dropdown.grid(row=1, column=0, sticky=(tk.W, tk.E))
        
        # Refresh button
        ttk.Button(self.input_content_frame, text="Refresh", 
                  command=self.refresh_file_list).grid(row=2, column=0, pady=(5, 0))
        
        # Load initial file list
        self.refresh_file_list()
        
    def setup_camera_input(self):
        """Setup camera input controls"""
        # Clear frame
        for widget in self.input_content_frame.winfo_children():
            widget.destroy()
        
        # Camera controls
        self.camera_button = ttk.Button(self.input_content_frame, text="Start Camera", 
                                       command=self.toggle_camera)
        self.camera_button.grid(row=0, column=0, pady=(0, 5))
        
        self.record_button = ttk.Button(self.input_content_frame, text="Record (5 sec)", 
                                       command=self.start_recording, state=tk.DISABLED)
        self.record_button.grid(row=1, column=0, pady=(0, 5))
        
        # Recording progress
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.input_content_frame, 
                                           variable=self.progress_var, 
                                           maximum=100, length=200)
        self.progress_bar.grid(row=2, column=0, pady=(5, 0))
        
        # Status
        self.camera_status = ttk.Label(self.input_content_frame, text="Camera not started")
        self.camera_status.grid(row=3, column=0, pady=(5, 0))
        
    def setup_control_section(self, parent):
        """Setup main control buttons"""
        frame = ttk.LabelFrame(parent, text="Controls", padding="10")
        frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Process button
        self.process_button = ttk.Button(frame, text="Process Video", 
                                        command=self.process_video, 
                                        state=tk.DISABLED)
        self.process_button.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 5))
        
        # Batch process button
        ttk.Button(frame, text="Batch Process All", command=self.batch_process).grid(
            row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 5)
        )
        
        # Export results button
        ttk.Button(frame, text="Export Results", command=self.export_results).grid(
            row=2, column=0, sticky=(tk.W, tk.E)
        )
        
    def setup_display_section(self, parent):
        """Setup video display section"""
        frame = ttk.LabelFrame(parent, text="Video Display", padding="10")
        frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Video display canvas
        self.canvas = tk.Canvas(frame, width=640, height=480, bg='black')
        self.canvas.grid(row=0, column=0)
        
        # Display placeholder
        self.canvas.create_text(320, 240, text="Video feed will appear here", 
                               fill="white", font=("Arial", 14))
        
    def setup_results_section(self, parent):
        """Setup results display section"""
        frame = ttk.LabelFrame(parent, text="Prediction Results", padding="10")
        frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Results text area
        self.results_text = scrolledtext.ScrolledText(frame, height=8, width=70, wrap=tk.WORD)
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Configure tags for formatting
        self.results_text.tag_configure("header", font=("Arial", 11, "bold"))
        self.results_text.tag_configure("prediction", font=("Courier", 10), foreground="blue")
        self.results_text.tag_configure("timestamp", foreground="gray")
        
    def setup_log_section(self, parent):
        """Setup logging section"""
        frame = ttk.LabelFrame(parent, text="System Log", padding="10")
        frame.grid(row=2, column=0, sticky=(tk.W, tk.E))
        
        # Log text area
        self.log_text = scrolledtext.ScrolledText(frame, height=6, width=70, wrap=tk.WORD)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Configure tags
        self.log_text.tag_configure("INFO", foreground="black")
        self.log_text.tag_configure("SUCCESS", foreground="green")
        self.log_text.tag_configure("WARNING", foreground="orange")
        self.log_text.tag_configure("ERROR", foreground="red")
        
    def CTCLoss(self, y_true, y_pred):
        """CTC Loss function from notebook"""
        batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
        input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
        label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")
        
        input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")
        
        loss = tf.keras.backend.ctc_batch_cost(y_true, y_pred, input_length, label_length)
        return loss
    
    def load_video_from_file(self, path):
    """Load and preprocess video EXACTLY like the notebook"""
    try:
        cap = cv2.VideoCapture(path)
        frames = []
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for _ in range(frame_count):
            ret, frame = cap.read()
            if not ret:
                break

            # This is the notebook's logic:
            # 1. Ensure frame has 3 channels.
            if len(frame.shape) < 3 or frame.shape[2] != 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)

            # 2. Convert the BGR frame to a tensor.
            frame_tensor = tf.convert_to_tensor(frame, dtype=tf.float32)

            # 3. Use the EXACT same flawed conversion as the notebook.
            # This feeds a BGR-ordered tensor into an RGB-to-grayscale function.
            gray_tensor = tf.image.rgb_to_grayscale(frame_tensor)

            # 4. Crop the resulting tensor.
            cropped_tensor = gray_tensor[190:236, 80:220, :]
            frames.append(cropped_tensor)
            
        cap.release()

        if not frames:
            self.log_message(f"Could not read any frames from {path}", "ERROR")
            return None

        # Stack the list of tensors into a single tensor
        # The notebook does this implicitly. Here we do it explicitly.
        frames_tensor = tf.stack(frames)
        
        # Normalize (same as notebook)
        mean = tf.math.reduce_mean(frames_tensor)
        std = tf.math.reduce_std(frames_tensor)
        normalized_frames = (frames_tensor - mean) / std
        
        # Ensure exactly 75 frames (same as notebook)
        num_current_frames = normalized_frames.shape[0]
        if num_current_frames < 75:
            padding = tf.zeros([75 - num_current_frames, 46, 140, 1], dtype=tf.float32)
            final_frames = tf.concat([normalized_frames, padding], axis=0)
        else:
            final_frames = normalized_frames[:75]
            
        self.log_message(f"Video loaded and preprocessed: shape {final_frames.shape}", "SUCCESS")
        return final_frames
        
    except Exception as e:
        self.log_message(f"Error loading video: {str(e)}", "ERROR")
        traceback.print_exc()
        return None
    
    def scan_for_models(self):
        """Scan for available model files"""
        model_files = []
        
        # Scan current directory
        for ext in ['*.keras', '*.h5', '*.pt', '*.pth']:
            model_files.extend(Path('.').glob(ext))
            
        # Scan models subdirectory
        models_dir = Path('models')
        if models_dir.exists():
            for ext in ['*.keras', '*.h5', '*.pt', '*.pth']:
                model_files.extend(models_dir.glob(ext))
                
        # Update dropdown
        if model_files:
            self.model_dropdown['values'] = [str(f) for f in model_files]
            self.log_message(f"Found {len(model_files)} model files", "INFO")
        else:
            self.model_dropdown['values'] = []
            self.log_message("No model files found in current directory or models/", "WARNING")
            
    def scan_for_data_directories(self):
        """Scan for common data directory locations"""
        possible_paths = [
            Path('data/s1'),
            Path('./data/s1'),
            Path('../data/s1'),
            Path('data'),
            Path('./data')
        ]
        
        for path in possible_paths:
            if path.exists() and path.is_dir():
                self.data_directory = str(path)
                self.data_dir_var.set(str(path))
                self.refresh_file_list()
                self.log_message(f"Auto-detected data directory: {path}", "SUCCESS")
                break
                
    def browse_model(self):
        """Browse for model file"""
        filename = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[
                ("Model files", "*.keras *.h5 *.pt *.pth"),
                ("Keras models", "*.keras *.h5"),
                ("PyTorch models", "*.pt *.pth"),
                ("All files", "*.*")
            ]
        )
        
        if filename:
            self.model_var.set(filename)
            self.load_model()
            
    def on_model_selected(self, event=None):
        """Handle model selection from dropdown"""
        pass
    
    def load_model(self):
        """Load the selected model"""
        model_path = self.model_var.get()
        if not model_path:
            messagebox.showwarning("No Model", "Please select a model file first")
            return
            
        try:
            self.log_message(f"Loading model: {model_path}", "INFO")
            
            if model_path.endswith(('.keras', '.h5')):
                # Load Keras model
                self.model = tf.keras.models.load_model(
                    model_path, 
                    custom_objects={'CTCLoss': self.CTCLoss}
                )
                self.model_type = 'keras'
                self.model_path = model_path
                self.model_status.config(text="Keras model loaded", style='Success.TLabel')
                self.process_button.config(state=tk.NORMAL)
                self.log_message("Keras model loaded successfully", "SUCCESS")
                
            elif model_path.endswith(('.pt', '.pth')) and TORCH_AVAILABLE:
                # Load PyTorch model
                self.model = torch.load(model_path, map_location='cpu')
                self.model_type = 'pytorch'
                self.model_path = model_path
                self.model_status.config(text="PyTorch model loaded", style='Success.TLabel')
                self.process_button.config(state=tk.NORMAL)
                self.log_message("PyTorch model loaded successfully", "SUCCESS")
                
            else:
                raise ValueError("Unsupported model format or PyTorch not available")
                
        except Exception as e:
            self.model_status.config(text="Failed to load model", style='Error.TLabel')
            self.log_message(f"Error loading model: {str(e)}", "ERROR")
            messagebox.showerror("Model Loading Error", str(e))
            
    def browse_data_directory(self):
        """Browse for data directory"""
        directory = filedialog.askdirectory(title="Select Data Directory")
        if directory:
            self.data_directory = directory
            self.data_dir_var.set(directory)
            self.refresh_file_list()
            
    def refresh_file_list(self):
        """Refresh the list of MPG files"""
        if not self.data_directory:
            return
            
        try:
            # Find all MPG files
            path = Path(self.data_directory)
            self.mpg_files = list(path.glob('*.mpg'))
            
            # Update file count
            self.file_count_var.set(f"{len(self.mpg_files)} MPG files found")
            
            # Update dropdown if in file mode
            if hasattr(self, 'file_dropdown'):
                if self.mpg_files:
                    self.file_dropdown['values'] = [f.name for f in self.mpg_files]
                    self.file_dropdown.current(0)
                else:
                    self.file_dropdown['values'] = []
                    
            self.log_message(f"Found {len(self.mpg_files)} MPG files", "INFO")
            
        except Exception as e:
            self.log_message(f"Error scanning directory: {str(e)}", "ERROR")
            
    def on_input_method_changed(self):
        """Handle input method change"""
        if self.recording_mode.get() == "camera":
            self.setup_camera_input()
        else:
            self.setup_file_input()
            # Stop camera if running
            if self.camera is not None:
                self.camera.release()
                self.camera = None
                
    def toggle_camera(self):
        """Start or stop camera"""
        if self.camera is None:
            # Start camera
            self.camera = cv2.VideoCapture(0)
            if self.camera.isOpened():
                self.camera_button.config(text="Stop Camera")
                self.record_button.config(state=tk.NORMAL)
                self.camera_status.config(text="Camera active")
                self.update_camera_feed()
                self.log_message("Camera started", "SUCCESS")
            else:
                messagebox.showerror("Camera Error", "Could not open camera")
                self.camera = None
        else:
            # Stop camera
            self.camera.release()
            self.camera = None
            self.camera_button.config(text="Start Camera")
            self.record_button.config(state=tk.DISABLED)
            self.camera_status.config(text="Camera stopped")
            self.canvas.delete("all")
            self.canvas.create_text(320, 240, text="Camera stopped", fill="white", font=("Arial", 14))
            self.log_message("Camera stopped", "INFO")
            
    def update_camera_feed(self):
        """Update camera feed display"""
        if self.camera is not None and self.camera.isOpened():
            ret, frame = self.camera.read()
            if ret:
                # Flip horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Convert to RGB and resize
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, (640, 480))
                
                # Convert to PhotoImage
                image = Image.fromarray(frame_resized)
                photo = ImageTk.PhotoImage(image=image)
                
                # Update canvas
                self.canvas.delete("all")
                self.canvas.create_image(0, 0, anchor=tk.NW, image=photo)
                self.canvas.image = photo  # Keep reference
                
            # Schedule next update
            if not self.is_recording:
                self.root.after(30, self.update_camera_feed)
                
    def start_recording(self):
        """Start recording from camera"""
        if self.is_recording:
            return
            
        self.is_recording = True
        self.recorded_frames = []
        self.record_button.config(text="Recording...", state=tk.DISABLED)
        self.progress_var.set(0)
        
        # Start recording thread
        thread = threading.Thread(target=self.record_frames)
        thread.start()
        
    def record_frames(self):
        """Record frames for 5 seconds"""
        start_time = time.time()
        target_fps = 15
        frame_interval = 1.0 / target_fps
        last_frame_time = start_time
        
        while time.time() - start_time < 5.0:
            if self.camera is not None and self.camera.isOpened():
                current_time = time.time()
                
                # Capture frame at target FPS
                if current_time - last_frame_time >= frame_interval:
                    ret, frame = self.camera.read()
                    if ret:
                        self.recorded_frames.append(frame.copy())
                        last_frame_time = current_time
                        
                # Update progress
                progress = ((current_time - start_time) / 5.0) * 100
                self.progress_var.set(progress)
                
            time.sleep(0.01)
            
        # Recording complete
        self.is_recording = False
        self.progress_var.set(100)
        self.record_button.config(text="Record (5 sec)", state=tk.NORMAL)
        self.camera_status.config(text=f"Recorded {len(self.recorded_frames)} frames")
        self.log_message(f"Recording complete: {len(self.recorded_frames)} frames", "SUCCESS")
        
        # Resume camera feed
        self.update_camera_feed()
        
    def process_video(self):
        """Process video based on selected input method"""
        if self.model is None:
            messagebox.showwarning("No Model", "Please load a model first")
            return
            
        try:
            frames = None
            source = ""
            
            if self.recording_mode.get() == "camera":
                # Process camera recording
                if not self.recorded_frames:
                    messagebox.showwarning("No Recording", "Please record video first")
                    return
                frames = self.process_camera_frames()
                source = "Camera Recording"
            else:
                # Process file
                if not self.file_var.get():
                    messagebox.showwarning("No File", "Please select a video file")
                    return
                    
                file_path = Path(self.data_directory) / self.file_var.get()
                frames = self.load_video_from_file(str(file_path))
                source = self.file_var.get()
                
            if frames is None:
                messagebox.showerror("Processing Error", "Failed to process video frames")
                return
                
            # Make prediction
            self.log_message("Running prediction...", "INFO")
            prediction_text = self.predict(frames)
            
            # Display results
            self.display_results(prediction_text, source)
            
        except Exception as e:
            self.log_message(f"Error processing video: {str(e)}", "ERROR")
            messagebox.showerror("Processing Error", str(e))
            
    def predict(self, frames):
        """Run prediction on processed frames"""
        try:
            # Add batch dimension
            frames_batch = tf.expand_dims(frames, axis=0)
            
            if self.model_type == 'keras':
                # TensorFlow/Keras prediction
                yhat = self.model.predict(frames_batch)
                
                # CTC decode
                decoded = tf.keras.backend.ctc_decode(
                    yhat, 
                    input_length=[75], 
                    greedy=True
                )[0][0].numpy()
                
                # Convert to text
                prediction = tf.strings.reduce_join(
                    [self.num_to_char(int(token)) for token in decoded[0]]
                ).numpy().decode('utf-8')
                
            elif self.model_type == 'pytorch' and TORCH_AVAILABLE:
                # PyTorch prediction
                self.model.eval()
                with torch.no_grad():
                    # Convert to PyTorch tensor
                    frames_torch = torch.from_numpy(frames_batch.numpy()).float()
                    if torch.cuda.is_available():
                        frames_torch = frames_torch.cuda()
                        self.model = self.model.cuda()
                    
                    # Get prediction
                    output = self.model(frames_torch)
                    
                    # Convert back to numpy for decoding
                    yhat = output.cpu().numpy()
                    
                    # CTC decode (similar to Keras)
                    decoded = tf.keras.backend.ctc_decode(
                        yhat, 
                        input_length=[75], 
                        greedy=True
                    )[0][0].numpy()
                    
                    prediction = tf.strings.reduce_join(
                        [self.num_to_char(int(token)) for token in decoded[0]]
                    ).numpy().decode('utf-8')
            else:
                raise ValueError("Unknown model type")
                
            self.log_message(f"Prediction complete: {prediction}", "SUCCESS")
            return prediction
            
        except Exception as e:
            self.log_message(f"Prediction error: {str(e)}", "ERROR")
            return "Error during prediction"
            
    def display_results(self, prediction, source):
        """Display prediction results"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Clear previous results
        self.results_text.delete(1.0, tk.END)
        
        # Add header
        self.results_text.insert(tk.END, "PREDICTION RESULTS\n", "header")
        self.results_text.insert(tk.END, "=" * 60 + "\n\n")
        
        # Add timestamp
        self.results_text.insert(tk.END, f"Timestamp: ", "header")
        self.results_text.insert(tk.END, f"{timestamp}\n", "timestamp")
        
        # Add source
        self.results_text.insert(tk.END, f"Source: ", "header")
        self.results_text.insert(tk.END, f"{source}\n\n")
        
        # Add prediction
        self.results_text.insert(tk.END, "Predicted Text:\n", "header")
        self.results_text.insert(tk.END, f"{prediction}\n", "prediction")
        
        # Add to history
        self.results_history.append({
            'timestamp': timestamp,
            'source': source,
            'prediction': prediction
        })
        
    def batch_process(self):
        """Process all MPG files in the data directory"""
        if self.model is None:
            messagebox.showwarning("No Model", "Please load a model first")
            return
            
        if not self.mpg_files:
            messagebox.showwarning("No Files", "No MPG files found in data directory")
            return
            
        # Ask for confirmation
        result = messagebox.askyesno(
            "Batch Process", 
            f"Process {len(self.mpg_files)} files?\nThis may take several minutes."
        )
        
        if not result:
            return
            
        # Create progress window
        progress_window = tk.Toplevel(self.root)
        progress_window.title("Batch Processing")
        progress_window.geometry("400x150")
        
        ttk.Label(progress_window, text="Processing files...").pack(pady=10)
        
        progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_window, variable=progress_var, 
                                      maximum=len(self.mpg_files), length=300)
        progress_bar.pack(pady=10)
        
        status_label = ttk.Label(progress_window, text="")
        status_label.pack(pady=5)
        
        # Process files in thread
        def process_files():
            results = []
            for i, file_path in enumerate(self.mpg_files):
                try:
                    status_label.config(text=f"Processing: {file_path.name}")
                    frames = self.load_video_from_file(str(file_path))
                    if frames is not None:
                        prediction = self.predict(frames)
                        results.append({
                            'file': file_path.name,
                            'prediction': prediction
                        })
                    progress_var.set(i + 1)
                    progress_window.update()
                except Exception as e:
                    self.log_message(f"Error processing {file_path.name}: {str(e)}", "ERROR")
                    
            # Display results
            self.display_batch_results(results)
            progress_window.destroy()
            
        thread = threading.Thread(target=process_files)
        thread.start()
        
    def display_batch_results(self, results):
        """Display batch processing results"""
        # Clear results area
        self.results_text.delete(1.0, tk.END)
        
        # Add header
        self.results_text.insert(tk.END, "BATCH PROCESSING RESULTS\n", "header")
        self.results_text.insert(tk.END, "=" * 60 + "\n\n")
        
        # Add results
        for i, result in enumerate(results, 1):
            self.results_text.insert(tk.END, f"{i}. File: {result['file']}\n")
            self.results_text.insert(tk.END, f"   Prediction: ", "header")
            self.results_text.insert(tk.END, f"{result['prediction']}\n\n", "prediction")
            
        self.log_message(f"Batch processing complete: {len(results)} files", "SUCCESS")
        
    def export_results(self):
        """Export results to text file"""
        if not self.results_history:
            messagebox.showinfo("No Results", "No results to export")
            return
            
        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                if filename.endswith('.json'):
                    # Export as JSON
                    with open(filename, 'w') as f:
                        json.dump(self.results_history, f, indent=2)
                else:
                    # Export as text
                    with open(filename, 'w') as f:
                        f.write("LIP READING RESULTS EXPORT\n")
                        f.write("=" * 60 + "\n")
                        f.write(f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"Model: {self.model_path}\n")
                        f.write("=" * 60 + "\n\n")
                        
                        for result in self.results_history:
                            f.write(f"Timestamp: {result['timestamp']}\n")
                            f.write(f"Source: {result['source']}\n")
                            f.write(f"Prediction: {result['prediction']}\n")
                            f.write("-" * 40 + "\n\n")
                            
                self.log_message(f"Results exported to {filename}", "SUCCESS")
                messagebox.showinfo("Export Complete", f"Results saved to {filename}")
                
            except Exception as e:
                self.log_message(f"Export error: {str(e)}", "ERROR")
                messagebox.showerror("Export Error", str(e))
                
    def clear_history(self):
        """Clear results history"""
        if messagebox.askyesno("Clear History", "Clear all results history?"):
            self.results_history = []
            self.results_text.delete(1.0, tk.END)
            self.log_message("Results history cleared", "INFO")
            
    def show_model_info(self):
        """Show information about loaded model"""
        if self.model is None:
            messagebox.showinfo("No Model", "No model loaded")
            return
            
        info_window = tk.Toplevel(self.root)
        info_window.title("Model Information")
        info_window.geometry("500x400")
        
        text = scrolledtext.ScrolledText(info_window, wrap=tk.WORD)
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Add model information
        text.insert(tk.END, "MODEL INFORMATION\n", "header")
        text.insert(tk.END, "=" * 50 + "\n\n")
        
        text.insert(tk.END, f"Model Path: {self.model_path}\n")
        text.insert(tk.END, f"Model Type: {self.model_type}\n\n")
        
        if self.model_type == 'keras':
            # Keras model info
            text.insert(tk.END, "Model Architecture:\n")
            text.insert(tk.END, "-" * 30 + "\n")
            
            # Capture model summary
            import io
            stream = io.StringIO()
            self.model.summary(print_fn=lambda x: stream.write(x + '\n'))
            summary = stream.getvalue()
            text.insert(tk.END, summary)
            
            text.insert(tk.END, "\n\nInput Shape: " + str(self.model.input_shape) + "\n")
            text.insert(tk.END, "Output Shape: " + str(self.model.output_shape) + "\n")
            text.insert(tk.END, f"Total Parameters: {self.model.count_params():,}\n")
            
        elif self.model_type == 'pytorch' and TORCH_AVAILABLE:
            # PyTorch model info
            text.insert(tk.END, "Model Structure:\n")
            text.insert(tk.END, "-" * 30 + "\n")
            text.insert(tk.END, str(self.model) + "\n")
            
            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            text.insert(tk.END, f"\nTotal Parameters: {total_params:,}\n")
            text.insert(tk.END, f"Trainable Parameters: {trainable_params:,}\n")
            
        text.config(state=tk.DISABLED)
        
    def show_about(self):
        """Show about dialog"""
        about_text = """Lip Reading Application
Professional Edition v1.0

A comprehensive desktop application for lip reading
using pre-trained deep learning models.

Features:
• Support for Keras and PyTorch models
• Live camera recording
• Video file processing
• Batch processing
• Results export

Developed based on TensorFlow/Keras
lip reading implementation.

© 2024 - Professional Lip Reading System"""
        
        messagebox.showinfo("About", about_text)
        
    def show_usage_guide(self):
        """Show usage guide"""
        guide_window = tk.Toplevel(self.root)
        guide_window.title("Usage Guide")
        guide_window.geometry("600x500")
        
        text = scrolledtext.ScrolledText(guide_window, wrap=tk.WORD)
        text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        guide_text = """LIP READING APPLICATION - USER GUIDE

1. GETTING STARTED
   - Launch the application
   - The system will auto-scan for models and data directories

2. LOADING A MODEL
   - Click "Browse Model" to select a model file
   - Or select from the dropdown of detected models
   - Click "Load Model" to load the selected model
   - Supports .keras, .h5 (Keras) and .pt, .pth (PyTorch) formats

3. SELECTING DATA DIRECTORY
   - Click "Browse Directory" to select your data folder
   - The system will scan for MPG video files
   - Common locations are auto-detected (data/s1, ./data/s1)

4. INPUT METHODS

   A. Using Video Files:
      - Select "Use Video File" radio button
      - Choose an MPG file from the dropdown
      - Click "Process Video" to run prediction

   B. Using Camera:
      - Select "Use Camera" radio button
      - Click "Start Camera" to activate webcam
      - Click "Record (5 sec)" to record video
      - The system records at 15 FPS for 5 seconds
      - Click "Process Video" to run prediction

5. BATCH PROCESSING
   - Load a model and select data directory
   - Click "Batch Process All"
   - All MPG files will be processed automatically

6. VIEWING RESULTS
   - Results appear in the "Prediction Results" section
   - Each result includes timestamp, source, and predicted text
   - Results are stored in history for export

7. EXPORTING RESULTS
   - Click "Export Results" from menu or button
   - Choose format: TXT or JSON
   - Select save location

8. TIPS
   - Ensure good lighting for camera recording
   - Position face centered in camera view
   - Speak clearly during recording
   - MPG files should follow expected format (75 frames)

9. TROUBLESHOOTING
   - Check System Log for error messages
   - Ensure model is compatible with input format
   - Verify data directory contains valid MPG files
   - For camera issues, check permissions

10. KEYBOARD SHORTCUTS
    - Ctrl+O: Open model file
    - Ctrl+E: Export results
    - Ctrl+Q: Quit application
"""
        
        text.insert(tk.END, guide_text)
        text.config(state=tk.DISABLED)
        
    def log_message(self, message, level="INFO"):
        """Add message to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {level}: {message}\n"
        
        self.log_text.insert(tk.END, log_entry, level)
        self.log_text.see(tk.END)
        
        # Also print to console
        print(log_entry.strip())
        

def main():
    """Main application entry point"""
    # Create root window
    root = tk.Tk()
    
    # Set icon if available
    try:
        root.iconbitmap('icon.ico')
    except:
        pass
    
    # Create application
    app = LipReadingApp(root)
    
    # Bind keyboard shortcuts
    root.bind('<Control-o>', lambda e: app.browse_model())
    root.bind('<Control-e>', lambda e: app.export_results())
    root.bind('<Control-q>', lambda e: root.quit())
    
    # Start main loop
    root.mainloop()
    

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Fatal error: {e}")
        traceback.print_exc()
        input("Press Enter to exit...")