#!/usr/bin/env python3
"""
GUI Training Interface for AI Image Colorization

Provides a visual interface to monitor training progress with real-time
image previews and progress tracking.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import threading
import queue
import time
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import cv2

from image_preprocessing import load_and_preprocess_image, prepare_training_data
from colorization_model import ColorizationModel, ConvolutionalColorizationModel
from train_model import train_pixel_based_model, train_cnn_model

class TrainingProgressGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Colorization - Training Monitor")
        self.root.geometry("1200x800")
        
        # Training state
        self.training_active = False
        self.current_epoch = 0
        self.total_epochs = 0
        self.current_image_path = ""
        self.training_thread = None
        
        # Queue for thread communication
        self.update_queue = queue.Queue()
        
        self.setup_gui()
        self.check_queue()
    
    def setup_gui(self):
        """Setup the GUI layout."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        main_frame.grid_rowconfigure(2, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        
        # Control panel
        self.setup_control_panel(main_frame)
        
        # Progress panel
        self.setup_progress_panel(main_frame)
        
        # Image display panel
        self.setup_image_panel(main_frame)
        
        # Training history plot
        self.setup_plot_panel(main_frame)
    
    def setup_control_panel(self, parent):
        """Setup training control panel."""
        control_frame = ttk.LabelFrame(parent, text="Training Controls", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Dataset selection
        ttk.Label(control_frame, text="Dataset Folder:").grid(row=0, column=0, sticky=tk.W, padx=(0, 10))
        self.dataset_var = tk.StringVar(value="landmark_training_images")
        ttk.Entry(control_frame, textvariable=self.dataset_var, width=50).grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        ttk.Button(control_frame, text="Browse", command=self.browse_dataset).grid(row=0, column=2)
        
        # Model selection
        ttk.Label(control_frame, text="Model Type:").grid(row=1, column=0, sticky=tk.W, padx=(0, 10), pady=(10, 0))
        self.model_var = tk.StringVar(value="cnn")
        model_combo = ttk.Combobox(control_frame, textvariable=self.model_var, values=["pixel", "cnn"], state="readonly")
        model_combo.grid(row=1, column=1, sticky=tk.W, pady=(10, 0))
        
        # Training parameters
        ttk.Label(control_frame, text="Epochs:").grid(row=2, column=0, sticky=tk.W, padx=(0, 10), pady=(10, 0))
        self.epochs_var = tk.StringVar(value="50")
        ttk.Entry(control_frame, textvariable=self.epochs_var, width=10).grid(row=2, column=1, sticky=tk.W, pady=(10, 0))
        
        # Start/Stop buttons
        self.start_button = ttk.Button(control_frame, text="Start Training", command=self.start_training)
        self.start_button.grid(row=3, column=0, pady=(20, 0))
        
        self.stop_button = ttk.Button(control_frame, text="Stop Training", command=self.stop_training, state="disabled")
        self.stop_button.grid(row=3, column=1, sticky=tk.W, padx=(10, 0), pady=(20, 0))
    
    def setup_progress_panel(self, parent):
        """Setup progress tracking panel."""
        progress_frame = ttk.LabelFrame(parent, text="Training Progress", padding="10")
        progress_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Overall progress
        ttk.Label(progress_frame, text="Overall Progress:").grid(row=0, column=0, sticky=tk.W)
        self.overall_progress = ttk.Progressbar(progress_frame, length=400, mode='determinate')
        self.overall_progress.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(10, 0))
        
        # Current epoch
        self.epoch_label = ttk.Label(progress_frame, text="Epoch: 0/0")
        self.epoch_label.grid(row=1, column=0, sticky=tk.W, pady=(10, 0))
        
        # Current loss
        self.loss_label = ttk.Label(progress_frame, text="Loss: -")
        self.loss_label.grid(row=1, column=1, sticky=tk.W, padx=(10, 0), pady=(10, 0))
        
        # Current image info
        self.image_info_label = ttk.Label(progress_frame, text="Processing: -")
        self.image_info_label.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(10, 0))
        
        # Configure grid weights
        progress_frame.grid_columnconfigure(1, weight=1)
    
    def setup_image_panel(self, parent):
        """Setup image display panel."""
        image_frame = ttk.LabelFrame(parent, text="Current Training Images", padding="10")
        image_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Original image
        ttk.Label(image_frame, text="Original:").grid(row=0, column=0)
        self.original_canvas = tk.Canvas(image_frame, width=250, height=200, bg="white")
        self.original_canvas.grid(row=1, column=0, padx=5, pady=5)
        
        # Grayscale image
        ttk.Label(image_frame, text="Grayscale:").grid(row=0, column=1)
        self.grayscale_canvas = tk.Canvas(image_frame, width=250, height=200, bg="white")
        self.grayscale_canvas.grid(row=1, column=1, padx=5, pady=5)
        
        # Predicted image (for CNN model)
        ttk.Label(image_frame, text="Predicted:").grid(row=0, column=2)
        self.predicted_canvas = tk.Canvas(image_frame, width=250, height=200, bg="white")
        self.predicted_canvas.grid(row=1, column=2, padx=5, pady=5)
    
    def setup_plot_panel(self, parent):
        """Setup training history plot panel."""
        plot_frame = ttk.LabelFrame(parent, text="Training History", padding="10")
        plot_frame.grid(row=2, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Create matplotlib figure
        self.fig, (self.loss_ax, self.mae_ax) = plt.subplots(2, 1, figsize=(6, 6))
        self.fig.tight_layout()
        
        # Loss plot
        self.loss_ax.set_title("Training Loss")
        self.loss_ax.set_xlabel("Epoch")
        self.loss_ax.set_ylabel("Loss")
        self.loss_line, = self.loss_ax.plot([], [], 'b-', label='Training')
        self.val_loss_line, = self.loss_ax.plot([], [], 'r-', label='Validation')
        self.loss_ax.legend()
        
        # MAE plot
        self.mae_ax.set_title("Mean Absolute Error")
        self.mae_ax.set_xlabel("Epoch")
        self.mae_ax.set_ylabel("MAE")
        self.mae_line, = self.mae_ax.plot([], [], 'b-', label='Training')
        self.val_mae_line, = self.mae_ax.plot([], [], 'r-', label='Validation')
        self.mae_ax.legend()
        
        # Embed plot in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Initialize plot data
        self.loss_data = []
        self.val_loss_data = []
        self.mae_data = []
        self.val_mae_data = []
        self.epochs_data = []
    
    def browse_dataset(self):
        """Browse for dataset folder."""
        folder = filedialog.askdirectory(title="Select Dataset Folder")
        if folder:
            self.dataset_var.set(folder)
    
    def start_training(self):
        """Start training in a separate thread."""
        if self.training_active:
            return
        
        # Validate inputs
        dataset_path = self.dataset_var.get()
        if not os.path.exists(dataset_path):
            messagebox.showerror("Error", "Dataset folder does not exist!")
            return
        
        try:
            self.total_epochs = int(self.epochs_var.get())
        except ValueError:
            messagebox.showerror("Error", "Invalid number of epochs!")
            return
        
        # Update UI
        self.training_active = True
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.current_epoch = 0
        
        # Reset plot data
        self.loss_data.clear()
        self.val_loss_data.clear()
        self.mae_data.clear()
        self.val_mae_data.clear()
        self.epochs_data.clear()
        
        # Start training thread
        self.training_thread = threading.Thread(target=self.training_worker)
        self.training_thread.daemon = True
        self.training_thread.start()
    
    def stop_training(self):
        """Stop training."""
        self.training_active = False
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
    
    def training_worker(self):
        """Training worker thread."""
        try:
            dataset_path = self.dataset_var.get()
            model_type = self.model_var.get()
            epochs = int(self.epochs_var.get())
            
            if model_type == "cnn":
                self.train_cnn_with_gui(dataset_path, epochs)
            else:
                self.train_pixel_with_gui(dataset_path, epochs)
                
        except Exception as e:
            self.update_queue.put(("error", str(e)))
        finally:
            self.update_queue.put(("training_complete", None))
    
    def train_cnn_with_gui(self, dataset_path, epochs):
        """Train CNN model with GUI updates."""
        import os
        import random
        from sklearn.model_selection import train_test_split
        
        # Load images
        self.update_queue.put(("status", "Loading images..."))
        
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [f for f in os.listdir(dataset_path) 
                      if any(f.lower().endswith(ext) for ext in valid_extensions)]
        
        if len(image_files) == 0:
            self.update_queue.put(("error", "No images found in dataset!"))
            return
        
        # Sample images for training (to avoid memory issues)
        max_images = min(1000, len(image_files))
        sampled_files = random.sample(image_files, max_images)
        
        gray_images = []
        rgb_images = []
        
        for i, filename in enumerate(sampled_files):
            if not self.training_active:
                return
            
            image_path = os.path.join(dataset_path, filename)
            self.update_queue.put(("current_image", image_path))
            
            try:
                rgb_image, gray_image = load_and_preprocess_image(image_path, (128, 128))
                gray_images.append(gray_image)
                rgb_images.append(rgb_image)
                
                # Update image display
                self.update_queue.put(("update_images", (rgb_image, gray_image, None)))
                
            except Exception as e:
                continue
            
            if i % 10 == 0:
                progress = (i / len(sampled_files)) * 20  # 20% for loading
                self.update_queue.put(("progress", progress))
        
        if len(gray_images) == 0:
            self.update_queue.put(("error", "No valid images loaded!"))
            return
        
        gray_images = np.array(gray_images)
        rgb_images = np.array(rgb_images)
        
        # Create model
        self.update_queue.put(("status", "Creating CNN model..."))
        model = ConvolutionalColorizationModel(input_shape=(128, 128))
        
        # Custom training loop for GUI updates
        X = np.expand_dims(gray_images, axis=-1)
        y = rgb_images
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Training loop
        for epoch in range(epochs):
            if not self.training_active:
                return
            
            self.current_epoch = epoch + 1
            self.update_queue.put(("epoch", (self.current_epoch, epochs)))
            
            # Train for one epoch
            history = model.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=1,
                batch_size=4,
                verbose=0
            )
            
            # Update metrics
            loss = history.history['loss'][0]
            mae = history.history['mae'][0]
            val_loss = history.history['val_loss'][0]
            val_mae = history.history['val_mae'][0]
            
            self.update_queue.put(("metrics", (loss, mae, val_loss, val_mae)))
            
            # Generate prediction sample
            if epoch % 5 == 0:
                sample_idx = random.randint(0, len(X_val) - 1)
                sample_gray = X_val[sample_idx]
                sample_rgb = y_val[sample_idx]
                
                predicted = model.model.predict(np.expand_dims(sample_gray, 0))[0]
                
                self.update_queue.put(("update_images", (
                    sample_rgb,
                    sample_gray.squeeze(),
                    predicted
                )))
            
            progress = 20 + (epoch / epochs) * 80  # 20% loading + 80% training
            self.update_queue.put(("progress", progress))
        
        # Save model
        model_path = f"cnn_colorization_model_{int(time.time())}.h5"
        model.save_model(model_path)
        self.update_queue.put(("status", f"Model saved to {model_path}"))
    
    def train_pixel_with_gui(self, dataset_path, epochs):
        """Train pixel model with GUI updates."""
        self.update_queue.put(("status", "Preparing pixel training data..."))
        
        # This is a simplified version - full pixel training takes much longer
        self.update_queue.put(("error", "Pixel model training not implemented in GUI mode. Use CNN model for GUI training."))
    
    def check_queue(self):
        """Check for updates from training thread."""
        try:
            while True:
                message_type, data = self.update_queue.get_nowait()
                
                if message_type == "status":
                    self.image_info_label.config(text=f"Status: {data}")
                
                elif message_type == "current_image":
                    self.current_image_path = data
                    filename = os.path.basename(data)
                    self.image_info_label.config(text=f"Processing: {filename}")
                
                elif message_type == "epoch":
                    epoch, total = data
                    self.epoch_label.config(text=f"Epoch: {epoch}/{total}")
                
                elif message_type == "progress":
                    self.overall_progress['value'] = data
                
                elif message_type == "metrics":
                    loss, mae, val_loss, val_mae = data
                    self.loss_label.config(text=f"Loss: {loss:.4f} | Val Loss: {val_loss:.4f}")
                    
                    # Update plot data
                    self.epochs_data.append(self.current_epoch)
                    self.loss_data.append(loss)
                    self.val_loss_data.append(val_loss)
                    self.mae_data.append(mae)
                    self.val_mae_data.append(val_mae)
                    
                    self.update_plots()
                
                elif message_type == "update_images":
                    rgb, gray, predicted = data
                    self.display_images(rgb, gray, predicted)
                
                elif message_type == "training_complete":
                    self.training_active = False
                    self.start_button.config(state="normal")
                    self.stop_button.config(state="disabled")
                    self.image_info_label.config(text="Training completed!")
                
                elif message_type == "error":
                    messagebox.showerror("Training Error", data)
                    self.stop_training()
        
        except queue.Empty:
            pass
        
        # Schedule next check
        self.root.after(100, self.check_queue)
    
    def display_images(self, rgb_img, gray_img, predicted_img=None):
        """Display current images in the GUI."""
        def resize_for_display(img, canvas_size=(240, 190)):
            """Resize image to fit canvas."""
            if len(img.shape) == 2:  # Grayscale
                img = np.stack([img] * 3, axis=-1)
            
            img_pil = Image.fromarray((img * 255).astype(np.uint8))
            img_pil = img_pil.resize(canvas_size, Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(img_pil)
        
        # Update original image
        original_photo = resize_for_display(rgb_img)
        self.original_canvas.delete("all")
        self.original_canvas.create_image(125, 100, image=original_photo)
        self.original_canvas.image = original_photo
        
        # Update grayscale image
        gray_photo = resize_for_display(gray_img)
        self.grayscale_canvas.delete("all")
        self.grayscale_canvas.create_image(125, 100, image=gray_photo)
        self.grayscale_canvas.image = gray_photo
        
        # Update predicted image
        if predicted_img is not None:
            predicted_photo = resize_for_display(predicted_img)
            self.predicted_canvas.delete("all")
            self.predicted_canvas.create_image(125, 100, image=predicted_photo)
            self.predicted_canvas.image = predicted_photo
    
    def update_plots(self):
        """Update training history plots."""
        if len(self.epochs_data) > 0:
            # Update loss plot
            self.loss_line.set_data(self.epochs_data, self.loss_data)
            self.val_loss_line.set_data(self.epochs_data, self.val_loss_data)
            self.loss_ax.relim()
            self.loss_ax.autoscale_view()
            
            # Update MAE plot
            self.mae_line.set_data(self.epochs_data, self.mae_data)
            self.val_mae_line.set_data(self.epochs_data, self.val_mae_data)
            self.mae_ax.relim()
            self.mae_ax.autoscale_view()
            
            # Refresh canvas
            self.canvas.draw()

def main():
    """Main function to run the GUI."""
    root = tk.Tk()
    app = TrainingProgressGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()