#!/usr/bin/env python3
"""
Web-based Training GUI for AI Image Colorization

A Flask-based web interface to monitor training progress with real-time
image previews and progress tracking that works in any environment.
"""

try:
    from flask import Flask, render_template, jsonify, request, send_file
    from flask_socketio import SocketIO, emit
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

import os
import json
import time
import threading
import base64
import io
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from tensorflow import keras

from image_preprocessing import load_and_preprocess_image
from colorization_model import ConvolutionalColorizationModel
from sklearn.model_selection import train_test_split

class DetailedTrainingCallback(keras.callbacks.Callback):
    """Custom callback to provide detailed training progress updates."""
    
    def __init__(self, monitor_instance, epoch_num, total_epochs, emit_frequency=10):
        super().__init__()
        self.monitor = monitor_instance
        self.epoch_num = epoch_num
        self.total_epochs = total_epochs
        self.emit_frequency = emit_frequency
        self.batch_count = 0
        self.total_batches = 0
        self.start_time = time.time()
    
    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.time()
        self.batch_count = 0
        self.monitor.emit_update('training_status', {
            'message': f'Starting epoch {self.epoch_num}/{self.total_epochs}...'
        })
    
    def on_batch_end(self, batch, logs=None):
        self.batch_count += 1
        
        if self.batch_count % self.emit_frequency == 0 or self.batch_count == self.total_batches:
            elapsed = time.time() - self.start_time
            
            if self.total_batches > 0:
                progress = (self.batch_count / self.total_batches) * 100
                eta = (elapsed / self.batch_count) * (self.total_batches - self.batch_count)
                
                self.monitor.emit_update('batch_progress', {
                    'epoch': self.epoch_num,
                    'batch': self.batch_count,
                    'total_batches': self.total_batches,
                    'progress': progress,
                    'elapsed': elapsed,
                    'eta': eta,
                    'loss': logs.get('loss', 0) if logs else 0
                })
    
    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.time() - self.start_time
        self.monitor.emit_update('training_status', {
            'message': f'Epoch {self.epoch_num}/{self.total_epochs} completed in {elapsed:.1f}s'
        })
    
    def on_train_begin(self, logs=None):
        # Estimate total batches based on training data size
        if hasattr(self.params, 'steps'):
            self.total_batches = self.params['steps']
        elif hasattr(self.params, 'samples'):
            # Calculate based on samples and batch size
            batch_size = self.params.get('batch_size', 4)
            self.total_batches = max(1, self.params['samples'] // batch_size)
        else:
            # Default estimate
            self.total_batches = 50

class WebTrainingMonitor:
    def __init__(self):
        if not FLASK_AVAILABLE:
            raise ImportError("Flask is required for web GUI. Install with: pip install flask flask-socketio")
        
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'colorization_training'
        self.socketio = SocketIO(self.app, cors_allowed_origins="*")
        
        self.training_active = False
        self.current_epoch = 0
        self.total_epochs = 0
        self.training_thread = None
        
        # Training metrics
        self.metrics_history = {
            'epochs': [],
            'loss': [],
            'val_loss': [],
            'mae': [],
            'val_mae': []
        }
        
        self.setup_routes()
        self.setup_socketio()
    
    def setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/')
        def index():
            return render_template('training_monitor.html')
        
        @self.app.route('/api/start_training', methods=['POST'])
        def start_training():
            if self.training_active:
                return jsonify({'error': 'Training already active'})
            
            data = request.json
            dataset_path = data.get('dataset_path', 'landmark_training_images')
            epochs = int(data.get('epochs', 20))
            max_images = int(data.get('max_images', 500))
            model_type = data.get('model_type', 'cnn')
            resolution = int(data.get('resolution', 128))
            
            if not os.path.exists(dataset_path):
                return jsonify({'error': 'Dataset path does not exist'})
            
            self.total_epochs = epochs
            self.current_epoch = 0
            self.training_active = True
            
            # Reset metrics
            for key in self.metrics_history:
                self.metrics_history[key].clear()
            
            # Start training in background
            self.training_thread = threading.Thread(
                target=self.train_model, 
                args=(dataset_path, epochs, max_images, model_type, resolution)
            )
            self.training_thread.daemon = True
            self.training_thread.start()
            
            return jsonify({'success': True, 'message': f'Training {model_type.upper()} model with {max_images} images at {resolution}x{resolution} resolution'})
        
        @self.app.route('/api/stop_training', methods=['POST'])
        def stop_training():
            self.training_active = False
            return jsonify({'success': True, 'message': 'Training stopped'})
        
        @self.app.route('/api/status')
        def get_status():
            return jsonify({
                'training_active': self.training_active,
                'current_epoch': self.current_epoch,
                'total_epochs': self.total_epochs,
                'metrics': self.metrics_history
            })
    
    def setup_socketio(self):
        """Setup SocketIO events."""
        
        @self.socketio.on('connect')
        def handle_connect():
            print('Client connected')
            emit('status_update', {
                'training_active': self.training_active,
                'current_epoch': self.current_epoch,
                'total_epochs': self.total_epochs
            })
    
    def emit_update(self, event_type, data):
        """Emit update to all connected clients."""
        try:
            self.socketio.emit(event_type, data)
        except:
            pass  # Ignore errors if no clients connected
    
    def monitor_epoch_progress(self, start_time, total_batches, current_epoch, total_epochs):
        """Monitor and report progress during epoch training."""
        last_update = time.time()
        
        while self.training_active:
            current_time = time.time()
            elapsed = current_time - start_time
            
            # Send periodic updates every 5 seconds
            if current_time - last_update >= 5:
                # Rough estimate of progress based on time
                estimated_duration = 60  # Assume 60 seconds per epoch initially
                progress_estimate = min(95, (elapsed / estimated_duration) * 100)
                
                self.emit_update('epoch_progress', {
                    'epoch': current_epoch,
                    'total_epochs': total_epochs,
                    'elapsed': elapsed,
                    'progress_estimate': progress_estimate
                })
                
                last_update = current_time
                
            time.sleep(2)
            
            # Stop if epoch should be done (safety timeout)
            if elapsed > 300:  # 5 minutes max per epoch
                break

    def train_model(self, dataset_path, epochs, max_images=500, model_type='cnn', resolution=128):
        """Train the model with real-time updates."""
        try:
            self.emit_update('training_status', {'message': f'Loading {max_images} images for {model_type.upper()} training at {resolution}x{resolution}...'})
            
            if model_type == 'pixel':
                # For pixel model, use different training approach
                self.train_pixel_model_gui(dataset_path, epochs, max_images, resolution)
                return
            
            # CNN model training (existing logic)
            # Load and prepare images
            images_data = self.load_training_images(dataset_path, max_images=max_images, resolution=resolution)
            if len(images_data) == 0:
                self.emit_update('training_error', {'error': 'No valid images found'})
                return
            
            gray_images, rgb_images, image_paths = images_data
            
            # Create model
            self.emit_update('training_status', {'message': f'Creating CNN model for {resolution}x{resolution} resolution...'})
            model = ConvolutionalColorizationModel(input_shape=(resolution, resolution))
            
            # Prepare data
            X = np.expand_dims(gray_images, axis=-1)
            y = rgb_images
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Training loop
            for epoch in range(epochs):
                if not self.training_active:
                    break
                
                self.current_epoch = epoch + 1
                
                # Train one epoch with detailed progress
                self.emit_update('training_status', {
                    'message': f'Starting epoch {self.current_epoch}/{epochs}...'
                })
                
                epoch_start_time = time.time()
                
                # Calculate batches for progress tracking
                batch_size = 4
                total_batches = len(X_train) // batch_size
                
                self.emit_update('training_status', {
                    'message': f'Epoch {self.current_epoch}/{epochs}: Processing {total_batches} batches...'
                })
                
                # Start a progress monitoring thread
                progress_thread = threading.Thread(
                    target=self.monitor_epoch_progress, 
                    args=(epoch_start_time, total_batches, self.current_epoch, epochs)
                )
                progress_thread.daemon = True
                progress_thread.start()
                
                # Create simplified callback
                detailed_callback = DetailedTrainingCallback(
                    self, self.current_epoch, epochs, emit_frequency=max(1, total_batches // 5)
                )
                detailed_callback.total_batches = total_batches
                
                history = model.model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=1,
                    batch_size=batch_size,
                    verbose=1,  # Show progress
                    callbacks=[detailed_callback]
                )
                
                epoch_duration = time.time() - epoch_start_time
                
                # Extract metrics
                loss = history.history['loss'][0]
                mae = history.history['mae'][0]
                val_loss = history.history['val_loss'][0]
                val_mae = history.history['val_mae'][0]
                
                # Update metrics history
                self.metrics_history['epochs'].append(self.current_epoch)
                self.metrics_history['loss'].append(loss)
                self.metrics_history['val_loss'].append(val_loss)
                self.metrics_history['mae'].append(mae)
                self.metrics_history['val_mae'].append(val_mae)
                
                # Calculate training speed
                batches_per_epoch = len(X_train) // 4  # batch_size = 4
                seconds_per_batch = epoch_duration / batches_per_epoch if batches_per_epoch > 0 else 0
                
                # Send updates
                self.emit_update('epoch_complete', {
                    'epoch': self.current_epoch,
                    'total_epochs': epochs,
                    'duration': epoch_duration,
                    'batches_processed': batches_per_epoch,
                    'seconds_per_batch': seconds_per_batch,
                    'metrics': {
                        'loss': loss,
                        'val_loss': val_loss,
                        'mae': mae,
                        'val_mae': val_mae
                    }
                })
                
                # Generate sample prediction every 5 epochs
                if epoch % 5 == 0:
                    sample_idx = np.random.randint(0, len(X_val))
                    self.generate_sample_prediction(
                        model, X_val[sample_idx], y_val[sample_idx], 
                        image_paths[sample_idx] if sample_idx < len(image_paths) else "sample"
                    )
            
            # Save model
            if self.training_active:
                model_path = f"cnn_model_{int(time.time())}.h5"
                model.save_model(model_path)
                self.emit_update('training_complete', {
                    'message': f'Training completed! Model saved as {model_path}',
                    'model_path': model_path
                })
            
        except Exception as e:
            self.emit_update('training_error', {'error': str(e)})
        finally:
            self.training_active = False
    
    def train_pixel_model_gui(self, dataset_path, epochs, max_images, resolution=128):
        """Train pixel-based model with GUI updates."""
        try:
            self.emit_update('training_status', {'message': 'Preparing pixel training data...'})
            
            # Import pixel training functions
            from image_preprocessing import prepare_training_data
            from colorization_model import ColorizationModel
            from sklearn.model_selection import train_test_split
            
            # Prepare pixel-level training data
            self.emit_update('training_status', {'message': 'Extracting pixel features... (this may take a while)'})
            
            # Sample images for pixel training (smaller number due to memory requirements)
            sample_size = min(max_images // 4, 100)  # Much smaller for pixel training
            # Use resolution, but be aware that larger resolutions will use more memory
            pixel_resolution = min(resolution, 256)  # Cap pixel training at 256x256 to prevent memory issues
            X, y = prepare_training_data(dataset_path, target_size=(pixel_resolution, pixel_resolution))
            
            if len(X) == 0:
                self.emit_update('training_error', {'error': 'No training data prepared'})
                return
            
            # Limit data size for GUI training
            if len(X) > 10000:  # Limit to prevent memory issues
                indices = np.random.choice(len(X), 10000, replace=False)
                X = X[indices]
                y = y[indices]
            
            self.emit_update('training_status', {'message': f'Prepared {len(X)} pixel training samples'})
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Create pixel model
            self.emit_update('training_status', {'message': 'Creating pixel model...'})
            model = ColorizationModel(input_dim=X.shape[1])
            
            # Train with progress updates
            batch_size = 1024
            for epoch in range(epochs):
                if not self.training_active:
                    break
                
                self.current_epoch = epoch + 1
                self.emit_update('training_status', {
                    'message': f'Training pixel model - Epoch {self.current_epoch}/{epochs}'
                })
                
                # Train one epoch
                history = model.model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=1,
                    batch_size=batch_size,
                    verbose=0
                )
                
                # Extract metrics
                loss = history.history['loss'][0]
                mae = history.history['mae'][0]
                val_loss = history.history['val_loss'][0]
                val_mae = history.history['val_mae'][0]
                
                # Update metrics
                self.metrics_history['epochs'].append(self.current_epoch)
                self.metrics_history['loss'].append(loss)
                self.metrics_history['val_loss'].append(val_loss)
                self.metrics_history['mae'].append(mae)
                self.metrics_history['val_mae'].append(val_mae)
                
                # Send updates
                self.emit_update('epoch_complete', {
                    'epoch': self.current_epoch,
                    'total_epochs': epochs,
                    'duration': 30,  # Approximate duration
                    'batches_processed': len(X_train) // batch_size,
                    'seconds_per_batch': 0.1,
                    'metrics': {
                        'loss': loss,
                        'val_loss': val_loss,
                        'mae': mae,
                        'val_mae': val_mae
                    }
                })
            
            # Save model
            if self.training_active:
                model_path = f"pixel_model_{int(time.time())}.h5"
                model.save_model(model_path)
                self.emit_update('training_complete', {
                    'message': f'Pixel model training completed! Model saved as {model_path}',
                    'model_path': model_path
                })
            
        except Exception as e:
            self.emit_update('training_error', {'error': f'Pixel training error: {str(e)}'})
            print(f"Pixel training error: {e}")
    
    def load_training_images(self, dataset_path, max_images=500, resolution=128):
        """Load training images with progress updates."""
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [f for f in os.listdir(dataset_path) 
                      if any(f.lower().endswith(ext) for ext in valid_extensions)]
        
        if len(image_files) == 0:
            return []
        
        # Sample files to avoid memory issues
        import random
        sampled_files = random.sample(image_files, min(max_images, len(image_files)))
        
        gray_images = []
        rgb_images = []
        image_paths = []
        
        for i, filename in enumerate(sampled_files):
            if not self.training_active:
                break
            
            image_path = os.path.join(dataset_path, filename)
            
            try:
                rgb_image, gray_image = load_and_preprocess_image(image_path, (resolution, resolution))
                gray_images.append(gray_image)
                rgb_images.append(rgb_image)
                image_paths.append(filename)
                
                # Send progress update
                if i % 50 == 0:
                    progress = (i / len(sampled_files)) * 100
                    self.emit_update('loading_progress', {
                        'progress': progress,
                        'message': f'Loading images: {i}/{len(sampled_files)}'
                    })
                    
                    # Show current image
                    self.emit_update('current_image', {
                        'filename': filename,
                        'original': self.image_to_base64(rgb_image),
                        'grayscale': self.image_to_base64(gray_image)
                    })
                
            except Exception as e:
                continue
        
        return np.array(gray_images), np.array(rgb_images), image_paths
    
    def generate_sample_prediction(self, model, gray_input, rgb_true, filename):
        """Generate and send a sample prediction."""
        try:
            # Make prediction
            gray_batch = np.expand_dims(gray_input, 0)
            predicted = model.model.predict(gray_batch, verbose=0)[0]
            
            # Convert to base64 for web display
            self.emit_update('prediction_sample', {
                'filename': filename,
                'original': self.image_to_base64(rgb_true),
                'grayscale': self.image_to_base64(gray_input.squeeze()),
                'predicted': self.image_to_base64(predicted)
            })
        except Exception as e:
            print(f"Error generating prediction sample: {e}")
    
    def image_to_base64(self, image_array):
        """Convert numpy image array to base64 string."""
        try:
            # Ensure image is in correct format
            if len(image_array.shape) == 2:  # Grayscale
                image_array = np.stack([image_array] * 3, axis=-1)
            
            # Convert to uint8
            image_uint8 = (np.clip(image_array, 0, 1) * 255).astype(np.uint8)
            
            # Create PIL image and convert to base64
            pil_image = Image.fromarray(image_uint8)
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')
            buffer.seek(0)
            
            image_base64 = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/png;base64,{image_base64}"
        except Exception as e:
            return ""
    
    def run(self, host='127.0.0.1', port=8080, debug=False):
        """Run the web server."""
        print(f"Starting training monitor at http://{host}:{port}")
        self.socketio.run(self.app, host=host, port=port, debug=debug)

def create_html_template():
    """Create the HTML template for the web interface."""
    template_dir = "templates"
    if not os.path.exists(template_dir):
        os.makedirs(template_dir)
    
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Colorization Training Monitor</title>
    <script src="https://cdn.socket.io/4.0.0/socket.io.min.js"></script>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { text-align: center; color: #333; margin-bottom: 30px; }
        .controls { background: #f8f9fa; padding: 20px; border-radius: 5px; margin-bottom: 20px; }
        .control-group { margin-bottom: 15px; }
        .control-group label { display: inline-block; width: 120px; font-weight: bold; }
        .control-group input, .control-group select { padding: 8px; border: 1px solid #ddd; border-radius: 4px; }
        .control-group input[type="range"] { padding: 0; height: 25px; }
        .control-group span { font-weight: bold; color: #007bff; }
        .model-type-info, .resolution-info { font-size: 12px; color: #666; margin-top: 5px; font-style: italic; }
        .button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; margin: 5px; }
        .button:hover { background: #0056b3; }
        .button:disabled { background: #6c757d; cursor: not-allowed; }
        .progress-section { margin-bottom: 30px; }
        .progress-bar { width: 100%; height: 20px; background: #e9ecef; border-radius: 10px; overflow: hidden; margin: 10px 0; }
        .progress-fill { height: 100%; background: #28a745; width: 0%; transition: width 0.3s; }
        .status { padding: 10px; background: #d4edda; border: 1px solid #c3e6cb; border-radius: 4px; margin: 10px 0; }
        .error { background: #f8d7da; border: 1px solid #f5c6cb; }
        .images-section { display: flex; gap: 20px; margin-bottom: 30px; }
        .image-container { flex: 1; text-align: center; }
        .image-container h3 { margin: 10px 0; color: #333; }
        .image-container img { max-width: 100%; height: 200px; object-fit: contain; border: 1px solid #ddd; border-radius: 4px; }
        .metrics { display: flex; gap: 20px; margin-bottom: 20px; }
        .metric { flex: 1; text-align: center; padding: 15px; background: #f8f9fa; border-radius: 5px; }
        .metric-value { font-size: 24px; font-weight: bold; color: #007bff; }
        .metric-label { font-size: 14px; color: #666; }
        #status-log { height: 150px; overflow-y: auto; border: 1px solid #ddd; padding: 10px; background: #f8f9fa; font-family: monospace; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎨 AI Image Colorization Training Monitor</h1>
            <p>Real-time training progress with live image previews</p>
        </div>
        
        <div class="controls">
            <div class="control-group">
                <label>Dataset Path:</label>
                <input type="text" id="dataset-path" value="landmark_training_images" style="width: 300px;">
            </div>
            <div class="control-group">
                <label>Epochs:</label>
                <input type="number" id="epochs" value="20" min="1" max="200">
            </div>
            <div class="control-group">
                <label>Images to Process:</label>
                <input type="range" id="image-count" min="50" max="2000" value="500" step="50" style="width: 200px;">
                <span id="image-count-value">500</span> images
            </div>
            <div class="control-group">
                <label>Model Type:</label>
                <select id="model-type" style="width: 150px;">
                    <option value="cnn" selected>CNN (Recommended)</option>
                    <option value="pixel">Pixel-based</option>
                </select>
                <div class="model-type-info" id="model-type-info">CNN: Faster training, better spatial understanding</div>
            </div>
            <div class="control-group">
                <label>Training Resolution:</label>
                <select id="image-resolution" style="width: 180px;">
                    <option value="64">64x64 (Fast, Low Quality)</option>
                    <option value="128" selected>128x128 (Balanced)</option>
                    <option value="256">256x256 (High Quality, Slow)</option>
                    <option value="512">512x512 (Ultra Quality, Very Slow)</option>
                </select>
                <div class="resolution-info" id="resolution-info">Higher resolution = better quality but much slower training</div>
            </div>
            <div class="control-group">
                <button class="button" onclick="startTraining()" id="start-btn">Start Training</button>
                <button class="button" onclick="stopTraining()" id="stop-btn" disabled>Stop Training</button>
            </div>
        </div>
        
        <div class="progress-section">
            <h3>Training Progress</h3>
            <div id="epoch-info">Epoch: 0/0</div>
            <div class="progress-bar">
                <div class="progress-fill" id="progress-fill"></div>
            </div>
            <div id="status-message" class="status">Ready to start training</div>
        </div>
        
        <div class="metrics">
            <div class="metric">
                <div class="metric-value" id="loss-value">-</div>
                <div class="metric-label">Training Loss</div>
            </div>
            <div class="metric">
                <div class="metric-value" id="val-loss-value">-</div>
                <div class="metric-label">Validation Loss</div>
            </div>
            <div class="metric">
                <div class="metric-value" id="mae-value">-</div>
                <div class="metric-label">Training MAE</div>
            </div>
            <div class="metric">
                <div class="metric-value" id="val-mae-value">-</div>
                <div class="metric-label">Validation MAE</div>
            </div>
        </div>
        
        <div class="images-section">
            <div class="image-container">
                <h3>Original</h3>
                <img id="original-img" src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='150'%3E%3Crect width='100%25' height='100%25' fill='%23f0f0f0'/%3E%3Ctext x='50%25' y='50%25' text-anchor='middle' dy='.3em'%3EWaiting for training%3C/text%3E%3C/svg%3E" alt="Original">
            </div>
            <div class="image-container">
                <h3>Grayscale</h3>
                <img id="grayscale-img" src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='150'%3E%3Crect width='100%25' height='100%25' fill='%23f0f0f0'/%3E%3Ctext x='50%25' y='50%25' text-anchor='middle' dy='.3em'%3EWaiting for training%3C/text%3E%3C/svg%3E" alt="Grayscale">
            </div>
            <div class="image-container">
                <h3>AI Prediction</h3>
                <img id="predicted-img" src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='200' height='150'%3E%3Crect width='100%25' height='100%25' fill='%23f0f0f0'/%3E%3Ctext x='50%25' y='50%25' text-anchor='middle' dy='.3em'%3EWaiting for training%3C/text%3E%3C/svg%3E" alt="Predicted">
            </div>
        </div>
        
        <div>
            <h3>Status Log</h3>
            <div id="status-log"></div>
        </div>
    </div>
    
    <script>
        const socket = io();
        let trainingActive = false;
        
        function addLogMessage(message, isError = false) {
            const log = document.getElementById('status-log');
            const timestamp = new Date().toLocaleTimeString();
            const logEntry = document.createElement('div');
            logEntry.innerHTML = `[${timestamp}] ${message}`;
            if (isError) logEntry.style.color = 'red';
            log.appendChild(logEntry);
            log.scrollTop = log.scrollHeight;
        }
        
        function updateUI(active) {
            trainingActive = active;
            document.getElementById('start-btn').disabled = active;
            document.getElementById('stop-btn').disabled = !active;
            document.getElementById('dataset-path').disabled = active;
            document.getElementById('epochs').disabled = active;
            document.getElementById('image-count').disabled = active;
            document.getElementById('model-type').disabled = active;
            document.getElementById('image-resolution').disabled = active;
        }
        
        // Update image count display when slider changes
        document.getElementById('image-count').addEventListener('input', function() {
            document.getElementById('image-count-value').textContent = this.value;
        });
        
        // Update model type info when selection changes
        document.getElementById('model-type').addEventListener('change', function() {
            const modelInfo = document.getElementById('model-type-info');
            if (this.value === 'cnn') {
                modelInfo.textContent = 'CNN: Faster training, better spatial understanding';
                modelInfo.style.color = '#28a745';
            } else {
                modelInfo.textContent = 'Pixel: Detailed pixel-level analysis (slower but more precise)';
                modelInfo.style.color = '#ffc107';
            }
        });
        
        // Update resolution info when selection changes
        document.getElementById('image-resolution').addEventListener('change', function() {
            const resolutionInfo = document.getElementById('resolution-info');
            const resolution = this.value;
            const modelType = document.getElementById('model-type').value;
            
            let message = '';
            let color = '#666';
            
            if (resolution === '64') {
                message = 'Fast training (~1-2s per step), basic quality';
                color = '#28a745';
            } else if (resolution === '128') {
                message = 'Balanced training (~2-3s per step), good quality';
                color = '#007bff';
            } else if (resolution === '256') {
                message = 'Slow training (~5-8s per step), high quality';
                color = '#ffc107';
            } else if (resolution === '512') {
                message = 'Very slow training (~15-30s per step), ultra quality';
                color = '#dc3545';
            }
            
            if (modelType === 'pixel' && parseInt(resolution) > 128) {
                message += ' (Warning: Pixel model may be very slow at this resolution!)';
                color = '#dc3545';
            }
            
            resolutionInfo.textContent = message;
            resolutionInfo.style.color = color;
        });
        
        function startTraining() {
            const datasetPath = document.getElementById('dataset-path').value;
            const epochs = parseInt(document.getElementById('epochs').value);
            const imageCount = parseInt(document.getElementById('image-count').value);
            const modelType = document.getElementById('model-type').value;
            const resolution = parseInt(document.getElementById('image-resolution').value);
            
            fetch('/api/start_training', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    dataset_path: datasetPath, 
                    epochs: epochs,
                    max_images: imageCount,
                    model_type: modelType,
                    resolution: resolution
                })
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    addLogMessage(`Error: ${data.error}`, true);
                } else {
                    addLogMessage('Training started successfully');
                    updateUI(true);
                }
            });
        }
        
        function stopTraining() {
            fetch('/api/stop_training', { method: 'POST' })
            .then(response => response.json())
            .then(data => {
                addLogMessage('Training stopped');
                updateUI(false);
            });
        }
        
        // Socket event handlers
        socket.on('training_status', function(data) {
            document.getElementById('status-message').textContent = data.message;
            addLogMessage(data.message);
        });
        
        socket.on('epoch_complete', function(data) {
            const progress = (data.epoch / data.total_epochs) * 100;
            document.getElementById('progress-fill').style.width = progress + '%';
            document.getElementById('epoch-info').textContent = `Epoch: ${data.epoch}/${data.total_epochs}`;
            
            document.getElementById('loss-value').textContent = data.metrics.loss.toFixed(4);
            document.getElementById('val-loss-value').textContent = data.metrics.val_loss.toFixed(4);
            document.getElementById('mae-value').textContent = data.metrics.mae.toFixed(4);
            document.getElementById('val-mae-value').textContent = data.metrics.val_mae.toFixed(4);
            
            const timeMsg = data.duration ? ` (${data.duration.toFixed(1)}s, ${data.batches_processed} batches)` : '';
            addLogMessage(`Epoch ${data.epoch} completed - Loss: ${data.metrics.loss.toFixed(4)}${timeMsg}`);
        });
        
        socket.on('batch_progress', function(data) {
            const batchProgress = data.progress.toFixed(1);
            const eta = data.eta.toFixed(0);
            addLogMessage(`Epoch ${data.epoch}: Batch ${data.batch}/${data.total_batches} (${batchProgress}%) - ETA: ${eta}s`);
        });
        
        socket.on('epoch_progress', function(data) {
            const elapsed = data.elapsed.toFixed(0);
            addLogMessage(`Epoch ${data.epoch}: Training in progress... (${elapsed}s elapsed)`);
        });
        
        socket.on('current_image', function(data) {
            if (data.original) document.getElementById('original-img').src = data.original;
            if (data.grayscale) document.getElementById('grayscale-img').src = data.grayscale;
            addLogMessage(`Processing: ${data.filename}`);
        });
        
        socket.on('prediction_sample', function(data) {
            if (data.original) document.getElementById('original-img').src = data.original;
            if (data.grayscale) document.getElementById('grayscale-img').src = data.grayscale;
            if (data.predicted) document.getElementById('predicted-img').src = data.predicted;
            addLogMessage(`Generated prediction for: ${data.filename}`);
        });
        
        socket.on('training_complete', function(data) {
            addLogMessage(`Training completed! ${data.message}`);
            updateUI(false);
            document.getElementById('status-message').textContent = data.message;
            document.getElementById('status-message').className = 'status';
        });
        
        socket.on('training_error', function(data) {
            addLogMessage(`Error: ${data.error}`, true);
            updateUI(false);
            document.getElementById('status-message').textContent = `Error: ${data.error}`;
            document.getElementById('status-message').className = 'status error';
        });
        
        socket.on('loading_progress', function(data) {
            const progress = data.progress;
            document.getElementById('progress-fill').style.width = progress + '%';
            document.getElementById('status-message').textContent = data.message;
        });
        
        // Initial page load
        addLogMessage('Web training monitor ready');
    </script>
</body>
</html>'''
    
    with open(os.path.join(template_dir, 'training_monitor.html'), 'w') as f:
        f.write(html_content)

def main():
    """Main function to run the web training monitor."""
    try:
        # Create HTML template
        create_html_template()
        
        # Create and run monitor
        monitor = WebTrainingMonitor()
        monitor.run(host='0.0.0.0', port=8080)
        
    except ImportError as e:
        print(f"Error: {e}")
        print("Please install Flask: pip install flask flask-socketio")
    except Exception as e:
        print(f"Error starting web monitor: {e}")

if __name__ == "__main__":
    main()