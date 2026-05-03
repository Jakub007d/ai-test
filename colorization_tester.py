#!/usr/bin/env python3
"""
Colorization Tester Web Interface

A Flask-based web interface to test trained colorization models on any image.
Upload images and see real-time colorization results.
"""

try:
    from flask import Flask, render_template, request, jsonify, send_file
    from werkzeug.utils import secure_filename
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

import os
import glob
import base64
import io
import time
from PIL import Image
import numpy as np
import cv2
from pathlib import Path

from image_preprocessing import load_and_preprocess_image, rgb_to_grayscale
from colorization_model import ConvolutionalColorizationModel
from colorize_image import colorize_with_cnn_model, colorize_with_pixel_model
from tensorflow import keras
import tensorflow as tf

class ColorizationTester:
    def __init__(self):
        if not FLASK_AVAILABLE:
            raise ImportError("Flask is required for web interface. Install with: pip install flask")
        
        self.app = Flask(__name__)
        self.app.config['SECRET_KEY'] = 'colorization_tester'
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
        
        # Create upload directory
        self.upload_dir = Path("uploads")
        self.upload_dir.mkdir(exist_ok=True)
        
        # Create results directory
        self.results_dir = Path("results")
        self.results_dir.mkdir(exist_ok=True)
        
        self.setup_routes()
    
    def setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route('/')
        def index():
            return render_template('colorization_tester.html')
        
        @self.app.route('/api/get_models')
        def get_models():
            """Get list of available trained models."""
            model_files = []
            
            # Look for .h5 model files
            for model_path in glob.glob("*.h5"):
                model_info = {
                    'filename': model_path,
                    'name': os.path.basename(model_path),
                    'size': os.path.getsize(model_path),
                    'modified': os.path.getmtime(model_path)
                }
                model_files.append(model_info)
            
            # Sort by modification time (newest first)
            model_files.sort(key=lambda x: x['modified'], reverse=True)
            
            return jsonify(model_files)
        
        @self.app.route('/api/upload_image', methods=['POST'])
        def upload_image():
            """Handle image upload."""
            if 'image' not in request.files:
                return jsonify({'error': 'No image file provided'})
            
            file = request.files['image']
            if file.filename == '':
                return jsonify({'error': 'No file selected'})
            
            if file and self.allowed_file(file.filename):
                filename = secure_filename(file.filename)
                timestamp = int(time.time())
                filename = f"{timestamp}_{filename}"
                filepath = self.upload_dir / filename
                
                try:
                    file.save(filepath)
                    
                    # Check if image is already grayscale
                    is_grayscale = self.is_image_grayscale(filepath)
                    
                    if is_grayscale:
                        # If already grayscale, use same image for both
                        grayscale_url = f'/uploads/{filename}'
                        message = 'Grayscale image uploaded successfully'
                    else:
                        # Convert to grayscale preview
                        grayscale_path = self.create_grayscale_preview(filepath)
                        grayscale_url = f'/uploads/gray_{filename}'
                        message = 'Color image uploaded successfully'
                    
                    return jsonify({
                        'success': True,
                        'filename': filename,
                        'original_url': f'/uploads/{filename}',
                        'grayscale_url': grayscale_url,
                        'is_grayscale': is_grayscale,
                        'message': message
                    })
                    
                except Exception as e:
                    return jsonify({'error': f'Error processing image: {str(e)}'})
            
            return jsonify({'error': 'Invalid file type. Please upload JPG, PNG, or similar image files.'})
        
        @self.app.route('/api/colorize', methods=['POST'])
        def colorize_image():
            """Colorize the uploaded image with selected model."""
            data = request.json
            image_filename = data.get('image_filename')
            model_filename = data.get('model_filename')
            model_type = data.get('model_type', 'cnn')
            output_resolution = data.get('output_resolution', 256)
            
            if not image_filename or not model_filename:
                return jsonify({'error': 'Missing image or model filename'})
            
            image_path = self.upload_dir / image_filename
            if not image_path.exists():
                return jsonify({'error': 'Image file not found'})
            
            if not os.path.exists(model_filename):
                return jsonify({'error': 'Model file not found'})
            
            try:
                # Process the image
                start_time = time.time()
                
                target_size = (output_resolution, output_resolution)
                gray_image = self.load_image_as_grayscale(image_path, target_size)
                colorized = self.colorize_with_fixed_model(gray_image, model_filename, target_size)
                
                processing_time = time.time() - start_time
                
                # Save result
                result_filename = f"colorized_{int(time.time())}_{image_filename}"
                result_path = self.results_dir / result_filename
                
                # Convert result to PIL and save
                colorized_uint8 = (np.clip(colorized, 0, 1) * 255).astype(np.uint8)
                result_image = Image.fromarray(colorized_uint8)
                result_image.save(result_path)
                
                return jsonify({
                    'success': True,
                    'result_url': f'/results/{result_filename}',
                    'processing_time': round(processing_time, 2),
                    'message': f'Colorization completed in {processing_time:.2f} seconds'
                })
                
            except Exception as e:
                return jsonify({'error': f'Error during colorization: {str(e)}'})
        
        @self.app.route('/uploads/<filename>')
        def uploaded_file(filename):
            """Serve uploaded files."""
            return send_file(self.upload_dir / filename)
        
        @self.app.route('/results/<filename>')
        def result_file(filename):
            """Serve result files."""
            return send_file(self.results_dir / filename)
    
    def allowed_file(self, filename):
        """Check if file type is allowed."""
        allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
        return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions
    
    def create_grayscale_preview(self, image_path):
        """Create grayscale version of uploaded image."""
        try:
            # Load and convert to grayscale
            image = Image.open(image_path)
            grayscale = image.convert('L')
            
            # Save grayscale version
            gray_filename = f"gray_{os.path.basename(image_path)}"
            gray_path = self.upload_dir / gray_filename
            grayscale.save(gray_path)
            
            return gray_path
            
        except Exception as e:
            print(f"Error creating grayscale preview: {e}")
            return None
    
    def colorize_with_fixed_model(self, gray_image, model_path, target_size=None):
        """Colorize image with fixed Keras model loading and post-processing."""
        try:
            # Load model with custom objects to handle metrics issue
            model = keras.models.load_model(model_path, compile=False)
            
            # Recompile with standard metrics
            model.compile(
                optimizer='adam',
                loss='mse',
                metrics=['mae']
            )
            
            # Prepare input
            if len(gray_image.shape) == 2:
                gray_input = np.expand_dims(np.expand_dims(gray_image, axis=-1), axis=0)
            else:
                gray_input = np.expand_dims(gray_image, axis=0)
            
            # Predict
            prediction = model.predict(gray_input, verbose=0)[0]
            
            # Post-processing improvements
            prediction = self.enhance_colorization(prediction, gray_image)
            
            return prediction
            
        except Exception as e:
            print(f"Error in colorization: {e}")
            raise e
    
    def enhance_colorization(self, colored_image, gray_image):
        """Enhance colorization quality with post-processing."""
        # Ensure proper range [0, 1]
        colored_image = np.clip(colored_image, 0, 1)
        
        # Convert grayscale to 3-channel for blending
        if len(gray_image.shape) == 2:
            gray_3ch = np.stack([gray_image, gray_image, gray_image], axis=-1)
        else:
            gray_3ch = gray_image
        
        # Preserve luminance by blending with original grayscale
        # This helps maintain proper brightness and contrast
        luminance_weight = 0.15
        enhanced = colored_image * (1 - luminance_weight) + gray_3ch * luminance_weight
        
        # Enhance saturation slightly
        # Convert to HSV for saturation adjustment
        enhanced_uint8 = (enhanced * 255).astype(np.uint8)
        enhanced_hsv = cv2.cvtColor(enhanced_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
        
        # Increase saturation by 20%
        enhanced_hsv[:, :, 1] = np.clip(enhanced_hsv[:, :, 1] * 1.2, 0, 255)
        
        # Convert back to RGB
        enhanced_rgb = cv2.cvtColor(enhanced_hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        enhanced = enhanced_rgb.astype(np.float32) / 255.0
        
        # Apply slight sharpening
        enhanced = self.apply_sharpening(enhanced)
        
        return np.clip(enhanced, 0, 1)
    
    def apply_sharpening(self, image):
        """Apply subtle sharpening to enhance details."""
        # Convert to uint8 for OpenCV operations
        img_uint8 = (image * 255).astype(np.uint8)
        
        # Create sharpening kernel
        kernel = np.array([[-0.1, -0.1, -0.1],
                          [-0.1,  1.8, -0.1],
                          [-0.1, -0.1, -0.1]])
        
        # Apply sharpening
        sharpened = cv2.filter2D(img_uint8, -1, kernel)
        
        # Blend with original (subtle effect)
        blend_ratio = 0.3
        result = cv2.addWeighted(img_uint8, 1-blend_ratio, sharpened, blend_ratio, 0)
        
        return result.astype(np.float32) / 255.0

    def is_image_grayscale(self, image_path):
        """Check if image is already grayscale."""
        try:
            image = Image.open(image_path)
            
            # If image mode is 'L' or 'LA', it's grayscale
            if image.mode in ('L', 'LA'):
                return True
                
            # For RGB images, check if all channels are identical
            if image.mode in ('RGB', 'RGBA'):
                # Convert to numpy array
                img_array = np.array(image)
                if len(img_array.shape) == 3:
                    # Check if R, G, B channels are identical
                    r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
                    return np.array_equal(r, g) and np.array_equal(g, b)
            
            return False
        except Exception:
            return False

    def load_image_as_grayscale(self, image_path, target_size):
        """Load image and convert to grayscale for processing."""
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Store original size for later upscaling
        self.original_size = image.shape[:2]
        
        # Use target_size as the model input size - this should match what the model was trained on
        model_input_size = target_size
        
        # Resize to model input size with better interpolation
        image = cv2.resize(image, model_input_size, interpolation=cv2.INTER_LANCZOS4)
        image = image.astype(np.float32) / 255.0
        
        gray_image = rgb_to_grayscale(image)
        return gray_image
    
    def run(self, host='127.0.0.1', port=8081, debug=False):
        """Run the web server."""
        print(f"Starting colorization tester at http://{host}:{port}")
        self.app.run(host=host, port=port, debug=debug)

def create_tester_html():
    """Create the HTML template for the colorization tester."""
    template_dir = "templates"
    if not os.path.exists(template_dir):
        os.makedirs(template_dir)
    
    html_content = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Colorization Model Tester</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { text-align: center; color: #333; margin-bottom: 30px; }
        .controls { background: #f8f9fa; padding: 25px; border-radius: 8px; margin-bottom: 25px; }
        .control-group { margin-bottom: 20px; }
        .control-group label { display: block; margin-bottom: 8px; font-weight: bold; color: #333; }
        .control-group select, .control-group input[type="file"] { 
            padding: 10px; border: 2px solid #ddd; border-radius: 6px; width: 100%; max-width: 400px;
            font-size: 14px; background: white;
        }
        .control-group select:focus, .control-group input[type="file"]:focus { 
            border-color: #007bff; outline: none; box-shadow: 0 0 0 3px rgba(0,123,255,0.1);
        }
        .button { 
            background: #007bff; color: white; padding: 12px 24px; border: none; border-radius: 6px; 
            cursor: pointer; font-size: 16px; font-weight: bold; margin: 8px; transition: all 0.2s;
        }
        .button:hover { background: #0056b3; transform: translateY(-1px); }
        .button:disabled { background: #6c757d; cursor: not-allowed; transform: none; }
        .button.success { background: #28a745; }
        .button.success:hover { background: #218838; }
        .upload-area { 
            border: 3px dashed #007bff; border-radius: 10px; padding: 40px; text-align: center; 
            margin: 20px 0; background: #f8f9ff; transition: all 0.2s;
        }
        .upload-area:hover { border-color: #0056b3; background: #f0f8ff; }
        .upload-area.dragover { border-color: #28a745; background: #f0fff0; }
        .images-section { display: flex; gap: 25px; margin: 30px 0; flex-wrap: wrap; }
        .image-container { 
            flex: 1; min-width: 300px; text-align: center; background: #f8f9fa; 
            padding: 20px; border-radius: 10px; border: 1px solid #e9ecef;
        }
        .image-container h3 { margin: 0 0 15px 0; color: #333; font-size: 18px; }
        .image-container img { 
            max-width: 100%; height: 250px; object-fit: contain; border: 2px solid #ddd; 
            border-radius: 8px; background: white; box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        .status { 
            padding: 15px; margin: 15px 0; border-radius: 6px; font-weight: bold;
            background: #d4edda; border: 1px solid #c3e6cb; color: #155724;
        }
        .status.error { background: #f8d7da; border: 1px solid #f5c6cb; color: #721c24; }
        .status.info { background: #d1ecf1; border: 1px solid #bee5eb; color: #0c5460; }
        .processing { text-align: center; padding: 20px; }
        .spinner { 
            border: 4px solid #f3f3f3; border-top: 4px solid #007bff; border-radius: 50%; 
            width: 40px; height: 40px; animation: spin 1s linear infinite; margin: 10px auto;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .model-info { font-size: 12px; color: #666; margin-top: 10px; }
        .resolution-info { font-size: 12px; color: #666; margin-top: 5px; font-style: italic; }
        .download-btn { 
            background: #28a745; margin-top: 10px; padding: 8px 16px; font-size: 14px;
            text-decoration: none; color: white; border-radius: 4px; display: inline-block;
        }
        .download-btn:hover { background: #218838; text-decoration: none; color: white; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎨 AI Colorization Model Tester</h1>
            <p>Upload any image and test your trained colorization models</p>
        </div>
        
        <div class="controls">
            <div class="control-group">
                <label for="model-select">Select Trained Model:</label>
                <select id="model-select">
                    <option value="">Loading models...</option>
                </select>
                <div class="model-info" id="model-info"></div>
            </div>
            
            <div class="control-group">
                <label for="image-upload">Upload Image to Colorize:</label>
                <input type="file" id="image-upload" accept="image/*">
            </div>
            
            <div class="control-group">
                <label for="output-resolution">Output Resolution:</label>
                <select id="output-resolution" style="width: 180px;">
                    <option value="128">128x128 (Fast)</option>
                    <option value="256" selected>256x256 (Balanced)</option>
                    <option value="512">512x512 (High Quality)</option>
                    <option value="1024">1024x1024 (Ultra Quality)</option>
                </select>
                <div class="resolution-info" id="output-resolution-info">Higher resolution = better quality but slower processing</div>
            </div>
            
            <div class="upload-area" id="upload-area">
                <p>📁 Drag & drop an image here, or click "Choose File" above</p>
                <p>Supports: JPG, PNG, GIF, BMP, TIFF</p>
            </div>
            
            <button class="button" id="colorize-btn" onclick="colorizeImage()" disabled>
                🎨 Colorize Image
            </button>
        </div>
        
        <div id="status-area"></div>
        
        <div class="images-section" id="images-section" style="display: none;">
            <div class="image-container">
                <h3>📷 Original Image</h3>
                <img id="original-img" src="" alt="Original">
            </div>
            <div class="image-container">
                <h3>⚫ Grayscale Version</h3>
                <img id="grayscale-img" src="" alt="Grayscale">
            </div>
            <div class="image-container">
                <h3>🌈 AI Colorized Result</h3>
                <img id="result-img" src="" alt="Colorized Result">
                <div id="result-actions"></div>
            </div>
        </div>
    </div>
    
    <script>
        let uploadedImageData = null;
        let models = [];
        
        function showStatus(message, type = 'info') {
            const statusArea = document.getElementById('status-area');
            statusArea.innerHTML = `<div class="status ${type}">${message}</div>`;
        }
        
        function showProcessing(message) {
            const statusArea = document.getElementById('status-area');
            statusArea.innerHTML = `
                <div class="processing">
                    <div class="spinner"></div>
                    <p><strong>${message}</strong></p>
                </div>
            `;
        }
        
        // Load available models
        function loadModels() {
            fetch('/api/get_models')
                .then(response => response.json())
                .then(data => {
                    models = data;
                    const select = document.getElementById('model-select');
                    select.innerHTML = '';
                    
                    if (data.length === 0) {
                        select.innerHTML = '<option value="">No trained models found</option>';
                        showStatus('No trained models found. Please train a model first.', 'error');
                    } else {
                        select.innerHTML = '<option value="">Choose a model...</option>';
                        data.forEach(model => {
                            const option = document.createElement('option');
                            option.value = model.filename;
                            option.textContent = model.name;
                            select.appendChild(option);
                        });
                        showStatus(`Found ${data.length} trained model(s). Select one and upload an image to test.`);
                    }
                })
                .catch(error => {
                    console.error('Error loading models:', error);
                    showStatus('Error loading models. Please check the server.', 'error');
                });
        }
        
        // Update output resolution info when selection changes
        document.getElementById('output-resolution').addEventListener('change', function() {
            const resolutionInfo = document.getElementById('output-resolution-info');
            const resolution = this.value;
            
            let message = '';
            let color = '#666';
            
            if (resolution === '128') {
                message = 'Fast processing (~1-2s), good for preview';
                color = '#28a745';
            } else if (resolution === '256') {
                message = 'Balanced processing (~2-4s), good quality';
                color = '#007bff';
            } else if (resolution === '512') {
                message = 'Slower processing (~5-10s), high quality';
                color = '#ffc107';
            } else if (resolution === '1024') {
                message = 'Very slow processing (~15-30s), ultra quality';
                color = '#dc3545';
            }
            
            resolutionInfo.textContent = message;
            resolutionInfo.style.color = color;
        });
        
        // Update model info when selection changes
        document.getElementById('model-select').addEventListener('change', function() {
            const modelInfo = document.getElementById('model-info');
            const selectedModel = models.find(m => m.filename === this.value);
            
            if (selectedModel) {
                const date = new Date(selectedModel.modified * 1000);
                const size = (selectedModel.size / (1024 * 1024)).toFixed(1);
                modelInfo.innerHTML = `Model size: ${size} MB | Created: ${date.toLocaleDateString()} ${date.toLocaleTimeString()}`;
            } else {
                modelInfo.innerHTML = '';
            }
            
            updateColorizeButton();
        });
        
        // Handle file upload
        document.getElementById('image-upload').addEventListener('change', handleFileSelect);
        
        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (file) {
                uploadImage(file);
            }
        }
        
        // Drag and drop functionality
        const uploadArea = document.getElementById('upload-area');
        
        uploadArea.addEventListener('dragover', function(e) {
            e.preventDefault();
            this.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', function(e) {
            e.preventDefault();
            this.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', function(e) {
            e.preventDefault();
            this.classList.remove('dragover');
            
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                uploadImage(files[0]);
            }
        });
        
        function uploadImage(file) {
            showProcessing('Uploading image...');
            
            const formData = new FormData();
            formData.append('image', file);
            
            fetch('/api/upload_image', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    uploadedImageData = data;
                    showImages(data);
                    showStatus(data.message);
                    updateColorizeButton();
                } else {
                    showStatus(data.error || 'Upload failed', 'error');
                }
            })
            .catch(error => {
                console.error('Upload error:', error);
                showStatus('Error uploading image', 'error');
            });
        }
        
        function showImages(data) {
            document.getElementById('original-img').src = data.original_url;
            document.getElementById('grayscale-img').src = data.grayscale_url;
            document.getElementById('result-img').src = '';
            document.getElementById('result-actions').innerHTML = '';
            document.getElementById('images-section').style.display = 'flex';
            
            // Update labels based on whether image is grayscale
            if (data.is_grayscale) {
                document.querySelector('.image-container h3').textContent = '⚫ Grayscale Original';
            } else {
                document.querySelector('.image-container h3').textContent = '📷 Original Image';
            }
        }
        
        function updateColorizeButton() {
            const btn = document.getElementById('colorize-btn');
            const hasModel = document.getElementById('model-select').value !== '';
            const hasImage = uploadedImageData !== null;
            
            btn.disabled = !hasModel || !hasImage;
            
            if (hasModel && hasImage) {
                btn.textContent = '🎨 Colorize Image';
                btn.className = 'button';
            }
        }
        
        function colorizeImage() {
            const modelFilename = document.getElementById('model-select').value;
            const outputResolution = parseInt(document.getElementById('output-resolution').value);
            
            if (!modelFilename || !uploadedImageData) {
                showStatus('Please select a model and upload an image first.', 'error');
                return;
            }
            
            showProcessing('Colorizing image with AI model...');
            
            const requestData = {
                image_filename: uploadedImageData.filename,
                model_filename: modelFilename,
                model_type: 'cnn',  // Default to CNN
                output_resolution: outputResolution
            };
            
            fetch('/api/colorize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(requestData)
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    document.getElementById('result-img').src = data.result_url;
                    document.getElementById('result-actions').innerHTML = `
                        <a href="${data.result_url}" class="download-btn" download>
                            📥 Download Result
                        </a>
                    `;
                    showStatus(`${data.message}`, 'info');
                } else {
                    showStatus(data.error || 'Colorization failed', 'error');
                }
            })
            .catch(error => {
                console.error('Colorization error:', error);
                showStatus('Error during colorization', 'error');
            });
        }
        
        // Load models when page loads
        document.addEventListener('DOMContentLoaded', loadModels);
    </script>
</body>
</html>'''
    
    with open(os.path.join(template_dir, 'colorization_tester.html'), 'w') as f:
        f.write(html_content)

def main():
    """Main function to run the colorization tester."""
    try:
        # Create HTML template
        create_tester_html()
        
        # Create and run tester
        tester = ColorizationTester()
        tester.run(host='0.0.0.0', port=8081)
        
    except ImportError as e:
        print(f"Error: {e}")
        print("Flask is already installed based on your training GUI.")
    except Exception as e:
        print(f"Error starting colorization tester: {e}")

if __name__ == "__main__":
    main()