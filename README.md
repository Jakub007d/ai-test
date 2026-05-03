# AI Image Colorization

This application uses neural networks to learn the relationship between grayscale pixel values and their corresponding RGB colors, enabling automatic colorization of black and white images.

## Features

- **Pixel-based Model**: Analyzes individual pixels and their neighborhoods to predict RGB values
- **CNN Model**: Uses convolutional neural networks for better spatial understanding
- **Training Pipeline**: Trains on your own image datasets
- **Demo Mode**: Includes synthetic data generation for testing

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Demo
Run a complete demonstration workflow:
```bash
python main.py demo
```

### Training a Model

Train on your own images:
```bash
# Train pixel-based model
python main.py train /path/to/your/images pixel

# Train CNN model  
python main.py train /path/to/your/images cnn
```

### Colorizing Images

Use a trained model to colorize grayscale images:
```bash
# Using pixel model
python main.py colorize bw_image.jpg pixel_colorization_model.h5 output.png pixel

# Using CNN model
python main.py colorize bw_image.jpg cnn_colorization_model.h5 output.png cnn
```

## How It Works

### Pixel-Based Approach
1. **Feature Extraction**: For each pixel, extracts:
   - 3x3 neighborhood grayscale values
   - Pixel position (x, y coordinates)
   - Center pixel intensity

2. **Training**: Neural network learns mapping from these features to RGB values

3. **Prediction**: Processes each pixel individually to reconstruct color image

### CNN Approach
1. **Encoder**: Downsamples grayscale image while learning spatial features
2. **Decoder**: Upsamples back to original resolution with color prediction
3. **End-to-end**: Processes entire image at once for better spatial coherence

## Training Data

Place color images in a folder. The system will:
- Automatically convert to grayscale for training input
- Use original RGB values as training targets
- Support formats: JPG, PNG, BMP, TIFF

## Model Performance

- **Pixel Model**: Better for fine details, slower inference
- **CNN Model**: Better spatial understanding, faster inference
- Training time depends on dataset size and model complexity

## File Structure

```
├── main.py                    # Main application entry point
├── train_model.py            # Training scripts
├── colorize_image.py         # Image colorization functions
├── image_preprocessing.py    # Image processing utilities
├── colorization_model.py     # Neural network models
├── requirements.txt          # Dependencies
└── README.md                # This file
```

## Tips for Better Results

1. **Training Data**: Use diverse, high-quality color images
2. **Image Size**: Larger images provide more training data but require more memory
3. **Model Selection**: CNN for natural images, pixel model for detailed work
4. **Training Time**: More epochs generally improve quality but watch for overfitting

## Example Workflow

1. Collect color training images
2. Train model: `python main.py train ./training_images cnn`
3. Colorize image: `python main.py colorize bw_photo.jpg cnn_colorization_model.h5 result.png cnn`

## Limitations

- Results depend heavily on training data quality and diversity
- May not generalize well to image types not seen during training
- Processing time varies significantly between pixel and CNN approaches
- Memory requirements scale with image size and model complexity