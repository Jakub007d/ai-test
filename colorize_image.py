import numpy as np
import cv2
import sys
import os
from PIL import Image
import matplotlib.pyplot as plt
from tensorflow import keras
from image_preprocessing import load_and_preprocess_image, extract_pixel_context, rgb_to_grayscale
from colorization_model import ColorizationModel, ConvolutionalColorizationModel

def colorize_with_pixel_model(gray_image: np.ndarray, model_path: str) -> np.ndarray:
    """
    Colorize a grayscale image using the pixel-based model.
    
    Args:
        gray_image: Grayscale image as numpy array
        model_path: Path to the trained pixel model
    
    Returns:
        Colorized RGB image
    """
    model = keras.models.load_model(model_path)
    height, width = gray_image.shape
    
    colorized = np.zeros((height, width, 3))
    
    print("Colorizing image pixel by pixel...")
    total_pixels = (height - 2) * (width - 2)
    processed = 0
    
    for i in range(1, height - 1):
        for j in range(1, width - 1):
            features = extract_pixel_context(gray_image, i, j)
            features = features.reshape(1, -1)
            
            rgb_pred = model.predict(features, verbose=0)[0]
            colorized[i, j] = rgb_pred
            
            processed += 1
            if processed % 1000 == 0:
                print(f"Progress: {processed}/{total_pixels} pixels ({100*processed/total_pixels:.1f}%)")
    
    colorized[0, :] = colorized[1, :]
    colorized[-1, :] = colorized[-2, :]
    colorized[:, 0] = colorized[:, 1]
    colorized[:, -1] = colorized[:, -2]
    
    return np.clip(colorized, 0, 1)

def colorize_with_cnn_model(gray_image: np.ndarray, model_path: str) -> np.ndarray:
    """
    Colorize a grayscale image using the CNN model.
    
    Args:
        gray_image: Grayscale image as numpy array
        model_path: Path to the trained CNN model
    
    Returns:
        Colorized RGB image
    """
    model = keras.models.load_model(model_path)
    
    gray_input = np.expand_dims(np.expand_dims(gray_image, axis=-1), axis=0)
    colorized = model.predict(gray_input, verbose=1)[0]
    
    return np.clip(colorized, 0, 1)

def load_grayscale_image(image_path: str, target_size: tuple = None) -> np.ndarray:
    """Load and convert an image to grayscale."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if target_size:
        image = cv2.resize(image, (target_size[1], target_size[0]))
    
    image = image.astype(np.float32) / 255.0
    gray_image = rgb_to_grayscale(image)
    
    return gray_image

def save_result(original_gray: np.ndarray, colorized: np.ndarray, output_path: str):
    """Save the colorization result."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(original_gray, cmap='gray')
    axes[0].set_title('Original Grayscale')
    axes[0].axis('off')
    
    axes[1].imshow(colorized)
    axes[1].set_title('Colorized')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    colorized_uint8 = (colorized * 255).astype(np.uint8)
    colorized_pil = Image.fromarray(colorized_uint8)
    
    base_name = os.path.splitext(output_path)[0]
    colorized_pil.save(f"{base_name}_colorized.png")
    
    print(f"Results saved to {output_path} and {base_name}_colorized.png")

def main():
    """Main colorization function."""
    if len(sys.argv) < 4:
        print("Usage: python colorize_image.py <input_image> <model_path> <output_path> [model_type]")
        print("model_type: 'pixel' (default) or 'cnn'")
        return
    
    input_image_path = sys.argv[1]
    model_path = sys.argv[2]
    output_path = sys.argv[3]
    model_type = sys.argv[4] if len(sys.argv) > 4 else 'pixel'
    
    if not os.path.exists(input_image_path):
        print(f"Input image {input_image_path} does not exist.")
        return
    
    if not os.path.exists(model_path):
        print(f"Model file {model_path} does not exist.")
        return
    
    print(f"Loading image: {input_image_path}")
    
    try:
        if model_type == 'cnn':
            target_size = (128, 128)
            gray_image = load_grayscale_image(input_image_path, target_size)
            print("Colorizing with CNN model...")
            colorized = colorize_with_cnn_model(gray_image, model_path)
        else:
            target_size = (256, 256)
            gray_image = load_grayscale_image(input_image_path, target_size)
            print("Colorizing with pixel model...")
            colorized = colorize_with_pixel_model(gray_image, model_path)
        
        print("Saving results...")
        save_result(gray_image, colorized, output_path)
        print("Colorization completed!")
        
    except Exception as e:
        print(f"Error during colorization: {e}")

if __name__ == "__main__":
    main()