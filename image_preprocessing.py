import numpy as np
import cv2
from PIL import Image
import os
from typing import Tuple, List

def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB image to grayscale using weighted average."""
    if len(image.shape) == 3:
        return np.dot(image[...,:3], [0.299, 0.587, 0.114])
    return image

def load_and_preprocess_image(image_path: str, target_size: Tuple[int, int] = (256, 256)) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load an image and return both the original RGB and grayscale versions.
    
    Args:
        image_path: Path to the image file
        target_size: Target size for resizing (height, width)
    
    Returns:
        Tuple of (rgb_image, grayscale_image) as numpy arrays normalized to [0, 1]
    """
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (target_size[1], target_size[0]))
    
    rgb_image = image.astype(np.float32) / 255.0
    grayscale_image = rgb_to_grayscale(rgb_image)
    
    return rgb_image, grayscale_image

def prepare_training_data(image_folder: str, target_size: Tuple[int, int] = (256, 256)) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare training data from a folder of images.
    
    Args:
        image_folder: Path to folder containing training images
        target_size: Target size for resizing images
    
    Returns:
        Tuple of (input_data, output_data) where:
        - input_data: grayscale pixel values with spatial context
        - output_data: corresponding RGB values
    """
    input_data = []
    output_data = []
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    for filename in os.listdir(image_folder):
        if any(filename.lower().endswith(ext) for ext in valid_extensions):
            image_path = os.path.join(image_folder, filename)
            try:
                rgb_image, gray_image = load_and_preprocess_image(image_path, target_size)
                
                height, width = gray_image.shape
                
                for i in range(1, height - 1):
                    for j in range(1, width - 1):
                        neighborhood = gray_image[i-1:i+2, j-1:j+2].flatten()
                        
                        center_gray = gray_image[i, j]
                        position_x = i / height
                        position_y = j / width
                        
                        input_features = np.concatenate([
                            neighborhood,
                            [center_gray, position_x, position_y]
                        ])
                        
                        rgb_values = rgb_image[i, j]
                        
                        input_data.append(input_features)
                        output_data.append(rgb_values)
                        
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
    
    return np.array(input_data), np.array(output_data)

def extract_pixel_context(gray_image: np.ndarray, i: int, j: int) -> np.ndarray:
    """
    Extract contextual features for a pixel including its neighborhood and position.
    
    Args:
        gray_image: Grayscale image as numpy array
        i, j: Pixel coordinates
    
    Returns:
        Feature vector for the pixel
    """
    height, width = gray_image.shape
    
    neighborhood = np.zeros(9)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            ni, nj = i + di, j + dj
            if 0 <= ni < height and 0 <= nj < width:
                neighborhood[(di + 1) * 3 + (dj + 1)] = gray_image[ni, nj]
    
    center_gray = gray_image[i, j]
    position_x = i / height
    position_y = j / width
    
    return np.concatenate([neighborhood, [center_gray, position_x, position_y]])