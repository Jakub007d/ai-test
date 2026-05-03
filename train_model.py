import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from image_preprocessing import prepare_training_data, load_and_preprocess_image
from colorization_model import ColorizationModel, ConvolutionalColorizationModel

def train_pixel_based_model(image_folder: str, model_save_path: str = "pixel_colorization_model.h5"):
    """
    Train the pixel-based colorization model.
    
    Args:
        image_folder: Path to folder containing training images
        model_save_path: Path to save the trained model
    """
    print("Preparing training data...")
    X, y = prepare_training_data(image_folder)
    
    if len(X) == 0:
        print("No training data found. Please check your image folder.")
        return None
    
    print(f"Prepared {len(X)} training samples")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print("Creating and training model...")
    model = ColorizationModel(input_dim=X.shape[1])
    
    history = model.train(
        X_train, y_train,
        X_test, y_test,
        epochs=100,
        batch_size=2048
    )
    
    model.save_model(model_save_path)
    print(f"Model saved to {model_save_path}")
    
    return model, history

def train_cnn_model(image_folder: str, model_save_path: str = "cnn_colorization_model.h5", 
                   image_size: tuple = (128, 128)):
    """
    Train the CNN-based colorization model.
    
    Args:
        image_folder: Path to folder containing training images
        model_save_path: Path to save the trained model
        image_size: Size to resize images to
    """
    print("Loading and preprocessing images for CNN training...")
    
    gray_images = []
    rgb_images = []
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    for filename in os.listdir(image_folder):
        if any(filename.lower().endswith(ext) for ext in valid_extensions):
            image_path = os.path.join(image_folder, filename)
            try:
                rgb_image, gray_image = load_and_preprocess_image(image_path, image_size)
                gray_images.append(gray_image)
                rgb_images.append(rgb_image)
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
    
    if len(gray_images) == 0:
        print("No training images found. Please check your image folder.")
        return None
    
    print(f"Loaded {len(gray_images)} training images")
    
    gray_images = np.array(gray_images)
    rgb_images = np.array(rgb_images)
    
    print("Creating and training CNN model...")
    model = ConvolutionalColorizationModel(input_shape=image_size)
    
    history = model.train(
        gray_images, rgb_images,
        epochs=50,
        batch_size=4
    )
    
    model.save_model(model_save_path)
    print(f"CNN model saved to {model_save_path}")
    
    return model, history

def plot_training_history(history, title="Training History"):
    """Plot training and validation loss."""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    if 'val_mae' in history.history:
        plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Model MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(f"{title.lower().replace(' ', '_')}_plot.png")
    plt.show()

def main():
    """Main training function."""
    if len(sys.argv) < 2:
        print("Usage: python train_model.py <image_folder> [model_type]")
        print("model_type: 'pixel' (default) or 'cnn'")
        return
    
    image_folder = sys.argv[1]
    model_type = sys.argv[2] if len(sys.argv) > 2 else 'pixel'
    
    if not os.path.exists(image_folder):
        print(f"Image folder {image_folder} does not exist.")
        return
    
    if model_type == 'cnn':
        model, history = train_cnn_model(image_folder)
        if history:
            plot_training_history(history, "CNN Model Training History")
    else:
        model, history = train_pixel_based_model(image_folder)
        if history:
            plot_training_history(history, "Pixel Model Training History")
    
    print("Training completed!")

if __name__ == "__main__":
    main()