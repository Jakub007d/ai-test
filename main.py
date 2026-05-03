#!/usr/bin/env python3
"""
AI Image Colorization Application

This application trains neural networks to colorize black and white images by learning
the relationship between grayscale pixel values and their corresponding RGB colors.

Usage:
    python main.py train <image_folder> [model_type]
    python main.py colorize <image_path> <model_path> <output_path> [model_type]
    python main.py demo
    python main.py gui
    python main.py test

model_type: 'pixel' (default) or 'cnn'
"""

import sys
import os
import argparse
from train_model import train_pixel_based_model, train_cnn_model, plot_training_history
from colorize_image import colorize_with_pixel_model, colorize_with_cnn_model, load_grayscale_image, save_result

def create_sample_training_data():
    """Create a simple demo with synthetic data if no training images are available."""
    import numpy as np
    import cv2
    from PIL import Image
    
    demo_dir = "demo_images"
    if not os.path.exists(demo_dir):
        os.makedirs(demo_dir)
    
    colors = [
        ([255, 0, 0], "red"),
        ([0, 255, 0], "green"), 
        ([0, 0, 255], "blue"),
        ([255, 255, 0], "yellow"),
        ([255, 0, 255], "magenta"),
        ([0, 255, 255], "cyan"),
        ([255, 128, 0], "orange"),
        ([128, 0, 255], "purple")
    ]
    
    for i, (color, name) in enumerate(colors):
        image = np.full((64, 64, 3), color, dtype=np.uint8)
        
        noise = np.random.randint(-20, 21, image.shape)
        image = np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)
        
        pil_image = Image.fromarray(image)
        pil_image.save(f"{demo_dir}/{name}_{i}.png")
    
    print(f"Created {len(colors)} demo images in {demo_dir}/")
    return demo_dir

def demo_workflow():
    """Run a complete demo workflow."""
    print("=== AI Image Colorization Demo ===")
    print("Creating demo training data...")
    
    demo_dir = create_sample_training_data()
    
    print("\nTraining pixel-based model...")
    model, history = train_pixel_based_model(demo_dir, "demo_pixel_model.h5")
    
    if history:
        plot_training_history(history, "Demo Pixel Model Training")
    
    print("\nTraining CNN model...")
    cnn_model, cnn_history = train_cnn_model(demo_dir, "demo_cnn_model.h5", (64, 64))
    
    if cnn_history:
        plot_training_history(cnn_history, "Demo CNN Model Training")
    
    print("\nDemo completed! You can now use the trained models to colorize images.")
    print("Try: python main.py colorize <your_bw_image> demo_pixel_model.h5 result.png pixel")

def main():
    parser = argparse.ArgumentParser(
        description="AI Image Colorization Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py gui
  python main.py test
  python main.py demo
  python main.py train ./my_images pixel
  python main.py colorize bw_image.jpg model.h5 output.png cnn
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    demo_parser = subparsers.add_parser('demo', help='Run demonstration workflow')
    
    gui_parser = subparsers.add_parser('gui', help='Launch training GUI')
    
    test_parser = subparsers.add_parser('test', help='Launch model testing interface')
    
    train_parser = subparsers.add_parser('train', help='Train a colorization model')
    train_parser.add_argument('image_folder', help='Folder containing training images')
    train_parser.add_argument('model_type', nargs='?', default='pixel', 
                             choices=['pixel', 'cnn'], help='Model type to train')
    
    colorize_parser = subparsers.add_parser('colorize', help='Colorize a grayscale image')
    colorize_parser.add_argument('input_image', help='Path to input grayscale image')
    colorize_parser.add_argument('model_path', help='Path to trained model')
    colorize_parser.add_argument('output_path', help='Path for output result')
    colorize_parser.add_argument('model_type', nargs='?', default='pixel',
                                choices=['pixel', 'cnn'], help='Model type to use')
    
    if len(sys.argv) == 1:
        parser.print_help()
        return
    
    args = parser.parse_args()
    
    try:
        if args.command == 'demo':
            demo_workflow()
            
        elif args.command == 'gui':
            print("Launching web-based training GUI...")
            try:
                from web_training_gui import main as web_gui_main
                web_gui_main()
            except ImportError:
                print("Flask not available. Installing Flask...")
                print("Please run: pip install flask flask-socketio")
                print("Then try again: python main.py gui")
        
        elif args.command == 'test':
            print("Launching model testing interface...")
            try:
                from colorization_tester import main as tester_main
                tester_main()
            except ImportError:
                print("Flask not available. Please run: pip install flask")
                print("Then try again: python main.py test")
            
        elif args.command == 'train':
            if not os.path.exists(args.image_folder):
                print(f"Error: Image folder '{args.image_folder}' does not exist.")
                return
            
            print(f"Training {args.model_type} model on images from {args.image_folder}")
            
            if args.model_type == 'cnn':
                model, history = train_cnn_model(args.image_folder)
            else:
                model, history = train_pixel_based_model(args.image_folder)
            
            if history:
                plot_training_history(history, f"{args.model_type.upper()} Model Training")
            
        elif args.command == 'colorize':
            if not os.path.exists(args.input_image):
                print(f"Error: Input image '{args.input_image}' does not exist.")
                return
                
            if not os.path.exists(args.model_path):
                print(f"Error: Model file '{args.model_path}' does not exist.")
                return
            
            print(f"Colorizing {args.input_image} using {args.model_type} model...")
            
            if args.model_type == 'cnn':
                target_size = (128, 128)
                gray_image = load_grayscale_image(args.input_image, target_size)
                colorized = colorize_with_cnn_model(gray_image, args.model_path)
            else:
                target_size = (256, 256)
                gray_image = load_grayscale_image(args.input_image, target_size)
                colorized = colorize_with_pixel_model(gray_image, args.model_path)
            
            save_result(gray_image, colorized, args.output_path)
            print("Colorization completed!")
            
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()