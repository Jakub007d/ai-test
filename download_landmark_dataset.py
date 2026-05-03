#!/usr/bin/env python3
"""
Google Landmark Dataset Downloader

Downloads a subset of images from the Google Landmark dataset for training
the AI colorization model.
"""

import os
import csv
import requests
import pandas as pd
from urllib.parse import urlparse
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
from pathlib import Path

class LandmarkDatasetDownloader:
    def __init__(self, output_dir="landmark_images", max_workers=10):
        """
        Initialize the dataset downloader.
        
        Args:
            output_dir: Directory to save downloaded images
            max_workers: Number of concurrent download threads
        """
        self.output_dir = Path(output_dir)
        self.max_workers = max_workers
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        # Metadata URLs
        self.metadata_urls = {
            'train': 'https://s3.amazonaws.com/google-landmark/metadata/train.csv',
            'index': 'https://s3.amazonaws.com/google-landmark/metadata/index.csv',
            'test': 'https://s3.amazonaws.com/google-landmark/metadata/test.csv'
        }
    
    def download_metadata(self, subset='train'):
        """
        Download metadata CSV file.
        
        Args:
            subset: Which subset to download ('train', 'index', or 'test')
        """
        if subset not in self.metadata_urls:
            raise ValueError(f"Invalid subset: {subset}")
        
        metadata_file = self.output_dir / f"{subset}_metadata.csv"
        
        if metadata_file.exists():
            print(f"Metadata file {metadata_file} already exists, skipping download.")
            return metadata_file
        
        print(f"Downloading {subset} metadata...")
        url = self.metadata_urls[subset]
        
        try:
            response = self.session.get(url, stream=True)
            response.raise_for_status()
            
            with open(metadata_file, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"Metadata saved to {metadata_file}")
            return metadata_file
            
        except requests.RequestException as e:
            print(f"Error downloading metadata: {e}")
            return None
    
    def parse_metadata(self, metadata_file, num_samples=300):
        """
        Parse metadata CSV and extract image URLs.
        
        Args:
            metadata_file: Path to metadata CSV
            num_samples: Number of images to sample
        
        Returns:
            List of image info dictionaries
        """
        print(f"Parsing metadata from {metadata_file}...")
        
        try:
            # Read CSV file
            df = pd.read_csv(metadata_file)
            print(f"Found {len(df)} total images in metadata")
            
            # Sample random images
            if len(df) > num_samples:
                df = df.sample(n=num_samples, random_state=42)
            
            images_info = []
            for _, row in df.iterrows():
                image_info = {
                    'id': row['id'],
                    'url': row['url'],
                    'landmark_id': row.get('landmark_id', ''),
                    'subset': metadata_file.stem.split('_')[0]
                }
                images_info.append(image_info)
            
            print(f"Selected {len(images_info)} images for download")
            return images_info
            
        except Exception as e:
            print(f"Error parsing metadata: {e}")
            return []
    
    def download_image(self, image_info, timeout=30):
        """
        Download a single image.
        
        Args:
            image_info: Dictionary with image information
            timeout: Download timeout in seconds
        
        Returns:
            Tuple of (success, image_info, error_message)
        """
        image_id = image_info['id']
        url = image_info['url']
        
        # Create filename from image ID
        filename = f"{image_id}.jpg"
        filepath = self.output_dir / filename
        
        # Skip if already downloaded
        if filepath.exists():
            return True, image_info, None
        
        try:
            response = self.session.get(url, timeout=timeout, stream=True)
            response.raise_for_status()
            
            # Check content type
            content_type = response.headers.get('content-type', '')
            if not content_type.startswith('image/'):
                return False, image_info, f"Invalid content type: {content_type}"
            
            # Save image
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Verify file size
            if filepath.stat().st_size < 1024:  # Less than 1KB
                filepath.unlink()  # Delete small/empty file
                return False, image_info, "Downloaded file too small"
            
            return True, image_info, None
            
        except requests.RequestException as e:
            return False, image_info, str(e)
        except Exception as e:
            return False, image_info, str(e)
    
    def download_images(self, images_info, max_images=300):
        """
        Download multiple images concurrently.
        
        Args:
            images_info: List of image information dictionaries
            max_images: Maximum number of images to download
        
        Returns:
            Tuple of (successful_downloads, failed_downloads)
        """
        print(f"Starting download of {min(len(images_info), max_images)} images...")
        
        successful = 0
        failed = 0
        
        # Limit to max_images
        images_to_download = images_info[:max_images]
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all download tasks
            future_to_image = {
                executor.submit(self.download_image, img_info): img_info 
                for img_info in images_to_download
            }
            
            # Process completed downloads
            for future in as_completed(future_to_image):
                success, image_info, error = future.result()
                
                if success:
                    successful += 1
                    if successful % 10 == 0:
                        print(f"Downloaded: {successful}/{len(images_to_download)} images")
                else:
                    failed += 1
                    if error:
                        print(f"Failed to download {image_info['id']}: {error}")
                
                # Small delay to be respectful
                time.sleep(0.1)
        
        print(f"\nDownload completed:")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")
        print(f"  Total attempted: {len(images_to_download)}")
        
        return successful, failed
    
    def download_dataset_sample(self, subset='train', num_images=300):
        """
        Complete workflow to download a sample of the dataset.
        
        Args:
            subset: Dataset subset to download from
            num_images: Number of images to download
        
        Returns:
            Number of successfully downloaded images
        """
        # Step 1: Download metadata
        metadata_file = self.download_metadata(subset)
        if not metadata_file:
            print("Failed to download metadata")
            return 0
        
        # Step 2: Parse metadata and sample images
        images_info = self.parse_metadata(metadata_file, num_images * 2)  # Get extra in case some fail
        if not images_info:
            print("No images found in metadata")
            return 0
        
        # Step 3: Download images
        successful, failed = self.download_images(images_info, num_images)
        
        return successful

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description='Download Google Landmark dataset samples')
    parser.add_argument('--subset', choices=['train', 'index', 'test'], default='train',
                       help='Dataset subset to download from')
    parser.add_argument('--num-images', type=int, default=300,
                       help='Number of images to download')
    parser.add_argument('--output-dir', default='landmark_images',
                       help='Output directory for downloaded images')
    parser.add_argument('--max-workers', type=int, default=10,
                       help='Number of concurrent download threads')
    
    args = parser.parse_args()
    
    # Create downloader
    downloader = LandmarkDatasetDownloader(
        output_dir=args.output_dir,
        max_workers=args.max_workers
    )
    
    # Download sample
    successful = downloader.download_dataset_sample(
        subset=args.subset,
        num_images=args.num_images
    )
    
    if successful > 0:
        print(f"\n✅ Successfully downloaded {successful} images to {args.output_dir}")
        print(f"You can now train your colorization model with:")
        print(f"python main.py train {args.output_dir}")
    else:
        print("❌ No images were downloaded successfully")

if __name__ == "__main__":
    main()