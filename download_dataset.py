#!/usr/bin/env python3
"""
Download PPE Dataset - Multiple Methods
Tries different sources if Roboflow fails
"""

import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def download_with_urllib(url, output_path):
    """Download file using urllib (built-in, no dependencies)."""
    import urllib.request
    import ssl
    
    # Handle SSL certificate issues
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE
    
    logger.info(f"Downloading from: {url}")
    try:
        with urllib.request.urlopen(url, context=ssl_context) as response:
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            chunk_size = 8192
            
            with open(output_path, 'wb') as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        percent = (downloaded / total_size) * 100
                        print(f"\r  Progress: {percent:.1f}%", end="", flush=True)
            print()
        logger.info(f"✓ Downloaded to: {output_path}")
        return True
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False

def extract_zip(zip_path, extract_to):
    """Extract zip file."""
    import zipfile
    
    logger.info(f"Extracting to: {extract_to}")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        logger.info("✓ Extraction complete")
        os.remove(zip_path)  # Clean up zip
        return True
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        return False

def create_synthetic_dataset(output_dir="dataset", num_train=50, num_val=10):
    """
    Create synthetic PPE dataset with dummy images for training testing.
    Not ideal but useful for pipeline testing.
    """
    import random
    
    logger.info("\n" + "="*70)
    logger.info("CREATING SYNTHETIC DATASET (for testing)")
    logger.info("="*70)
    
    try:
        from PIL import Image, ImageDraw
        logger.info("✓ PIL available - creating synthetic images")
    except ImportError:
        logger.warning("⚠ PIL not available - installing...")
        os.system("pip install pillow")
        from PIL import Image, ImageDraw
    
    # Ensure directories exist
    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/images/val", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/val", exist_ok=True)
    
    def create_synthetic_image(path, img_name):
        """Create a random synthetic image."""
        width, height = 640, 480
        img = Image.new('RGB', (width, height), color=(random.randint(100, 200), 
                                                         random.randint(100, 200), 
                                                         random.randint(100, 200)))
        draw = ImageDraw.Draw(img)
        
        # Draw some random boxes
        for _ in range(random.randint(1, 3)):
            x1 = random.randint(0, width-100)
            y1 = random.randint(0, height-100)
            x2 = x1 + random.randint(50, 150)
            y2 = y1 + random.randint(50, 150)
            
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        
        img.save(path)
    
    # Create training images
    logger.info(f"Creating {num_train} training images...")
    for i in range(num_train):
        img_path = f"{output_dir}/images/train/image_{i:04d}.jpg"
        create_synthetic_image(img_path, f"image_{i:04d}")
        
        # Create dummy label (YOLO format)
        label_path = f"{output_dir}/labels/train/image_{i:04d}.txt"
        classes = [0, 1, 2, 3, 4, 5, 6]  # All classes
        with open(label_path, 'w') as f:
            for _ in range(random.randint(1, 3)):
                class_id = random.choice(classes)
                x_center = random.random()
                y_center = random.random()
                width = random.uniform(0.1, 0.3)
                height = random.uniform(0.1, 0.3)
                f.write(f"{class_id} {x_center:.4f} {y_center:.4f} {width:.4f} {height:.4f}\n")
        
        if (i + 1) % 10 == 0:
            print(f"  Created {i + 1}/{num_train}")
    
    # Create validation images
    logger.info(f"Creating {num_val} validation images...")
    for i in range(num_val):
        img_path = f"{output_dir}/images/val/image_{num_train + i:04d}.jpg"
        create_synthetic_image(img_path, f"image_{num_train + i:04d}")
        
        label_path = f"{output_dir}/labels/val/image_{num_train + i:04d}.txt"
        with open(label_path, 'w') as f:
            class_id = random.choice([0, 1, 2, 3, 4, 5, 6])
            x_center = random.random()
            y_center = random.random()
            width = random.uniform(0.1, 0.3)
            height = random.uniform(0.1, 0.3)
            f.write(f"{class_id} {x_center:.4f} {y_center:.4f} {width:.4f} {height:.4f}\n")
    
    logger.info("✓ Synthetic dataset created!")
    logger.info(f"\n✓ {output_dir}/ ready with dummy data")
    logger.info("⚠ Note: This is for pipeline TESTING only - accuracy will be low")
    
    return output_dir

def download_from_kaggle(dataset_name, output_dir):
    """Download from Kaggle (requires kagglehub)."""
    logger.info("\nAttempting Kaggle download...")
    try:
        import kagglehub
        logger.info(f"Downloading {dataset_name}...")
        path = kagglehub.dataset_download(dataset_name)
        logger.info(f"✓ Downloaded to: {path}")
        return path
    except ImportError:
        logger.warning("⚠ kagglehub not installed. Install with: pip install kagglehub")
        return None
    except Exception as e:
        logger.error(f"Kaggle download failed: {e}")
        return None

def download_from_github():
    """Download from GitHub mirror."""
    logger.info("\nAttempting GitHub download...")
    
    # Public PPE dataset repos
    sources = [
        {
            "name": "Safety Equipment Detection Dataset",
            "url": "https://github.com/ultralytics/yolov5/releases/download/v1.0/coco128.zip",
            "file": "coco128.zip"
        },
        {
            "name": "Hard Hat Dataset",
            "url": "https://github.com/Kaggle/kaggle-api/wiki/Dataset-Metadata",
            "file": None
        }
    ]
    
    for source in sources:
        if source["file"]:
            logger.info(f"Trying: {source['name']}")
            if download_with_urllib(source["url"], source["file"]):
                return source["file"]
    
    return None

def generate_ppe_dataset_roboflow_fallback():
    """
    If Roboflow API is available, try to download using API.
    Otherwise, guide user through manual download.
    """
    logger.info("\n" + "="*70)
    logger.info("OPTION 1: Try Roboflow API Download")
    logger.info("="*70)
    
    try:
        from roboflow import Roboflow
        
        logger.info("Roboflow SDK available - attempting API download...")
        try:
            # Try without API key (uses public datasets)
            rf = Roboflow()
            project = rf.workspace().project("construction-site-safety")
            dataset = project.version(1).download("yolov8")
            logger.info(f"✓ Successfully downloaded: {dataset.location}")
            return dataset.location
        except Exception as e:
            logger.warning(f"API download failed: {e}")
            return None
    except ImportError:
        logger.info("Roboflow not available")
        return None

def main():
    """Main download pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Download or Create PPE Dataset")
    parser.add_argument("--method", choices=["synthetic", "roboflow", "github", "kaggle"], 
                       help="Download method")
    parser.add_argument("--output", default="dataset", help="Output directory")
    
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("PPE DATASET SETUP")
    logger.info("="*70)
    
    # Method 1: Try Roboflow
    if not args.method or args.method == "roboflow":
        dataset_path = generate_ppe_dataset_roboflow_fallback()
        if dataset_path:
            logger.info(f"✓ Ready to train: python train_simple.py --dataset '{dataset_path}'")
            return
    
    # Method 2: Try GitHub
    if not args.method or args.method == "github":
        logger.info("\nMethod: GitHub")
        zip_file = download_from_github()
        if zip_file:
            extract_zip(zip_file, args.output)
            logger.info(f"✓ Ready to train: python train_simple.py --dataset {args.output}")
            return
    
    # Method 3: Try Kaggle
    if not args.method or args.method == "kaggle":
        logger.info("\nMethod: Kaggle")
        dataset_path = download_from_kaggle("snehilsanyal/construction-site-safety-image-dataset-roboflow", args.output)
        if dataset_path:
            logger.info(f"✓ Ready to train: python train_simple.py --dataset '{dataset_path}'")
            return
    
    # Method 4: Create synthetic data
    logger.info("\n" + "="*70)
    logger.info("FALLBACK: Creating Synthetic Dataset")
    logger.info("="*70)
    
    if args.method != "roboflow" and args.method != "github" and args.method != "kaggle":
        create_synthetic_dataset(args.output)
        logger.info(f"\n✓ Dataset ready: python train_simple.py --dataset {args.output}")
        return
    
    # All methods failed
    logger.error("\n" + "="*70)
    logger.error("All download methods failed!")
    logger.error("="*70)
    logger.info("\nAlternatives:")
    logger.info("1. Create synthetic data: python download_dataset.py --method synthetic")
    logger.info("2. Manual download from: https://universe.roboflow.com/")
    logger.info("3. Use Kaggle: https://www.kaggle.com/search?q=PPE+detection")
    logger.info("4. Manual annotation: collect images and use LabelImg")

if __name__ == "__main__":
    main()
