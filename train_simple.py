#!/usr/bin/env python3
"""
Simple Direct PPE Dataset Download + Training
No API keys needed - downloads from public sources only
"""

import os
import sys
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def download_from_url(url, output_path):
    """Download file from URL with progress."""
    import urllib.request
    import shutil
    
    logger.info(f"Downloading from: {url}")
    try:
        with urllib.request.urlopen(url) as response, open(output_path, 'wb') as out_file:
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            chunk_size = 8192
            
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"\r  Progress: {percent:.1f}%", end="", flush=True)
            print()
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
        return True
    except Exception as e:
        logger.error(f"Extraction failed: {e}")
        return False

def download_sample_dataset():
    """Download a small sample PPE dataset for quick training."""
    logger.info("\n" + "="*70)
    logger.info("DOWNLOADING PPE DATASET")
    logger.info("="*70)
    
    # Try multiple sources in order
    sources = [
        {
            "name": "Roboflow Construction Safety",
            "url": "https://universe.roboflow.com/api/roboflow/datasets/construction-site-safety/1/download/yolov8",
            "filename": "dataset.zip"
        },
        {
            "name": "Hard Hat Workers Dataset",
            "url": "https://universe.roboflow.com/api/roboflow/datasets/hard-hat-workers/1/download/yolov8",
            "filename": "hardhat_dataset.zip"
        }
    ]
    
    for source in sources:
        logger.info(f"\nTrying: {source['name']}")
        output_path = source['filename']
        
        if download_from_url(source['url'], output_path):
            extract_dir = output_path.replace('.zip', '')
            os.makedirs(extract_dir, exist_ok=True)
            
            if extract_zip(output_path, extract_dir):
                # Clean up
                os.remove(output_path)
                logger.info(f"✓ Dataset ready at: {extract_dir}")
                return extract_dir
    
    return None

def create_sample_yolo_dataset():
    """Create a minimal sample YOLO dataset for testing."""
    logger.info("\n" + "="*70)
    logger.info("CREATING SAMPLE DATASET")
    logger.info("="*70)
    
    dataset_dir = "sample_ppe_dataset"
    os.makedirs(f"{dataset_dir}/images/train", exist_ok=True)
    os.makedirs(f"{dataset_dir}/images/val", exist_ok=True)
    os.makedirs(f"{dataset_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{dataset_dir}/labels/val", exist_ok=True)
    
    # Create data.yaml
    data_yaml = """path: sample_ppe_dataset
train: images/train
val: images/val

nc: 7
names:
  - person
  - helmet
  - no_helmet
  - safety_vest
  - no_vest
  - gloves
  - no_gloves
"""
    
    with open(f"{dataset_dir}/data.yaml", 'w') as f:
        f.write(data_yaml)
    
    logger.warning("⚠ IMPORTANT: This is a SAMPLE structure only!")
    logger.info("You need to add actual images to:")
    logger.info(f"  - {dataset_dir}/images/train/")
    logger.info(f"  - {dataset_dir}/images/val/")
    logger.info("And YOLO format labels to:")
    logger.info(f"  - {dataset_dir}/labels/train/")
    logger.info(f"  - {dataset_dir}/labels/val/")
    logger.info("\nGet images from:")
    logger.info("  1. Roboflow (https://universe.roboflow.com)")
    logger.info("  2. Kaggle (https://www.kaggle.com)")
    logger.info("  3. Your own photos (use LabelImg to annotate)")
    
    return dataset_dir

def train_model(dataset_path, epochs=100, batch_size=16, img_size=640):
    """Train YOLOv8 model on PPE dataset."""
    try:
        from ultralytics import YOLO
        import torch
        
        # Check GPU availability
        try:
            gpu_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
            if gpu_available:
                device = "0"
            else:
                device = "cpu"
        except Exception as e:
            logger.warning(f"GPU check failed: {e}, using CPU")
            gpu_available = False
            device = "cpu"
        
        logger.info("\n" + "="*70)
        logger.info("TRAINING CONFIGURATION")
        logger.info("="*70)
        logger.info(f"  Model: YOLOv8n (nano)")
        logger.info(f"  Dataset: {dataset_path}")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Batch Size: {batch_size}")
        logger.info(f"  Image Size: {img_size}x{img_size}")
        
        if gpu_available:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"  GPU: {gpu_name}")
            except:
                logger.info(f"  GPU: Available (device 0)")
        else:
            logger.warning("  ⚠ GPU not available - using CPU (slower)")
        
        logger.info("="*70 + "\n")
        
        # Load pretrained model
        logger.info("📥 Loading YOLOv8n base model...")
        model = YOLO("yolov8n.pt")
        
        # Train
        logger.info("🚀 Starting training...")
        results = model.train(
            data=os.path.join(dataset_path, "data.yaml"),
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            device=device,
            patience=15,
            save=True,
            project="models",
            name="ppe_training",
            plots=True,
            exist_ok=True,
            verbose=True
        )
        
        # Save best weights
        best_model = "models/ppe_training/weights/best.pt"
        if os.path.exists(best_model):
            import shutil
            target = "models/ppe_model.pt"
            shutil.copy(best_model, target)
            logger.info(f"\n✓ Best model saved to: {target}")
            logger.info("  The detection system will auto-detect and use this model")
        
        logger.info("\n" + "="*70)
        logger.info("TRAINING COMPLETE!")
        logger.info("="*70)
        logger.info("Test your model:")
        logger.info("  python app.py --source 0")
        logger.info("  Open: http://localhost:5000")
        logger.info("="*70)
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train PPE Detection Model (Simple Version)")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    parser.add_argument("--dataset", help="Path to YOLO format dataset (optional)")
    parser.add_argument("--download", action="store_true", help="Try to download dataset")
    parser.add_argument("--create-sample", action="store_true", help="Create sample dataset structure")
    
    args = parser.parse_args()
    
    logger.info("="*70)
    logger.info("PPE MODEL TRAINING PIPELINE (SIMPLIFIED)")
    logger.info("="*70)
    
    # Get dataset
    dataset_path = args.dataset
    
    if not dataset_path:
        if args.download:
            dataset_path = download_sample_dataset()
        elif args.create_sample:
            dataset_path = create_sample_yolo_dataset()
        else:
            logger.info("\nDataset options:")
            logger.info("  1. Download: python train_simple.py --download")
            logger.info("  2. Use existing: python train_simple.py --dataset /path/to/dataset")
            logger.info("  3. Create sample: python train_simple.py --create-sample")
            sys.exit(0)
    
    if not dataset_path:
        logger.error("Could not obtain dataset")
        sys.exit(1)
    
    # Verify data.yaml
    if not os.path.exists(os.path.join(dataset_path, "data.yaml")):
        logger.error(f"Missing data.yaml in {dataset_path}")
        sys.exit(1)
    
    # Train
    if train_model(dataset_path, epochs=args.epochs, batch_size=args.batch_size, 
                   img_size=args.img_size):
        logger.info("✓ Training succeeded!")
    else:
        logger.error("✗ Training failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
