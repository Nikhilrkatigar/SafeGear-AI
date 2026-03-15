"""
Model Setup Script
Downloads YOLOv8/v11 model and optionally a pretrained PPE model
"""

import os
import sys
import urllib.request
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

os.makedirs("models", exist_ok=True)


def download_yolo():
    """Download YOLOv8n base model via ultralytics."""
    try:
        logger.info("Downloading YOLOv8n via Ultralytics...")
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")  # Auto-downloads
        # Save to models dir
        import shutil
        if os.path.exists("yolov8n.pt"):
            shutil.move("yolov8n.pt", "models/yolov8n.pt")
        logger.info("YOLOv8n downloaded to models/yolov8n.pt")
        return True
    except Exception as e:
        logger.error(f"Failed to download model: {e}")
        return False


def check_ppe_dataset_sources():
    """Print information about available PPE datasets."""
    sources = [
        {
            "name": "Construction Site Safety Dataset",
            "url": "https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety",
            "classes": "helmet, safety vest, person",
            "images": "~3000"
        },
        {
            "name": "PPE Detection Dataset (Kaggle)",
            "url": "https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow",
            "classes": "helmet, no-helmet, vest, person",
            "images": "~2000"
        },
        {
            "name": "Hard Hat Workers",
            "url": "https://universe.roboflow.com/joseph-nelson/hard-hat-workers",
            "classes": "helmet, head (no helmet)",
            "images": "~7000"
        },
        {
            "name": "Safety Helmets Detection",
            "url": "https://universe.roboflow.com/teun-schadelaar/safety-helmets",
            "classes": "helmet, no-helmet",
            "images": "~5000"
        }
    ]

    print("\n" + "="*60)
    print("AVAILABLE PPE DATASETS")
    print("="*60)
    for s in sources:
        print(f"\n📦 {s['name']}")
        print(f"   URL: {s['url']}")
        print(f"   Classes: {s['classes']}")
        print(f"   Images: {s['images']}")
    print("\n" + "="*60)
    print("Download from Roboflow (recommended):")
    print("  pip install roboflow")
    print("  from roboflow import Roboflow")
    print("  rf = Roboflow(api_key='YOUR_KEY')")
    print("  project = rf.workspace().project('construction-site-safety')")
    print("  dataset = project.version(1).download('yolov8')")
    print("="*60 + "\n")


def train_custom_model(dataset_path):
    """Train a custom YOLOv8 model on PPE dataset."""
    try:
        from ultralytics import YOLO
        try:
            import torch
            device = "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
        logger.info(f"Training on dataset: {dataset_path}")
        logger.info(f"Training device: {device}")

        model = YOLO("yolov8n.pt")  # Start from pretrained
        results = model.train(
            data=os.path.join(dataset_path, "data.yaml"),
            epochs=50,
            imgsz=640,
            batch=16,
            name="ppe_model",
            device=device,  # "0" for GPU, "cpu" otherwise
            patience=10,
            save=True,
            project="models"
        )

        # Copy best weights
        best = "models/ppe_model/weights/best.pt"
        if os.path.exists(best):
            import shutil
            shutil.copy(best, "models/ppe_model.pt")
            logger.info("Best model saved to models/ppe_model.pt")

        return True

    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download YOLOv8n")
    parser.add_argument("--datasets", action="store_true", help="Show dataset sources")
    parser.add_argument("--train", metavar="DATASET_PATH", help="Train on dataset")
    args = parser.parse_args()

    if args.download:
        download_yolo()

    if args.datasets:
        check_ppe_dataset_sources()

    if args.train:
        train_custom_model(args.train)

    if not any([args.download, args.datasets, args.train]):
        # Default: download model + show datasets
        download_yolo()
        check_ppe_dataset_sources()
