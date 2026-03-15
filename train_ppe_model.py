#!/usr/bin/env python3
# Automated PPE Model Training Script
# Downloads dataset from Roboflow and trains YOLO model for helmet, vest, and glove detection.

import os
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def check_dependencies():
    """Verify required packages are installed."""
    try:
        import ultralytics
        import torch
        import cv2
        logger.info("Dependencies OK")
        logger.info(f"PyTorch: {torch.__version__}")
        logger.info(f"Ultralytics: {ultralytics.__version__}")
        logger.info(f"OpenCV: {cv2.__version__}")
        return True
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.info("Run: pip install -r requirements.txt")
        return False


def download_dataset_roboflow(api_key=None):
    """Download PPE dataset from Roboflow."""
    try:
        from roboflow import Roboflow

        logger.info("Downloading PPE dataset from Roboflow...")
        if not api_key:
            try:
                rf = Roboflow()
            except Exception:
                rf = Roboflow(api_key="coco8")
        else:
            rf = Roboflow(api_key=api_key)

        project = rf.workspace().project("construction-site-safety")
        dataset = project.version(1).download("yolov8")
        logger.info(f"Dataset downloaded to: {dataset.location}")
        return dataset.location
    except Exception as e:
        logger.error(f"Roboflow download failed: {e}")
        logger.info("Manual download from Roboflow Universe is required.")
        return None


def download_dataset_kaggle():
    """Download PPE dataset from Kaggle."""
    try:
        import kagglehub
        logger.info("Downloading PPE dataset from Kaggle...")
        path = kagglehub.dataset_download("snehilsanyal/construction-site-safety-image-dataset-roboflow")
        logger.info(f"Dataset downloaded to: {path}")
        return path
    except ImportError:
        logger.info("Kaggle download requires: pip install kagglehub")
        return None
    except Exception as e:
        logger.error(f"Kaggle download failed: {e}")
        return None


def prepare_custom_dataset(images_dir, output_dir="dataset"):
    """Prepare a custom dataset directory structure."""
    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/images/val", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/val", exist_ok=True)
    logger.warning("Custom dataset requires YOLO-format annotations")
    return output_dir


def train_model(dataset_path, epochs=100, batch_size=16, img_size=640, model_name="yolov8s.pt", high_acc=False):
    """Train YOLO model on PPE dataset."""
    try:
        from ultralytics import YOLO
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
        if device == "0":
            logger.info(f"GPU detected: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("GPU not available, training on CPU")

        if high_acc:
            if img_size < 960:
                img_size = 960
            if epochs < 150:
                epochs = 150
            if batch_size < 16:
                batch_size = 16

        logger.info("TRAINING CONFIG")
        logger.info(f"Model: {model_name}")
        logger.info(f"Dataset: {dataset_path}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Image size: {img_size}")
        logger.info(f"Device: {'GPU' if device == '0' else 'CPU'}")

        logger.info(f"Loading base model: {model_name}")
        model = YOLO(model_name)

        logger.info("Starting training...")
        model.train(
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
            verbose=True,
            cos_lr=True,
            close_mosaic=10,
            mosaic=1.0,
            mixup=0.2,
            degrees=5.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4
        )

        best_model = "models/ppe_training/weights/best.pt"
        if os.path.exists(best_model):
            import shutil
            target = "models/ppe_model.pt"
            shutil.copy(best_model, target)
            logger.info(f"Best model saved to: {target}")

        logger.info("Training complete")
        logger.info("Test your model: python app.py --source 0")
        return True

    except Exception as e:
        logger.error(f"Training failed: {e}")
        return False


def validate_model(model_path):
    """Validate trained model on test set."""
    try:
        from ultralytics import YOLO
        logger.info(f"Validating model: {model_path}")
        model = YOLO(model_path)
        model.val()
        logger.info("Validation complete")
        return True
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train PPE Detection Model")
    parser.add_argument("--source", choices=["roboflow", "kaggle", "custom"], default="roboflow",
                        help="Dataset source")
    parser.add_argument("--api-key", help="Roboflow API key (optional for public dataset)")
    parser.add_argument("--dataset-path", help="Path to dataset (for custom or skip-download)")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--validate", action="store_true", help="Validate after training")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model (yolov8n.pt, yolov8s.pt, yolov8m.pt)")
    parser.add_argument("--high-acc", action="store_true", help="Enable higher-accuracy training preset")

    args = parser.parse_args()

    logger.info("PPE MODEL TRAINING PIPELINE")

    if not check_dependencies():
        sys.exit(1)

    dataset_path = None
    if not args.skip_download:
        if args.source == "roboflow":
            dataset_path = download_dataset_roboflow(args.api_key)
        elif args.source == "kaggle":
            dataset_path = download_dataset_kaggle()
        elif args.source == "custom":
            if not args.dataset_path:
                logger.error("--dataset-path required for custom source")
                sys.exit(1)
            dataset_path = prepare_custom_dataset(args.dataset_path)
    else:
        dataset_path = args.dataset_path

    if not dataset_path:
        logger.error("Could not obtain dataset")
        sys.exit(1)

    if not os.path.exists(os.path.join(dataset_path, "data.yaml")):
        logger.error(f"Missing data.yaml in {dataset_path}")
        sys.exit(1)

    if train_model(dataset_path, epochs=args.epochs, batch_size=args.batch_size,
                   img_size=args.img_size, model_name=args.model, high_acc=args.high_acc):
        if args.validate:
            validate_model("models/ppe_model.pt")
    else:
        logger.error("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
