# dataset

PPE Detection Dataset in YOLO v8 format.

## Structure

```
dataset/
├── images/
│   ├── train/       # Training images
│   └── val/         # Validation images
├── labels/
│   ├── train/       # Training annotations (YOLO format)
│   └── val/         # Validation annotations (YOLO format)
└── data.yaml        # Dataset configuration
```

## Classes

0. person
1. helmet
2. no_helmet
3. safety_vest
4. no_vest
5. gloves
6. no_gloves

## Adding Images

1. Place images (jpg/png) in:
   - `images/train/`  (80% of your images)
   - `images/val/`    (20% of your images)

2. Create YOLO format labels:
   - File: `labels/train/imagename.txt` (same name as image)
   - Format: `<class_id> <x_center> <y_center> <width> <height>`
   - All values are normalized (0.0 - 1.0)

   Example (imagename.txt):
   ```
   0 0.5 0.5 0.3 0.4    # person at center, 30% wide, 40% tall
   1 0.6 0.4 0.1 0.15   # helmet in upper right
   ```

## Tools for Annotation

- **Roboflow**: https://roboflow.com (webUI, easiest)
- **LabelImg**: https://github.com/heartexlabs/labelImg (local)
- **CVAT**: https://www.cvat.ai (web-based)

## Training

```bash
python train_simple.py --dataset ./dataset --epochs 100
```
