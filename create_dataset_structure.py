#!/usr/bin/env python3
"""
Create YOLO dataset structure with data.yaml
"""

import os
import sys

def create_dataset_structure(dataset_name="dataset"):
    """Create proper YOLO v8 dataset structure."""
    
    # Create directories
    dirs = [
        f"{dataset_name}/images/train",
        f"{dataset_name}/images/val",
        f"{dataset_name}/labels/train",
        f"{dataset_name}/labels/val"
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"✓ Created: {d}")
    
    # Create data.yaml
    data_yaml_content = """path: {0}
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
""".format(dataset_name)
    
    yaml_path = f"{dataset_name}/data.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(data_yaml_content)
    
    print(f"✓ Created: {yaml_path}")
    
    # Create README
    readme = f"""# {dataset_name}

PPE Detection Dataset in YOLO v8 format.

## Structure

```
{dataset_name}/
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
python train_simple.py --dataset ./{dataset_name} --epochs 100
```
"""
    
    readme_path = f"{dataset_name}/README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme)
    
    print(f"✓ Created: {readme_path}")
    
    print("\n" + "="*60)
    print(f"✅ Dataset structure created: {dataset_name}/")
    print("="*60)
    print(f"\nNext steps:")
    print(f"1. Add images to: {dataset_name}/images/train and {dataset_name}/images/val")
    print(f"2. Add labels to: {dataset_name}/labels/train and {dataset_name}/labels/val")
    print(f"3. Annotate using Roboflow: https://roboflow.com")
    print(f"4. Train: python train_simple.py --dataset ./{dataset_name}")
    print("\n" + "="*60)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create YOLO dataset structure")
    parser.add_argument("--name", default="dataset", help="Dataset folder name")
    args = parser.parse_args()
    
    create_dataset_structure(args.name)
