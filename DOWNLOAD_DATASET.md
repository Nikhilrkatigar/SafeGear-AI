# 📥 Download PPE Dataset

## Option 1: Download from Roboflow (EASIEST - 5 minutes)

### Steps:

1. **Go to this link**:
   ```
   https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/1
   ```

2. **Click "Download"** (blue button)

3. **Select format: "YOLOv8"**

4. **Choose size** (recommended: "640x640"):
   ```
   Small (416x416) - Fast training, lower accuracy
   Medium (640x640) - Balanced (RECOMMENDED)
   Large (1024x1024) - Slow, highest accuracy
   ```

5. **Click "Download Zip"** button
   - Wait for download (2-3 minutes, ~200MB)
   - Save to your Downloads folder

6. **Extract the zip**:
   - Right-click → Extract All
   - Extract to: `d:\hack\hackathon\ppe-detection\`
   - You should see a folder like: `Construction-Site-Safety-1`

7. **Rename or use it**:
   - Either rename to `dataset`, or
   - Train directly with the folder name:
   ```bash
   python train_simple.py --dataset "./Construction-Site-Safety-1" --epochs 100
   ```

---

## Option 2: Create Minimal Sample Dataset (for testing)

If you just want to test the training pipeline without a full dataset:

```bash
python train_simple.py --create-sample
```

This creates: `sample_ppe_dataset/` with empty structure

**⚠️ Note**: This won't produce a good model - it's just for testing!

---

## Option 3: Use Your Own Images

1. **Collect 50+ images** of:
   - Workers with helmets
   - Workers without helmets
   - Workers with vests
   - Workers without vests

2. **Annotate using LabelImg**:
   ```bash
   pip install labelImg
   labelImg
   ```

3. **Create YOLO structure**:
   ```
   mydataset/
   ├── images/
   │   ├── train/
   │   │   ├── img1.jpg
   │   │   └── ...
   │   └── val/
   │       └── img50.jpg
   ├── labels/
   │   ├── train/
   │   │   ├── img1.txt
   │   │   └── ...
   │   └── val/
   │       └── img50.txt
   └── data.yaml
   ```

4. **Create `data.yaml`**:
   ```yaml
   path: mydataset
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
   ```

5. **Train**:
   ```bash
   python train_simple.py --dataset ./mydataset --epochs 100
   ```

---

## ⚡ Quick Fix (Next Step)

**After downloading from Roboflow:**

```bash
# Windows PowerShell
python train_simple.py --dataset "./Construction-Site-Safety-1" --epochs 100
```

Or if you renamed the folder to `dataset/`:

```bash
python train_simple.py --dataset "./dataset" --epochs 100
```

---

## ❓ Need Help?

**Dataset structure not right?**
- Make sure folder contains: `images/`, `labels/`, and `data.yaml`

**Download link doesn't work?**
- Try: https://universe.roboflow.com/ → Search "construction site safety"

**Want faster training?**
```bash
# Quick test (15 min)
python train_simple.py --dataset "./dataset" --epochs 30 --batch-size 8
```

---

## ✅ When Ready to Train

Once you have the dataset:

```bash
# Standard training (1-2 hours)
python train_simple.py --dataset "./Construction-Site-Safety-1" --epochs 100 --batch-size 16

# Or if folder is named "dataset"
python train_simple.py --dataset "./dataset" --epochs 100
```

That's it! Model will be saved to: `models/ppe_model.pt`
