#!/usr/bin/env python3
"""
Create realistic synthetic PPE dataset with proper class distribution
"""

import os
import random
from pathlib import Path

def create_better_synthetic_dataset(output_dir="dataset", num_train=100, num_val=20):
    """
    Create synthetic PPE dataset with realistic class distribution.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Installing Pillow...")
        os.system("pip install pillow")
        from PIL import Image, ImageDraw, ImageFont
    
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("="*70)
    logger.info("CREATING REALISTIC SYNTHETIC PPE DATASET")
    logger.info("="*70)
    
    # Ensure directories
    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/images/val", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/val", exist_ok=True)
    
    # Class names
    classes = {
        0: "person",
        1: "helmet",
        2: "no_helmet",
        3: "safety_vest",
        4: "no_vest",
        5: "gloves",
        6: "no_gloves"
    }
    
    def draw_box(draw, x1, y1, x2, y2, color, width=3):
        """Draw a rectangle."""
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    
    def create_person_image(filename, include_helmet=True, include_vest=True, include_gloves=True):
        """Create synthetic image with person and PPE items."""
        width, height = 640, 480
        
        # Random background color
        bg_color = (random.randint(150, 220), random.randint(150, 220), random.randint(150, 220))
        img = Image.new('RGB', (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)
        
        annotations = []
        
        # Draw person (body) - center, large box
        person_x1, person_y1 = 150, 100
        person_x2, person_y2 = 490, 420
        person_color = (100, 120, 200)  # Blue body
        draw_box(draw, person_x1, person_y1, person_x2, person_y2, person_color, width=3)
        
        # Person annotation (normalized YOLO format)
        p_x_center = (person_x1 + person_x2) / 2 / width
        p_y_center = (person_y1 + person_y2) / 2 / height
        p_width = (person_x2 - person_x1) / width
        p_height = (person_y2 - person_y1) / height
        annotations.append(f"0 {p_x_center:.4f} {p_y_center:.4f} {p_width:.4f} {p_height:.4f}")
        
        # HELMET (top of person)
        if include_helmet and random.random() > 0.3:  # 70% chance
            helmet_x1 = person_x1 + 80
            helmet_y1 = person_y1 - 30
            helmet_x2 = person_x2 - 80
            helmet_y2 = person_y1 + 50
            helmet_color = (255, 200, 0)  # Yellow/orange helmet
            draw_box(draw, helmet_x1, helmet_y1, helmet_x2, helmet_y2, helmet_color, width=3)
            
            h_x_center = (helmet_x1 + helmet_x2) / 2 / width
            h_y_center = (helmet_y1 + helmet_y2) / 2 / height
            h_width = (helmet_x2 - helmet_x1) / width
            h_height = (helmet_y2 - helmet_y1) / height
            annotations.append(f"1 {h_x_center:.4f} {h_y_center:.4f} {h_width:.4f} {h_height:.4f}")
        else:
            annotations.append(f"2 {p_x_center:.4f} {(p_y_center - 0.1):.4f} 0.15 0.10")  # no_helmet
        
        # SAFETY VEST (middle of body)
        if include_vest and random.random() > 0.25:  # 75% chance
            vest_x1 = person_x1 + 50
            vest_y1 = person_y1 + 80
            vest_x2 = person_x2 - 50
            vest_y2 = person_y1 + 200
            vest_color = (255, 100, 0)  # Orange vest
            draw_box(draw, vest_x1, vest_y1, vest_x2, vest_y2, vest_color, width=3)
            
            v_x_center = (vest_x1 + vest_x2) / 2 / width
            v_y_center = (vest_y1 + vest_y2) / 2 / height
            v_width = (vest_x2 - vest_x1) / width
            v_height = (vest_y2 - vest_y1) / height
            annotations.append(f"3 {v_x_center:.4f} {v_y_center:.4f} {v_width:.4f} {v_height:.4f}")
        else:
            annotations.append(f"4 {p_x_center:.4f} {(p_y_center + 0.05):.4f} 0.20 0.25")  # no_vest
        
        # GLOVES (hands)
        if include_gloves and random.random() > 0.4:  # 60% chance
            # Left glove
            glove_l_x1 = person_x1 + 30
            glove_l_y1 = person_y1 + 250
            glove_l_x2 = person_x1 + 100
            glove_l_y2 = person_y1 + 320
            glove_color = (200, 200, 200)  # Gray gloves
            draw_box(draw, glove_l_x1, glove_l_y1, glove_l_x2, glove_l_y2, glove_color, width=2)
            
            # Right glove
            glove_r_x1 = person_x2 - 100
            glove_r_y1 = person_y1 + 250
            glove_r_x2 = person_x2 - 30
            glove_r_y2 = person_y1 + 320
            draw_box(draw, glove_r_x1, glove_r_y1, glove_r_x2, glove_r_y2, glove_color, width=2)
            
            # Glove annotations (average of both)
            g_x_center = ((glove_l_x1 + glove_l_x2 + glove_r_x1 + glove_r_x2) / 4) / width
            g_y_center = ((glove_l_y1 + glove_l_y2 + glove_r_y1 + glove_r_y2) / 4) / height
            g_width = 0.15
            g_height = 0.10
            annotations.append(f"5 {g_x_center:.4f} {g_y_center:.4f} {g_width:.4f} {g_height:.4f}")
        else:
            annotations.append(f"6 {p_x_center:.4f} {(p_y_center + 0.20):.4f} 0.20 0.10")  # no_gloves
        
        img.save(filename)
        return annotations
    
    # Create training set
    logger.info(f"Creating {num_train} training images...")
    for i in range(num_train):
        img_name = f"image_{i:04d}"
        img_path = f"{output_dir}/images/train/{img_name}.jpg"
        label_path = f"{output_dir}/labels/train/{img_name}.txt"
        
        # Random combinations of PPE
        has_helmet = random.random() > 0.3
        has_vest = random.random() > 0.2
        has_gloves = random.random() > 0.4
        
        annotations = create_person_image(img_path, has_helmet, has_vest, has_gloves)
        
        with open(label_path, 'w') as f:
            f.write('\n'.join(annotations))
        
        if (i + 1) % 25 == 0:
            print(f"  ✓ Created {i + 1}/{num_train}")
    
    # Create validation set
    logger.info(f"Creating {num_val} validation images...")
    for i in range(num_val):
        img_name = f"image_{num_train + i:04d}"
        img_path = f"{output_dir}/images/val/{img_name}.jpg"
        label_path = f"{output_dir}/labels/val/{img_name}.txt"
        
        has_helmet = random.random() > 0.3
        has_vest = random.random() > 0.2
        has_gloves = random.random() > 0.4
        
        annotations = create_person_image(img_path, has_helmet, has_vest, has_gloves)
        
        with open(label_path, 'w') as f:
            f.write('\n'.join(annotations))
    
    logger.info(f"✓ Validation set created")
    
    logger.info("\n" + "="*70)
    logger.info("DATASET READY!")
    logger.info("="*70)
    logger.info(f"Training images: {num_train}")
    logger.info(f"Validation images: {num_val}")
    logger.info(f"Classes: helmet, no_helmet, safety_vest, no_vest, gloves, no_gloves")
    logger.info(f"\nNext step:")
    logger.info(f"  python train_simple.py --dataset {output_dir} --epochs 50")
    logger.info("="*70)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create realistic PPE dataset")
    parser.add_argument("--output", default="dataset", help="Output directory")
    parser.add_argument("--train", type=int, default=100, help="Training images")
    parser.add_argument("--val", type=int, default=20, help="Validation images")
    args = parser.parse_args()
    
    create_better_synthetic_dataset(args.output, args.train, args.val)
