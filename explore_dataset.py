import os
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

print("\n" + "=" * 70)
print("DATASET EXPLORATION")
print("=" * 70)

# Paths
train_path = Path('data/train/images')
val_path = Path('data/val/images')
test_path = Path('data/test/images')

# Count images
train_count = len(list(train_path.glob('*.jpg')))
val_count = len(list(val_path.glob('*.jpg')))
test_count = len(list(test_path.glob('*.jpg')))

print(f"\n[Dataset Statistics]")
print(f"  Training images:   {train_count}")
print(f"  Validation images: {val_count}")
print(f"  Test images:       {test_count}")
print(f"  Total images:      {train_count + val_count + test_count}")

# Analyze image properties
print(f"\n[Image Properties Analysis]")

image_sizes = []

for img_path in list(train_path.glob('*.jpg'))[:5]:

    image = cv2.imread(str(img_path))

    if image is not None:
        h, w = image.shape[:2]
        image_sizes.append((h, w))
        print(f"  {img_path.name}: {w}x{h}")

# Class distribution
print(f"\n[Class Distribution]")

annotation_path = Path('data/train/annotations')

class_counts = {}

for anno_file in annotation_path.glob('*.txt'):

    with open(anno_file, 'r') as f:

        for line in f:

            class_name = line.strip().split(',')[0]

            if class_name in class_counts:
                class_counts[class_name] += 1
            else:
                class_counts[class_name] = 1

for class_name, count in sorted(class_counts.items()):
    print(f"  {class_name:12s}: {count:3d} objects")

print("\n" + "=" * 70)
print("DATASET EXPLORATION COMPLETED")
print("=" * 70)