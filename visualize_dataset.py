import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

print("\n[Visualizing Sample Images with Annotations]")

train_image_path = Path('data/train/images')
train_anno_path = Path('data/train/annotations')

# Get first 6 images
image_files = sorted(list(train_image_path.glob('*.jpg')))[:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, img_file in enumerate(image_files):

    # Load image
    image = cv2.imread(str(img_file))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Load annotations
    anno_file = train_anno_path / f"{img_file.stem}.txt"

    if anno_file.exists():

        with open(anno_file, 'r') as f:

            for line in f:

                parts = line.strip().split(',')

                class_name = parts[0]

                x1, y1, x2, y2 = map(int, parts[1:])

                # Draw bounding box
                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    class_name,
                    (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    # Display
    axes[idx].imshow(image)
    axes[idx].set_title(img_file.name)
    axes[idx].axis('off')

plt.tight_layout()

plt.savefig(
    'outputs/dataset_samples.png',
    dpi=100,
    bbox_inches='tight'
)

plt.close()

print("✓ Sample images saved to: outputs/dataset_samples.png")