import os
import numpy as np
from PIL import Image, ImageDraw

def create_sample_dataset(num_images=100, split='train'):

    os.makedirs(f'data/{split}/images', exist_ok=True)
    os.makedirs(f'data/{split}/annotations', exist_ok=True)

    classes = ['person', 'car', 'dog', 'cat', 'chair']

    print(f"\nCreating {split} dataset ({num_images} images)...")

    for img_idx in range(num_images):

        image = Image.new('RGB', (640, 480), color='white')
        draw = ImageDraw.Draw(image)

        num_objects = np.random.randint(1, 5)

        annotation_lines = []

        for obj_idx in range(num_objects):

            x1 = np.random.randint(0, 400)
            y1 = np.random.randint(0, 300)
            x2 = np.random.randint(x1 + 50, 640)
            y2 = np.random.randint(y1 + 50, 480)

            class_id = np.random.randint(0, len(classes))
            class_name = classes[class_id]

            draw.rectangle([x1, y1, x2, y2], outline='red', width=2)
            draw.text((x1, y1 - 10), class_name, fill='red')

            annotation_lines.append(
                f"{class_name},{x1},{y1},{x2},{y2}\n"
            )

        img_name = f"image_{img_idx:04d}.jpg"

        image.save(f'data/{split}/images/{img_name}')

        anno_name = f"image_{img_idx:04d}.txt"

        with open(f'data/{split}/annotations/{anno_name}', 'w') as f:
            f.writelines(annotation_lines)

        if (img_idx + 1) % 20 == 0:
            print(f"  ✓ Created {img_idx + 1}/{num_images} images")

    print(f"✓ {split.capitalize()} dataset created successfully!")

print("=" * 60)
print("CREATING SYNTHETIC DATASET FOR TESTING")
print("=" * 60)

create_sample_dataset(num_images=80, split='train')
create_sample_dataset(num_images=20, split='val')
create_sample_dataset(num_images=20, split='test')

print("\n✓ All datasets created!")

print("\nDataset Summary:")
print("  - Training: 80 images")
print("  - Validation: 20 images")
print("  - Test: 20 images")
print("  - Total: 120 images")