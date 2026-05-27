import shutil
from pathlib import Path

# Class mapping
classes = {
    'person': 0,
    'car': 1,
    'dog': 2,
    'cat': 3,
    'chair': 4
}

print("\n" + "=" * 70)
print("CONVERTING DATASET TO YOLO FORMAT")
print("=" * 70)

# Process train and validation sets
for split in ['train', 'val']:

    image_src = Path(f'data/{split}/images')
    anno_src = Path(f'data/{split}/annotations')

    image_dst = Path(f'yolo_dataset/images/{split}')
    label_dst = Path(f'yolo_dataset/labels/{split}')

    image_files = list(image_src.glob('*.jpg'))

    print(f"\nProcessing {split} dataset...")

    for img_file in image_files:

        # Copy image
        shutil.copy(
            img_file,
            image_dst / img_file.name
        )

        # Read annotation
        anno_file = anno_src / f"{img_file.stem}.txt"

        yolo_lines = []

        if anno_file.exists():

            with open(anno_file, 'r') as f:

                for line in f:

                    parts = line.strip().split(',')

                    class_name = parts[0]

                    x1, y1, x2, y2 = map(float, parts[1:])

                    # Convert to YOLO format
                    img_width = 640
                    img_height = 480

                    x_center = ((x1 + x2) / 2) / img_width
                    y_center = ((y1 + y2) / 2) / img_height

                    width = (x2 - x1) / img_width
                    height = (y2 - y1) / img_height

                    class_id = classes[class_name]

                    yolo_lines.append(
                        f"{class_id} "
                        f"{x_center:.6f} "
                        f"{y_center:.6f} "
                        f"{width:.6f} "
                        f"{height:.6f}\n"
                    )

        # Save YOLO annotation
        yolo_file = label_dst / f"{img_file.stem}.txt"

        with open(yolo_file, 'w') as f:
            f.writelines(yolo_lines)

    print(f"✓ {split} conversion completed!")

print("\n✓ YOLO dataset ready!")