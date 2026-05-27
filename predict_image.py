import tensorflow as tf
import numpy as np
import cv2
from pathlib import Path

print("\n" + "=" * 70)
print("TESTING TRAINED MODEL")
print("=" * 70)

# Load model
model = tf.keras.models.load_model(
    'models/simple_detector.h5'
)

print("✓ Model loaded successfully!")

# Load test image
test_image_path = sorted(
    list(Path('data/test/images').glob('*.jpg'))
)[0]

print(f"\nUsing image: {test_image_path.name}")

image = cv2.imread(str(test_image_path))

# Resize image
image_resized = cv2.resize(image, (224, 224))

# Normalize
input_image = image_resized.astype(np.float32) / 255.0

# Add batch dimension
input_image = np.expand_dims(input_image, axis=0)

# Predict
prediction = model.predict(input_image)

predicted_class = np.argmax(prediction)

classes = ['person', 'car', 'dog', 'cat', 'chair']

print("\nPrediction Results:")
print(f"  Predicted Class: {classes[predicted_class]}")
print(f"  Confidence: {np.max(prediction):.4f}")

print("\n✓ Prediction completed successfully!")