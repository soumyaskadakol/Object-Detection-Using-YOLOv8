import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models

print("\n" + "=" * 70)
print("TRAINING SIMPLE OBJECT DETECTOR")
print("=" * 70)

# Create simple CNN model
model = models.Sequential([

    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(256, activation='relu'),

    layers.Dropout(0.5),

    layers.Dense(5, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n✓ Model compiled successfully!")

# Create dummy training data
X_train = np.random.rand(80, 224, 224, 3).astype(np.float32)

y_train = tf.keras.utils.to_categorical(
    np.random.randint(0, 5, 80),
    num_classes=5
)

print("\n✓ Dummy dataset created!")

# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=3,
    batch_size=8
)

# Save model
model.save('models/simple_detector.h5')

print("\n✓ Model training completed!")
print("✓ Model saved to: models/simple_detector.h5")