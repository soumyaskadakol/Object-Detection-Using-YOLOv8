import tensorflow as tf
from tensorflow.keras import layers, models

def create_model(input_shape=(224, 224, 3), num_classes=5):

    model = models.Sequential([

        layers.Input(shape=input_shape),

        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(256, activation='relu'),

        layers.Dropout(0.5),

        # Output layer
        layers.Dense(num_classes, activation='softmax')

    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


print("\n" + "=" * 70)
print("BUILDING SIMPLE OBJECT DETECTOR")
print("=" * 70)

# Create model
model = create_model()

# Print summary
model.summary()

print("\n✓ Model created successfully!")