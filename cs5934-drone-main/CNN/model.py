import os
import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Parameters
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 60


# Paths
IMAGE_DIR = "dataset/colored_images"
LABEL_FILE = "dataset/strawberry_counts.csv"

# Load labels
df = pd.read_csv(LABEL_FILE)

# Load images + labels
images = []
labels = []

for _, row in df.iterrows():
    img_path = os.path.join(IMAGE_DIR, row['filename'])
    
    if os.path.exists(img_path):
        img = load_img(img_path, target_size=IMG_SIZE)
        img = img_to_array(img) / 255.0  # normalize
        
        images.append(img)
        labels.append(row['count'])

X = np.array(images)
y = np.array(labels)

# Train/test split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build CNN model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1)  # Regression output (yield)
])

# Compile model
model.compile(
    optimizer='adam',
    loss='mse',   # Mean Squared Error for regression
    metrics=['mae']
)

# Train model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# Save model
model.save("yield_model_50.h5")

# Evaluate
loss, mae = model.evaluate(X_val, y_val)
print(f"Validation MAE: {mae}")

# Predict example
def predict_image(image_path):
    img = load_img(image_path, target_size=IMG_SIZE)
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    return prediction[0][0]

# Example usage
print(predict_image("dataset/images/2021-04-23_13-42.jpg"))