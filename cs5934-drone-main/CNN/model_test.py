import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

# Paths
IMAGE_DIR = "dataset/images"
LABEL_FILE = "dataset/strawberry_counts.csv"
MODEL_PATH = "yield_model.h5"

# Parameters
IMG_SIZE = (128, 128)

# Load model
model = load_model(MODEL_PATH)

# Load labels
df = pd.read_csv(LABEL_FILE)

y_true = []
y_pred = []

# Loop through dataset
for _, row in df.iterrows():
    img_path = os.path.join(IMAGE_DIR, row['filename'])

    if not os.path.exists(img_path):
        print(f"Skipping missing file: {img_path}")
        continue

    # Load + preprocess image
    img = load_img(img_path, target_size=IMG_SIZE)
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img, verbose=0)[0][0]

    y_true.append(row['count'])
    y_pred.append(pred)

# Convert to numpy
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# --- Plot 1: Actual vs Predicted ---
plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, alpha=0.7)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Actual vs Predicted Yield")

# Ideal line
min_val = min(y_true.min(), y_pred.min())
max_val = max(y_true.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--')

plt.grid()
plt.show()

# --- Plot 2: Error Distribution ---
errors = y_pred - y_true

plt.figure(figsize=(6,4))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error")
plt.ylabel("Count")
plt.title("Error Distribution")
plt.grid()
plt.show()