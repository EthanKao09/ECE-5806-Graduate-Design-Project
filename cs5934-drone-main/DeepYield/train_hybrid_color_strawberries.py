import os
import sys
import json
import argparse

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras import backend as K

# -----------------------------
# Config
# -----------------------------
COLOR_DATA_DIR = "Color Images"
IMAGE_DIR = os.path.join(COLOR_DATA_DIR, "RGB-1-2021-dated")
JSON_PATH = os.path.join(COLOR_DATA_DIR, "RGB-1-2021-dated-trimmed.json")
COUNTS_CSV = os.path.join("Capstone Dataset", "strawberry_counts.csv")

IMAGE_SHAPE = (70, 160)
SEQUENCE_LEN = 7
EPOCHS = 20
BATCH_SIZE = 2
CHANNELS = 3


# -----------------------------
# Metric
# -----------------------------
def PCC(y_true, y_pred):
    x = y_true
    y = y_pred
    mx = K.mean(x)
    my = K.mean(y)
    xm, ym = x - mx, y - my
    r_num = K.sum(tf.multiply(xm, ym))
    r_den = K.sqrt(tf.multiply(K.sum(K.square(xm)), K.sum(K.square(ym))))
    return r_num / (r_den + K.epsilon())


# -----------------------------
# Load and verify data
# -----------------------------
def load_strawberry_metadata():
    counts_df = pd.read_csv(COUNTS_CSV)

    with open(JSON_PATH, "r") as f:
        json_data = json.load(f)

    json_files = {img["file_name"] for img in json_data["images"]}
    csv_files = set(counts_df["filename"])
    dir_files = {
        f for f in os.listdir(IMAGE_DIR)
        if f.lower().endswith(".jpg")
    }

    assert len(json_files) == 199, f"JSON has {len(json_files)} images"
    assert len(csv_files) == 199, f"CSV has {len(csv_files)} images"
    assert len(dir_files) == 199, f"Image dir has {len(dir_files)} images"

    assert json_files == csv_files == dir_files, "Filename mismatch between JSON, CSV, and image folder"

    counts_df = counts_df.sort_values("filename").reset_index(drop=True)
    return counts_df


# -----------------------------
# Build time-series windows
# -----------------------------
def build_sequences(counts_df):
    filenames = counts_df["filename"].tolist()
    counts = counts_df["count"].astype(float).tolist()

    X_windows = []
    y_labels = []

    for i in range(SEQUENCE_LEN - 1, len(filenames)):
        window = filenames[i - SEQUENCE_LEN + 1:i + 1]
        label = counts[i]

        X_windows.append(window)
        y_labels.append([label])

    return np.array(X_windows), np.array(y_labels, dtype=np.float32)


# -----------------------------
# Image loading generator
# -----------------------------
class StrawberryColorGenerator(tf.keras.utils.Sequence):
    def __init__(self, sequences, labels, batch_size):
        self.sequences = sequences
        self.labels = labels
        self.batch_size = batch_size

    def __len__(self):
        return int(np.ceil(len(self.sequences) / float(self.batch_size)))

    def __getitem__(self, idx):
        batch_x = self.sequences[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_y = self.labels[idx * self.batch_size:(idx + 1) * self.batch_size]

        X = []

        for sequence in batch_x:
            frames = []

            for filename in sequence:
                path = os.path.join(IMAGE_DIR, filename)

                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(f"Could not read image: {path}")

                # cv2 loads BGR by default, so convert to RGB for normal color channel ordering.
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMAGE_SHAPE[1], IMAGE_SHAPE[0]))
                img = img.astype(np.float32) / 255.0

                frames.append(img)

            X.append(frames)

        return np.array(X, dtype=np.float32), np.array(batch_y, dtype=np.float32)


# -----------------------------
# Model
# -----------------------------
def create_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.ConvLSTM2D(
            filters=10,
            kernel_size=(3, 3),
            input_shape=(SEQUENCE_LEN, IMAGE_SHAPE[0], IMAGE_SHAPE[1], CHANNELS),
            padding="same",
            return_sequences=True
        ),
        tf.keras.layers.ConvLSTM2D(
            filters=10,
            kernel_size=(3, 3),
            padding="same",
            return_sequences=True
        ),
        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.Conv3D(16, (3, 3, 3), padding="same", activation="relu"),
        tf.keras.layers.MaxPooling3D((1, 2, 2), strides=(1, 2, 2)),

        tf.keras.layers.Conv3D(32, (3, 3, 3), padding="same", activation="relu"),
        tf.keras.layers.MaxPooling3D((1, 2, 2), strides=(1, 2, 2)),

        tf.keras.layers.Conv3D(64, (3, 3, 3), padding="same", activation="relu"),
        tf.keras.layers.MaxPooling3D((1, 2, 2), strides=(1, 2, 2)),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="linear")
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=[PCC]
    )

    return model


# -----------------------------
# Plotting
# -----------------------------
def save_scatter(model, generator, y_true, split_name, save_dir):
    y_pred = model.predict(generator)

    rmse = np.sqrt(np.mean((y_true[:, 0] - y_pred[:, 0]) ** 2))

    if len(y_true) > 1:
        r = np.corrcoef(y_true[:, 0], y_pred[:, 0])[0][1]
    else:
        r = 0

    plt.plot(y_true[:, 0], y_pred[:, 0], ".")
    plt.plot([0, max(y_true[:, 0])], [0, max(y_true[:, 0])], "-k")
    plt.xlabel("Observed strawberry count")
    plt.ylabel("Predicted strawberry count")
    plt.title(f"{split_name}: R={r:.2f}, RMSE={rmse:.2f}")
    plt.savefig(os.path.join(save_dir, f"{split_name}_scatter.png"), dpi=300)
    plt.close()

    return r, rmse


def plot_loss(history, save_dir):
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.title("Model loss")
    plt.ylabel("MSE loss")
    plt.xlabel("Epoch")
    plt.legend(["train", "validation"], loc="upper left")
    plt.savefig(os.path.join(save_dir, "loss.png"), dpi=300)
    plt.close()


# -----------------------------
# Split helpers
# -----------------------------
def make_random_split(sequences, labels):
    X_train, X_temp, y_train, y_temp = train_test_split(
        sequences,
        labels,
        test_size=0.3,
        random_state=1,
        shuffle=True
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=1,
        shuffle=True
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def make_time_split(sequences, labels):
    total = len(sequences)
    train_end = int(0.7 * total)
    val_end = int(0.85 * total)

    X_train = sequences[:train_end]
    y_train = labels[:train_end]

    X_val = sequences[train_end:val_end]
    y_val = labels[train_end:val_end]

    X_test = sequences[val_end:]
    y_test = labels[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test


# -----------------------------
# Main training
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Train DeepYield-style model on color strawberry images.")
    parser.add_argument("run_name", nargs="?", default="strawberry_color_time_split")
    parser.add_argument("--split", choices=["time", "random"], default="time")
    args = parser.parse_args()

    save_dir = os.path.join("training", args.run_name)
    os.makedirs(save_dir, exist_ok=True)

    counts_df = load_strawberry_metadata()
    sequences, labels = build_sequences(counts_df)

    print(f"Total images: {len(counts_df)}")
    print(f"Total sequences: {len(sequences)}")
    print(f"Sequence length: {SEQUENCE_LEN}")
    print(f"Image channels: {CHANNELS}")
    print(f"Split type: {args.split}")

    if args.split == "random":
        X_train, X_val, X_test, y_train, y_val, y_test = make_random_split(sequences, labels)
    else:
        X_train, X_val, X_test, y_train, y_val, y_test = make_time_split(sequences, labels)

    print(f"Train: {len(X_train)} sequences")
    print(f"Val:   {len(X_val)} sequences")
    print(f"Test:  {len(X_test)} sequences")

    train_gen = StrawberryColorGenerator(X_train, y_train, BATCH_SIZE)
    val_gen = StrawberryColorGenerator(X_val, y_val, BATCH_SIZE)
    test_gen = StrawberryColorGenerator(X_test, y_test, BATCH_SIZE)

    np.save(os.path.join(save_dir, "X_train_sequences.npy"), X_train)
    np.save(os.path.join(save_dir, "y_train.npy"), y_train)
    np.save(os.path.join(save_dir, "X_val_sequences.npy"), X_val)
    np.save(os.path.join(save_dir, "y_val.npy"), y_val)
    np.save(os.path.join(save_dir, "X_test_sequences.npy"), X_test)
    np.save(os.path.join(save_dir, "y_test.npy"), y_test)

    model = create_model()
    print(model.summary())

    checkpoint_path = os.path.join(save_dir, "cp-{epoch:04d}.ckpt")
    cp_callback = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        save_weights_only=True,
        verbose=1
    )

    history = model.fit_generator(
        generator=train_gen,
        epochs=EPOCHS,
        verbose=1,
        validation_data=val_gen,
        callbacks=[cp_callback]
    )

    np.save(os.path.join(save_dir, "history.npy"), history.history)

    train_r, train_rmse = save_scatter(model, train_gen, y_train, "train", save_dir)
    val_r, val_rmse = save_scatter(model, val_gen, y_val, "val", save_dir)
    test_r, test_rmse = save_scatter(model, test_gen, y_test, "test", save_dir)

    plot_loss(history, save_dir)

    print("Final results:")
    print(f"Train R: {train_r:.3f}, Train RMSE: {train_rmse:.3f}")
    print(f"Val   R: {val_r:.3f}, Val   RMSE: {val_rmse:.3f}")
    print(f"Test  R: {test_r:.3f}, Test  RMSE: {test_rmse:.3f}")


if __name__ == "__main__":
    main()
