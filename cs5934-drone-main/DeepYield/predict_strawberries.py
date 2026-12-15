import argparse
import json
import os
import sys
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
import cv2
import numpy as np
import tensorflow as tf
from keras import backend as K

# -----------------------------
# Model/input config
# -----------------------------
IMAGE_SHAPE = (70, 160)  # height, width
SEQUENCE_LEN = 7


def PCC(y_true, y_pred):
    x = y_true
    y = y_pred
    mx = K.mean(x)
    my = K.mean(y)
    xm, ym = x - mx, y - my
    r_num = K.sum(tf.multiply(xm, ym))
    r_den = K.sqrt(tf.multiply(K.sum(K.square(xm)), K.sum(K.square(ym))))
    return r_num / (r_den + K.epsilon())


def create_model(channels=1):
    model = tf.keras.models.Sequential([
        tf.keras.layers.ConvLSTM2D(
            filters=10,
            kernel_size=(3, 3),
            input_shape=(SEQUENCE_LEN, IMAGE_SHAPE[0], IMAGE_SHAPE[1], channels),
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
    
    model.compile(optimizer="adam", loss="mean_squared_error", metrics=[PCC])
    return model


def get_latest_checkpoint(run_dir):
    index_files = [
        os.path.join(run_dir, f)
        for f in os.listdir(run_dir)
        if f.startswith("cp-") and f.endswith(".ckpt.index")
    ]

    if not index_files:
        raise FileNotFoundError(
            f"No TensorFlow checkpoint found in: {run_dir}\n"
            "Expected files like cp-0020.ckpt.index and cp-0020.ckpt.data-*."
        )

    def checkpoint_num(path):
        name = os.path.basename(path)
        return int(name.split("-")[1].split(".")[0])

    latest_index = max(index_files, key=checkpoint_num)

    return latest_index[:-len(".index")]


def load_sequence(image_dir, color=False):
    files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if len(files) < SEQUENCE_LEN:
        raise ValueError(f"Need at least {SEQUENCE_LEN} images, found {len(files)} in {image_dir}")

    # Use the latest 7 images alphabetically. For YYYY-MM-DD filenames, this is the latest 7 days.
    selected = files[-SEQUENCE_LEN:]
    frames = []

    for filename in selected:
        path = os.path.join(image_dir, filename)
        read_mode = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
        img = cv2.imread(path, read_mode)

        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")

        img = cv2.resize(img, (IMAGE_SHAPE[1], IMAGE_SHAPE[0]))
        img = img.astype(np.float32) / 255.0

        if color:
            # OpenCV loads BGR; convert to RGB for more standard channel ordering.
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = np.expand_dims(img, axis=-1)

        frames.append(img)

    X = np.array([frames], dtype=np.float32)
    return X, selected


def main():
    parser = argparse.ArgumentParser(
        description="Run strawberry yield/count prediction from a trained DeepYield checkpoint."
    )
    parser.add_argument(
        "image_dir",
        help="Folder containing at least 7 input images. Uses the latest 7 sorted filenames."
    )
    parser.add_argument(
        "--run-dir",
        default=os.path.join("training", "strawberry_baseline"),
        help="Training run directory containing checkpoint files. Default: training/strawberry_baseline"
    )
    parser.add_argument(
        "--color",
        action="store_true",
        help="Use this only with a model trained on color images. Default is grayscale."
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write JSON output. If omitted, JSON is printed only."
    )
    args = parser.parse_args()

    channels = 3 if args.color else 1
    model = create_model(channels=channels)

    checkpoint = get_latest_checkpoint(args.run_dir)
    model.load_weights(checkpoint).expect_partial()

    X, selected_files = load_sequence(args.image_dir, color=args.color)
    pred = model.predict(X)
    predicted_yield = float(pred[0][0])

    result = {
        "predicted_yield": predicted_yield,
        "rounded_predicted_yield": int(round(predicted_yield)),
        "input_images": selected_files,
        "model_run_dir": args.run_dir,
        "checkpoint": checkpoint,
        "mode": "color" if args.color else "grayscale"
    }

    result_json = json.dumps(result, indent=2)
    print(result_json)

    if args.output_json:
        with open(args.output_json, "w") as f:
            f.write(result_json + "\n")


if __name__ == "__main__":
    main()
