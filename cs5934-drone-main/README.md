# cs5934-drone

This is the main repository for our CS 5934 capstone project. The project is built around a Crazyflie 2.1+ drone equipped with an AI-Deck, and covers everything from low-level flight control and sensor logging to a web-based control interface and deep learning for agricultural yield prediction. The general idea is to fly the drone over crops (strawberries, in our case), capture aerial imagery, and then run that imagery through trained models to estimate yield. Along the way we built out a fair amount of tooling for controlling the drone, streaming its camera, logging telemetry, and visualizing flight data.

We use `uv` for dependency management. Run `uv sync` to install everything from the lockfile. The full dependency list is in `pyproject.toml`.

> For grading, see the `Running` section at the end of this file.

## Flight Scripts

The `flight/` directory has the scripts we use to actually fly the drone. These all connect over Crazyradio and use `cflib`'s MotionCommander for movement.

- `hover.py` takes off and hovers at a set height, useful for testing and sanity checks before doing anything more complex.
- `box.py` flies a box pattern, which we used a lot for testing position estimation and making sure the drone tracks reliably in a confined space.
- `scan360.py` is the one we use for data collection. It takes off, does a full 360 rotation, and captures frames from the AI-Deck camera at intervals during the rotation. The captured frames go into `flight/scans/`. This is how we get the aerial imagery that feeds into DeepYield.

## Camera Firmware

The `camera_fw/` directory has everything related to the AI-Deck's WiFi camera. The drone runs a custom firmware (`wifi_streamer.bin`) on the GAP8 chip that streams JPEG frames over WiFi. `flash_gap8.py` handles flashing that firmware onto the deck, `check_deck_status.py` and `check_socket.py` are diagnostic utilities for verifying the deck is responsive, and `view_stream.py` opens a live OpenCV window showing the camera feed. You need to be connected to the AI-Deck's WiFi network for any of this to work.

## Standalone Dashboard

The `standalone/` directory has a self-contained tkinter GUI for flying and monitoring the drone. `dashboard.py` gives you live telemetry readouts (position, attitude, battery, temperature, pressure, altitude, z-range), a top-down position canvas that draws the drone's path in real time, and buttons for takeoff, landing, box patterns, and 360 scans. It connects over Crazyradio the same way the flight scripts do.

The dashboard also has integrated data logging. When you connect to the drone it automatically starts recording all sensor data to a timestamped CSV file in `standalone/trips/`. Each connection session is treated as one trip. The CSV captures position, attitude, barometer, battery, accelerometer, and gyroscope readings at 100ms intervals, so you get a full record of every flight.

There's a Trip History tab that lets you browse past trips and visualize them with matplotlib graphs embedded right in the UI. You can select any saved trip from a dropdown and toggle which graphs to show: a top-down flight path trace (X vs Y with start/end markers), attitude over time, temperature, pressure, battery, and acceleration. The graphs use a dark theme that matches the rest of the dashboard. The idea was to have one place where you can both fly the drone and review past flights without switching tools.

## Data Logging

The `datalogging/` directory has `logdata.py`, which is a standalone command-line sensor logger that predates the dashboard integration. It connects to the Crazyflie and logs barometer, IMU, magnetometer, stabilizer, and battery data to CSV. It's useful if you just want raw sensor dumps without the GUI. The output format is slightly different from the dashboard's trip logs (it includes magnetometer and thrust but not position estimates), so the two aren't directly interchangeable. `profiler.py` has some performance profiling utilities.

## Website

The `website/` directory is a Flask application that provides a browser-based interface for the whole system. It has pages for controlling the drone, viewing the camera stream, uploading images for yield prediction, and visualizing results. The backend integrates with Google's Gemini API for code generation features (you can describe a flight pattern in natural language and it generates the corresponding drone control code). The templates are in `website/templates/` and cover the main landing page, drone control, streaming viewer, image upload, and yield visualization views.

## DeepYield

The `DeepYield/` directory is where the machine learning work lives. This is adapted from the DeepYield framework for predicting crop yields, which we retrained for strawberry counting from drone imagery.

- `train_hybrid_strawberries.py` trains a hybrid CNN model on strawberry images to predict fruit counts.
- `train_hybrid_color_strawberries.py` does the same but operates on color-segmented images, which turned out to improve accuracy.
- `train_3DCNN.py` and `train_lstm.py` are alternative architectures we experimented with for capturing temporal and spatial patterns.
- `predict_strawberries.py` runs inference on new images using the trained models.
- The `training/` directory has saved model checkpoints (baseline, time-split, and color-time-split variants).
- `LoadInputData.py`, `MaskConcat.py`, `MosaicTiles.py`, and `ClipCounties.py` are data preprocessing utilities inherited from the original DeepYield codebase.

The `figures/` directory under DeepYield has the training and evaluation graphs from our runs.

## Authors

- [Declan McCue](https://www.github.com/deccylol/)
- [James Meyer](https://github.com/Jmm323)
- [Wesley Black](https://github.com/RedThse)
- [Jonathan Borghese](https://github.com/JPBorghese)
- [Shin-Shyang Kao](https://github.com/EthanKao09)

## Running

First, run `uv sync` to setup the environment. 
`uv run python standalone/dashboard.py` will show the dashboard analytics, and real time drone data when connected. `uv run flask --app website/app run --port 8080` Will run the website. You can use any port (other than `5000` as this is what the drone stream comes through on).