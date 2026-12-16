# Strawberry detection with YOLO-NAS (ECE 5806 Graduate Design Project)

I trained an object detector to find strawberries in field images. The long-term goal is counting fruit for harvest planning without someone walking the rows.

![dashboard](archive/strawberry_dashboard.png)

<img src="cs5934-drone-main/DeepYield/training/strawberry_color_time_split/test_scatter.png" alt="color test results" width="49%"> <img src="cs5934-drone-main/DeepYield/training/strawberry_time_split/test_scatter.png" alt="grayscale test results" width="49%">

Strawberry count model from the drone project below, tested on the latest dates. Color images on the left, grayscale on the right.

## How it went

I ran 8 training runs of 50 epochs each while tuning settings. The best validation run reached:

- mAP@0.5: 0.69
- recall@0.5: 0.92

The logs and TensorBoard files for every run are in `archive/checkpoints/`.

## Steps

1. Converted the CVAT bounding boxes (`annotations.xml`, 475 boxes) into YOLO format and split them into train, val and test sets.
2. Trained YOLO-NAS-S from SuperGradients with one class:
   - PPYoloE loss and AdamW
   - Warm-up, then a cosine learning rate
   - EMA weights
3. Ran predictions on the test images, keeping detections above 80% confidence.

The final notebook is `archive/ripe_strawberries_yolo_nas_train_predict_FINAL.ipynb`. The other notebook is an earlier version.

I left out the images and the trained weights. Each checkpoint is about 245 MB, which is over GitHub's limit.

## The drone project

The `cs5934-drone-main` folder is my CS 5934 capstone, built in a team of five. The idea was to fly a small drone over strawberries, take pictures and estimate the yield from them. We used a Crazyflie 2.1+ with an AI-Deck camera.

- `flight`: scripts to hover, fly a box pattern, and turn 360 degrees while saving camera frames
- `camera_fw`: firmware and tools for streaming the camera over WiFi
- `standalone`: a desktop dashboard that flies the drone, shows live sensor data and logs each flight to a CSV file
- `website`: a Flask site for the camera stream, image uploads and yield predictions. It can also turn a written flight request into drone code with Gemini.
- `DeepYield`: models that predict a strawberry count from 7 images in a row, adapted from the open-source DeepYield project

We trained the count model on 199 synthetic drone images. When we tested it on the latest dates, color images worked better than grayscale. The error (RMSE) was 4.66 strawberries instead of 5.24. It still guessed too high when there were few strawberries.

The folder's own README lists the team and explains how to run everything. The trained count models aren't included, so the website can't make predictions without training them first.
