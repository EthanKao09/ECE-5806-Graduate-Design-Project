# Strawberry detection with YOLO-NAS (ECE 5806 Graduate Design Project)

I trained an object detector to find strawberries in field images. The long-term goal is counting fruit for harvest planning without someone walking the rows.

![dashboard](archive/strawberry_dashboard.png)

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
