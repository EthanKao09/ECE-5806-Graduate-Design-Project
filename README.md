# Strawberry Detection with YOLO-NAS

**ECE 5806 Graduate Design Project · Ethan Kao**

An object-detection model that finds strawberries in field images: a building block for automated harvest monitoring and yield estimation.

![Results dashboard](archive/strawberry_dashboard.png)

## Results

Best validation run, out of 8 training experiments (50 epochs each):

| Metric | Value |
|---|---|
| mAP@0.50 | **0.69** |
| Recall@0.50 | **0.92** |

Training logs and TensorBoard event files for every run are in `archive/checkpoints/`.

## How it works

1. **Data prep.** Bounding-box annotations exported from CVAT (`annotations.xml`, 475 boxes) are converted to YOLO format and split into train, validation and test sets.
2. **Model.** YOLO-NAS-S from Deci's [SuperGradients](https://github.com/Deci-AI/super-gradients), single class (`strawberry`).
3. **Training.**
   - PPYoloE loss and AdamW with weight decay
   - Linear warm-up, then cosine learning-rate decay
   - EMA weights
   - mAP@0.50 tracked each epoch to keep the best checkpoint
4. **Prediction.** Detections are filtered at 80% confidence and visualized on the test images.

## Repo layout

```
archive/
  ripe_strawberries_yolo_nas_train_predict_FINAL.ipynb   Final training + prediction notebook
  ripe-strawberries-yolo-nas-train-predict.ipynb         Earlier version
  checkpoints/          Logs for all 8 training runs
  annotations.xml       CVAT bounding-box labels
  strawberry_dashboard.png
```

**Tech:** Python · YOLO-NAS · SuperGradients · PyTorch · Jupyter

The image dataset and model weights (about 245 MB per checkpoint) are not included because of GitHub's file-size limits.
