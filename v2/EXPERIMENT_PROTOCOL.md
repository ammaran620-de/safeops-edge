# V2 experiment protocol

## Primary question

How well does a lightweight image-backbone baseline classify one of the eight supplied safe / unsafe workplace behaviours from a 1–20 second CCTV clip?

## Model

MobileNetV3-Small initialized from ImageNet weights. Uniformly sample eight frames per clip, resize to 224×224, run each frame through the CNN and average frame logits. Train the model end-to-end using AdamW and class-weighted cross entropy. This is a lightweight video baseline, not a temporal action-recognition network.

## Split discipline

- Preserve the Voxel51 mirror's sample tags: 566 train and 125 test for the full published mirror.
- Carve a deterministic stratified 15% validation subset out of the train partition.
- Select the checkpoint on validation macro F1.
- Evaluate the held-out test split after training; do not use test metrics to select checkpoints or thresholds.
- The source represents two cameras at one site. Results do not establish cross-camera or cross-site generalisation. The manifest currently records sample-level train/test tags, not a separately verified physical camera/site holdout.

## Published comparison (not this run)

The related *Unsafe-Net* paper reports 95.81% classification accuracy using YOLOv4 + ConvLSTM on the four unsafe classes, with 64 held-out unsafe clips. This is useful context but is not directly comparable with V2: V2 classifies all eight safe/unsafe labels and evaluates the full 125-clip test partition using MobileNetV3-Small mean-logit pooling. Do not display 95.81% as a V2 metric. Reference: https://doi.org/10.1007/s11042-024-19276-8.

## Primary metrics

- Eight-class accuracy and balanced accuracy.
- Macro precision, macro recall and macro F1.
- Per-class precision, recall, F1 and support.
- Eight-class confusion matrix.
- Binary safe-vs-unsafe precision, recall and F1, obtained by grouping the four supplied unsafe labels.

## Runtime reporting

inference_ms_per_clip is measured on the selected hardware during test inference. It is a batch-run measurement with frame decoding excluded from the timer in the initial baseline. It must not be represented as end-to-end camera-to-alert latency. Record GPU/CPU, driver, PyTorch version, batch size and frame count in the run metadata before comparing devices.

## Acceptance / reporting rules

- Do not claim accuracy until a full 125-clip held-out test evaluation has completed.
- Pilot runs created with --limit-per-split must be labelled pilot and never quoted as the official score.
- Report the confusion matrix and class-wise recall. Overall accuracy alone can hide rare unsafe classes.
- Report unsafe recall and false negatives explicitly; missed unsafe behaviour is operationally important.
- A clip classifier cannot show where in the clip the unsafe behaviour occurred. Frame-level localization requires a different annotation set and model.
- Any site deployment requires an independent target-site dataset, calibration, human review and failure-mode testing.
