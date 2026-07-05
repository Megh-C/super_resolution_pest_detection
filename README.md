# Super-Resolution-Assisted Pest Detection

A study measuring how much object-detection accuracy is lost to real-world image degradation (blur, noise, compression) — and how much of that loss can be recovered at **inference time**, without retraining the detector, by inserting a super-resolution restoration step ahead of it.

## Overview

Agricultural pest-detection cameras often capture low-quality images due to motion blur, sensor noise, compression, and distance from the subject. This degrades the accuracy of object detectors trained on clean data. This project quantifies that degradation and evaluates a frozen, off-the-shelf super-resolution model as a lightweight fix — without touching the detector itself.

**Pipeline:**

1. Filter the IP102 pest-detection dataset down to classes with sufficient samples
2. Convert annotations to YOLO format with a stratified per-class train/val split
3. Fine-tune a COCO-pretrained **YOLOv8s** on high-resolution (HR) images only
4. Synthetically degrade images using randomized multi-artifact augmentation to simulate poor field capture → **LR** set
5. Restore the LR set with a frozen, pretrained **Real-ESRGAN x4plus** model → **SR** set
6. Evaluate the same trained detector on identical held-out HR / LR / SR test sets and compare

## Results

| Metric | HR (baseline) | LR (degraded) | SR (restored) |
|---|---|---|---|
| Precision | 0.738 | 0.578 | 0.638 |
| Recall | 0.732 | 0.539 | 0.633 |
| mAP@0.5 | 0.758 | 0.519 | 0.643 |
| mAP@0.5:0.95 | 0.482 | 0.318 | 0.395 |

- Realistic degradation drops mAP@0.5 by **31.5%** relative to the HR baseline.
- A frozen, non-fine-tuned Real-ESRGAN pass recovers **~52% of the lost mAP@0.5**, with **zero detector retraining**.

## Dataset

- **IP102** pest-detection benchmark, filtered to 25 classes with ≥200 images each (13,554 images), to keep per-class evaluation statistically meaningful.
- Final YOLO-format split: **10,834 train / 2,719 val** images.
- HR, LR, and SR test sets are built from the exact same 2,719 held-out images — no train/val leakage across any of the three conditions.

## Tech Stack

- **Detection:** YOLOv8s (Ultralytics), COCO-pretrained, fine-tuned end-to-end
- **Super-resolution:** Real-ESRGAN x4plus (RRDBNet, 23 blocks), used frozen/zero-shot
- **Degradation simulation:** Albumentations (blur, noise, downscale, JPEG compression — 4 randomized pipelines)
- **Core:** PyTorch, OpenCV, NumPy, pandas, scikit-image, Matplotlib

## Key Design Decisions

- **SR is applied only at inference, not training** — isolating the question "how much does a fixed SR preprocessing step recover for a detector that never saw degraded data," matching a realistic deployment scenario (fixed detector + swappable preprocessing).
- **Randomized, multi-artifact degradation** instead of simple bicubic downsampling, to stay consistent with the type of degradation Real-ESRGAN was itself trained to invert.
- **Leakage-safe evaluation** — LR/SR test sets are derived strictly from the pre-computed validation split, guaranteeing apples-to-apples comparison across all three conditions.
- Evaluated through downstream detection metrics (precision/recall/mAP) rather than pixel-fidelity metrics (PSNR/SSIM) — a task-aligned rather than perceptual-quality-aligned evaluation choice.

## Pipeline Scripts

| Script | Purpose |
|---|---|
| `count_image_per_class_1.py` | Count images per class from the raw dataset |
| `calc_classes_above_threshold_2.py` | Check class counts against the minimum-sample threshold |
| `find_valid_classes_3.py` | Identify classes meeting the threshold |
| `filter_ip102_4.py` | Filter dataset to valid classes only |
| `build_yolo_dataset_5.py` | Convert annotations to YOLO format, stratified split |
| `train_yolo_6.py` | Fine-tune YOLOv8s on HR training data |
| `degrade_images_7.py` | Generate synthetically degraded (LR) images |
| `run_realesrgan_8.py` | Restore LR images with Real-ESRGAN (SR) |
| `create_test_sets_9.py` | Build leakage-safe HR/LR/SR test sets |
| `compare_metrics_10.py` | Evaluate and compare detection metrics across all three sets |

## Setup

```bash
pip install -r requirements.txt
```

Run the pipeline scripts in numerical order (1 → 10) as listed above.
