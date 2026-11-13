
# SMR: Scale-Aware Multi-Instance Refinement for Aerial Small-Object Detection

## Overview

SMR (Scale-Aware Multi-Instance Refinement) is a research-oriented object detection framework designed to improve small-object detection in aerial imagery.

Aerial object detection is challenging because objects frequently occupy only a small number of pixels, appear at different scales, and occur in densely populated scenes. Conventional detection pipelines may struggle to preserve useful spatial information and distinguish small targets in complex backgrounds.

SMR investigates a scale-aware refinement mechanism integrated into an ESOD-based detection architecture. The proposed refinement module processes segmentation-related prediction features through multiple convolutional branches with different dilation rates, followed by scale-aware feature weighting and residual fusion.

The primary objective is to improve feature representation for small aerial objects while retaining the underlying detector architecture.

## Proposed Method

### 1. Base Detection Architecture

SMR uses an ESOD-based detector with a YOLOv5m backbone architecture.

The detection framework consists of:

- **Backbone:** CSPDarknet-based feature extraction.
- **Neck:** Multi-scale feature aggregation using a PAN-FPN-like structure.
- **Detection head:** Multi-scale object prediction at P3, P4, and P5.
- **Segmentation-related components:** Segmenter and HeatMapParser modules.

The proposed refinement mechanism is integrated into the segmentation prediction pathway.

### 2. Scale-Aware Multi-Branch Refinement

The proposed SMR refinement module is designed to capture contextual information at different receptive-field scales.

It incorporates three parallel dilated convolution branches:

- Branch 1: Dilation rate 1.
- Branch 2: Dilation rate 2.
- Branch 3: Dilation rate 4.

These branches extract complementary contextual representations at different spatial scales.

### 3. Scale Attention and Feature Fusion

The outputs of the multi-branch refinement mechanism are combined using scale-aware attention.

The attention mechanism learns the relative contribution of different receptive-field branches, allowing the network to adaptively combine their feature responses.

The fused representation is then incorporated through residual refinement to preserve the original prediction information while introducing additional contextual features.

### 4. Refinement Integration

The refinement module is integrated into the ESOD Segmenter.

The refined segmentation-related predictions are subsequently used by the existing detection framework.

**Implementation note:** The current implementation uses multi-dilation convolution, scale attention, weighted feature fusion, and residual refinement. It does not yet implement explicit instance proposals, instance embeddings, or object-to-object interaction. The Multi-Instance terminology in the project name should therefore not be interpreted as an explicit instance-association mechanism.

## Architecture Summary

| Component | Description |
|---|---|
| Base detector | ESOD-based YOLOv5m |
| Backbone | CSPDarknet |
| Neck | PAN-FPN-like feature aggregation |
| Detection head | P3, P4, P5 |
| Refinement module | SMR |
| Parallel branches | Three dilated convolution branches |
| Dilation rates | 1, 2, 4 |
| Attention | Scale-aware attention |
| Fusion | Weighted feature fusion with residual refinement |

## Dataset

SMR is evaluated using the **VisDrone2019-DET dataset**, a benchmark for object detection in drone-captured aerial images.

The dataset contains ten object categories:

1. Pedestrian
2. People
3. Bicycle
4. Car
5. Van
6. Truck
7. Tricycle
8. Awning-tricycle
9. Bus
10. Motor

The experiments use a cleaned VisDrone dataset configuration.

### Dataset Configuration

An example configuration is provided at:

`data/visdrone_clean.example.yaml`

Update the paths in your local configuration to point to your dataset split files.

Dataset images, labels, and generated cache files are not included in this repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/nandhagopal-05/SMR.git
cd SMR
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Use a compatible PyTorch and CUDA environment for GPU training.

## Training

Configure the VisDrone dataset paths in:

`data/visdrone_clean.yaml`

Train the SMR model using:

```bash
python train.py \
  --cfg models/cfg/esod/visdrone_yolov5m.yaml \
  --data data/visdrone_clean.yaml \
  --hyp data/hyps/hyp.visdrone.yaml \
  --weights '' \
  --epochs 50 \
  --device 0
```

The command above illustrates training from scratch. Adjust batch size, image size, workers, and other training parameters according to the available hardware.

Training outputs and checkpoints are generated under the `runs/train/` directory.

## Validation

Evaluate a trained checkpoint using:

```bash
python test.py \
  --weights runs/train/EXPERIMENT_NAME/weights/best.pt \
  --data data/visdrone_clean.yaml \
  --batch-size 1 \
  --img-size 1536 \
  --conf-thres 0.001 \
  --iou-thres 0.6 \
  --task val \
  --device 0 \
  --workers 0
```

## Inference

Run object detection on an aerial image:

```bash
python detect.py \
  --weights runs/train/EXPERIMENT_NAME/weights/best.pt \
  --source path/to/image.jpg \
  --img-size 1536 \
  --conf-thres 0.25 \
  --iou-thres 0.6 \
  --device 0
```

## Experimental Results

The current 50-epoch SMR experiment was evaluated on the VisDrone validation split.


## Test Results

The trained SMR checkpoint was independently evaluated using the ESOD validation pipeline on the VisDrone validation dataset.

### 1. Detection Performance

| Evaluation Metric | Result |
|---|---:|
| Precision (P) | 63.5% |
| Recall (R) | 55.6% |
| mAP@0.5 | 57.5% |
| mAP@0.5:0.95 | 34.2% |

### 2. Validation Dataset Details

| Parameter | Value |
|---|---:|
| Dataset | VisDrone2019-DET |
| Evaluation split | Validation |
| Number of images | 548 |
| Ground-truth objects | 38,759 |
| Input resolution | 1536 × 1536 |
| Batch size | 1 |
| Confidence threshold | 0.001 |
| NMS IoU threshold | 0.6 |

### 3. Model Complexity

| Parameter | Result |
|---|---:|
| Model architecture | ESOD-based YOLOv5m + SMR |
| Number of layers | 371 |
| Total parameters | 35,820,148 |
| GFLOPs | 17.1 |

### 4. Inference Speed

The following measurements were obtained during validation using a batch size of 1 and an input resolution of 1536 × 1536.

| Processing Stage | Time |
|---|---:|
| Inference | 53.0 ms |
| Non-Maximum Suppression (NMS) | 15.5 ms |
| Total | 68.5 ms |

The measured total processing time was approximately 68.5 ms per image, corresponding to approximately 14.6 images per second under the tested configuration. This is a reciprocal throughput estimate, not a separately benchmarked end-to-end FPS measurement.

### 5. Training and Independent Validation Comparison

| Metric | Training-time Validation | Independent Validation |
|---|---:|---:|
| Precision | 63.3% | 63.5% |
| Recall | 55.1% | 55.6% |
| mAP@0.5 | 57.5% | 57.5% |
| mAP@0.5:0.95 | 34.2% | 34.2% |

The independent validation results closely reproduce the metrics obtained during training-time validation. This supports the consistency of the saved checkpoint evaluation.

### 6. Experimental Interpretation

The current experiment demonstrates that the implemented SMR architecture can be trained and evaluated successfully using the VisDrone2019-DET dataset.

However, these results alone do not establish that SMR outperforms the original ESOD architecture.

A controlled baseline experiment is required using:

- The original ESOD architecture without the SMR refinement module.
- The same VisDrone training and validation splits.
- Identical input resolution and training settings.
- The same evaluation thresholds and metrics.

Further ablation experiments will investigate the individual contributions of multi-dilation convolution, scale attention, and residual feature fusion.

**Validation output directory:**

`runs/test/SMR_validation_202611132/`

**Best model checkpoint:**

`runs/train/SAMIR_full_202611122/weights/best.pt`


## Repository Structure

```text
SMR/
│
├── data/
│   ├── hyps/
│   ├── visdrone_clean.example.yaml
│   └── dataset configurations
│
├── models/
│   ├── cfg/
│   │   ├── esod/
│   │   └── vanilla/
│   ├── gpvit/
│   ├── common.py
│   └── yolo.py
│
├── utils/
│
├── train.py
├── test.py
├── detect.py
├── train_samir.py
├── val_samir.py
├── inspect_weights.py
│
├── requirements.txt
├── LICENSE
└── README.md
```

## Research Status

SMR is an ongoing research project focused on scale-aware feature refinement for small-object detection in aerial imagery.

Future experimental work includes:

- Controlled comparison against the original ESOD baseline.
- Ablation studies of the refinement branches and scale attention.
- Evaluation across different object scales.
- Analysis of detection performance in crowded aerial scenes.
- Computational complexity and inference efficiency analysis.
