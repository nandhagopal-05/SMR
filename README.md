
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


## Environment Setup

SMR provides two dependency configuration files, `environment.yml` and `requirements.txt`, to facilitate environment installation and reproducibility.

- **environment.yml:** Recommended Conda environment configuration, including Python and the required packages.
- **requirements.txt:** Python package dependencies for installation using pip.

### 1. Prerequisites

Before installing SMR, ensure that the following software and hardware requirements are available:

- Git
- Anaconda or Miniconda
- Python (provided through the Conda environment)
- NVIDIA GPU (recommended for GPU-accelerated training)
- Compatible NVIDIA GPU driver and CUDA-enabled PyTorch installation

### 2. Clone the Repository

Clone the SMR repository from GitHub:

```bash
git clone https://github.com/nandhagopal-05/SMR.git
```

Navigate to the project directory:

```bash
cd SMR
```

### 3. Create the Conda Environment

The recommended installation method is to use the provided `environment.yml` file.

```bash
conda env create -f environment.yml
```

This command creates the Conda environment using the dependencies and package versions specified in the configuration file.

### 4. Activate the Environment

Activate the newly created environment:

```bash
conda activate newmodel
```

### 5. Verify the Installation

Check the installed Python version:

```bash
python --version
```

Verify the PyTorch installation:

```bash
python -c "import torch; print('PyTorch version:', torch.__version__)"
```

Check CUDA availability:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

Check GPU information:

```bash
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected')"
```

### 6. Alternative Installation Using requirements.txt

If you prefer an existing Python environment instead of creating a new Conda environment, install the dependencies using:

```bash
pip install -r requirements.txt
```

**Note:** The `requirements.txt` file installs Python packages only. It does not independently configure the Conda environment or guarantee a compatible CUDA and PyTorch setup.

## Pretrained Weights

- [x] Please find the pre-trained weights from [Google Drive](https://drive.google.com/drive/folders/1vrEQEg7NHLwdRXiSGU8Buvkw557QAr90?usp=drive_link)

## Training

Configure the VisDrone dataset paths in:

`data/visdrone_clean.yaml`

Train the SMR model using:

```bash
python train.py \
  --cfg models/cfg/esod/visdrone_yolov5m.yaml \
  --data data/visdrone_clean.yaml \
  --hyp data/hyps/hyp.visdrone.yaml \
  --weights ./weights/ \
  --epochs 50 \
  --img-size 1536 \
  --batch-size 1 \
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

## Experimental Results

### 1. Training Results

The SMR model was trained for 50 epochs using the VisDrone2019-DET dataset.

The following metrics were obtained during training-time validation.

| Metric | Result |
|---|---:|
| Training Epochs | 50 |
| Precision | 63.3% |
| Recall | 55.1% |
| mAP@0.5 | 57.5% |
| mAP@0.5:0.95 | 34.2% |

**Training Configuration:**

| Parameter | Value |
|---|---|
| Dataset | VisDrone2019-DET |
| Input Resolution | 1536 × 1536 |
| Validation Images | 548 |
| Ground-truth Objects | 38,759 |
| Model | SMR |

**Training Checkpoint:**

```text
runs/train/SAMIR_full_202611122/weights/best.pt
```

### 2. Test Results (Independent Validation)

The trained SMR checkpoint was independently evaluated using the ESOD validation pipeline on the VisDrone validation dataset.

**Detection Performance:**

| Metric | Result |
|---|---:|
| Precision | 63.5% |
| Recall | 55.6% |
| mAP@0.5 | 57.5% |
| mAP@0.5:0.95 | 34.2% |

**Validation Configuration:**

| Parameter | Value |
|---|---|
| Dataset | VisDrone2019-DET |
| Evaluation Split | Validation |
| Images | 548 |
| Ground-truth Objects | 38,759 |
| Input Resolution | 1536 × 1536 |
| Batch Size | 1 |
| Confidence Threshold | 0.001 |
| NMS IoU Threshold | 0.6 |

**Model Complexity:**

| Parameter | Result |
|---|---:|
| Number of Layers | 371 |
| Parameters | 35,820,148 |
| GFLOPs | 17.1 |

**Inference Speed:**

| Processing Stage | Time |
|---|---:|
| Model Inference | 53.0 ms |
| Non-Maximum Suppression | 15.5 ms |
| Total Processing Time | 68.5 ms/image |

The measured processing time corresponds to approximately 14.6 images per second as a reciprocal latency estimate.

**Validation Output:**

```text
runs/test/SMR_validation_202611132/
```

The independent validation results closely reproduce the training-time validation metrics, demonstrating consistent evaluation of the saved checkpoint.

### 3. Detection Results

The trained SMR model was also evaluated through single-image inference using the `detect.py` script.

The model successfully generated object detection predictions on an aerial image from the VisDrone dataset.

**Detection Configuration:**

| Parameter | Value |
|---|---|
| Model | Trained SMR checkpoint |
| Dataset | VisDrone2019-DET |
| Input Resolution | 1536 × 1536 |
| Confidence Threshold | 0.25 |
| NMS IoU Threshold | 0.6 |
| Batch Size | 1 |

**Detection Command:**

```bash
python detect.py \
  --weights runs/train/SAMIR_full_202611122/weights/best.pt \
  --source path/to/image.jpg \
  --img-size 1536 \
  --conf-thres 0.25 \
  --iou-thres 0.6 \
  --device 0
```


### 4. Experimental Summary

The experiments demonstrate successful training, independent checkpoint evaluation, and single-image inference using the SMR architecture.

The independent validation achieved 63.5% precision, 55.6% recall, 57.5% mAP@0.5, and 34.2% mAP@0.5:0.95.

A controlled comparison with the original ESOD baseline and further ablation experiments are required to establish the effectiveness of the proposed refinement module.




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
