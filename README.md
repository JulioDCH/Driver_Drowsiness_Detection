# Driver Drowsiness Detection Using Deep Learning

A Deep Learning-based driver drowsiness detection system using a two-stage pipeline that combines lightweight CNN-based eye and mouth state classification with temporal analysis of nighttime driving videos.

## Project Overview

Driver drowsiness is a major risk factor in road safety. It can lead to reduced attention, slower reaction times, and involuntary microsleeps.

This project proposes a computer vision system to detect driver drowsiness by analyzing facial characteristics and their temporal evolution.

The proposed architecture consists of two main stages:

- **Stage A – Image-Based Classification:** A lightweight CNN based on MobileNetV2 classifies eye states (open/closed) and mouth states (yawning/non-yawning).
- **Stage B – Temporal Analysis:** Facial features and temporal patterns extracted from nighttime driving videos are processed using deep learning models to classify the driver's condition as **Alert** or **Drowsy**.

The main objective is to combine image-level classification with temporal analysis to investigate drowsiness detection under nighttime driving conditions.

## Objectives

- Develop a lightweight CNN model for eye and mouth state classification.
- Extract facial features using MediaPipe Face Mesh.
- Analyze temporal patterns associated with driver drowsiness.
- Evaluate different deep learning architectures for sequential classification.
- Investigate cross-dataset generalization between image datasets and nighttime driving videos.
- Develop a demonstration that identifies different driver alertness levels.

## Proposed Architecture

The system follows a two-stage pipeline.

### Stage A: Image-Based Classification

**Dataset:** [Drowsiness Dataset – Kaggle](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset)

A lightweight CNN based on MobileNetV2 will be trained to recognize eye and mouth conditions.

| Feature | Classes |
|---|---|
| Eyes | Open / Closed |
| Mouth | Yawning / Non-Yawning |

Two classification approaches will be investigated:

1. A four-class classification model.
2. Two independent binary classification models.

**Models to compare:**
- MobileNetV2
- ResNet50V2

**Training strategy:**
- Transfer learning.
- Input resolution: 224 × 224.
- Data augmentation.
- Adam optimizer.
- Early stopping.
- Dropout regularization.

**Evaluation metrics:**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

### Stage B: Temporal Analysis

**Dataset:** [NITYMED – Kaggle](https://www.kaggle.com/datasets/nikospetrellis/nitymed)

Nighttime driving videos will be processed to extract facial characteristics and identify temporal patterns associated with drowsiness.

**Processing pipeline:**

1. Extract frames from the videos.
2. Detect facial landmarks using MediaPipe Face Mesh.
3. Calculate Eye Aspect Ratio (EAR).
4. Calculate Mouth Aspect Ratio (MAR).
5. Optionally estimate head pose.
6. Calculate PERCLOS (Percentage of Eye Closure).
7. Build temporal sequences using sliding windows.
8. Classify each sequence as **Alert** or **Drowsy**.

**Temporal features:**

| Feature | Description |
|---|---|
| EAR | Measures eye openness. |
| MAR | Measures mouth opening and yawning behavior. |
| Head Pose | Estimates head orientation and movement. |
| PERCLOS | Measures the proportion of time the eyes remain closed. |
| Yawning Frequency | Counts yawning events over a time window. |
| Eye Closure Duration | Measures prolonged eye closure. |

**Temporal models to compare:**
- 1D-CNN
- LSTM
- BiLSTM
- Lightweight CNN-Transformer

## Research Background

This project draws on three scientific studies that provide methodological references for the proposed architecture.

### 1. Phan et al. (2021)

**An Efficient Approach for Detecting Driver Drowsiness Based on Deep Learning**

- Transfer learning using MobileNetV2 and ResNet50V2.
- CNN-based image classification.
- Comparison of model performance and computational efficiency.
- Evaluation using classification metrics.

[Read the paper](https://doi.org/10.3390/app11188441)

### 2. Rahmawati et al. (2025)

**Facial-feature-based driver drowsiness research**

- Facial feature extraction using MediaPipe.
- EAR, MAR, and head pose analysis.
- Comparison of 1D-CNN, LSTM, and BiLSTM.
- Evaluation of individual and combined facial features.
- Cross-validation as part of model evaluation.

[Research reference](https://www.google.com/search?q=Rahmawati+2025+Communications+in+Science+and+Technology+driver+drowsiness)

### 3. Bouyer et al. (2026)

**CNN-Transformer-based driver drowsiness detection research**

- Temporal analysis of video sequences.
- Facial feature sequences.
- CNN-Transformer hybrid architecture.
- Attention-based temporal learning.
- Ablation studies and safety-oriented evaluation metrics.

[Read the paper](https://doi.org/10.1007/s44163-026-01575-8)

## Datasets

### Drowsiness Dataset

**Source:** Kaggle

https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset

**Purpose:** Training and evaluating Stage A.

The dataset will be inspected to confirm its directory structure, labels, class distribution, image dimensions, and possible duplicates before training.

### NITYMED Dataset

**Source:** Kaggle

https://www.kaggle.com/datasets/nikospetrellis/nitymed

**Purpose:** Temporal analysis and nighttime video evaluation in Stage B.

The dataset will be inspected to identify:
- Video annotations and their format.
- Drowsiness-related events.
- Microsleep episodes.
- Yawning events.
- Driver behaviors and lighting conditions.

**Note:** The availability and format of usable temporal annotations must be verified after downloading the dataset. If suitable annotations are unavailable, video intervals may need to be manually labeled.

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / PyTorch | Deep Learning development |
| OpenCV | Image and video processing |
| MediaPipe | Facial landmark detection |
| NumPy | Numerical operations |
| Pandas | Dataset and feature management |
| Scikit-learn | Evaluation and validation |
| Matplotlib | Data visualization |

## Experimental Design

The following experiments are planned to evaluate the proposed system.

| # | Experiment | Objective |
|---|---|---|
| 1 | EAR/MAR threshold-based detection | Establish a traditional baseline. |
| 2 | MobileNetV2 vs. ResNet50V2 | Compare image classification performance. |
| 3 | Eyes vs. Eyes + Mouth vs. Eyes + Mouth + Head Pose | Evaluate facial feature combinations. |
| 4 | 1D-CNN vs. BiLSTM vs. CNN-Transformer | Compare temporal architectures. |
| 5 | With and without PERCLOS | Evaluate the contribution of PERCLOS. |
| 6 | Drowsiness Dataset → NITYMED | Investigate cross-dataset generalization. |

## Evaluation Metrics

The project will use the following metrics:

**Classification performance:**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Cohen's Kappa

**Safety-oriented metrics:**
- False Positive Rate (FPR)
- False Negative Rate (FNR)

**Computational performance:**
- Inference latency per frame.
- Temporal window processing time.
- Model size.
- Training time.

Particular attention will be given to the False Negative Rate (FNR), since failing to detect a drowsy driver is a critical safety concern.

## Development Roadmap

The project is planned to be developed over approximately eight weeks.

| Phase | Activities | Duration |
|---|---|---|
| 1 | Dataset preparation and environment setup | Week 1 |
| 2 | Image preprocessing and CNN training | Weeks 2–3 |
| 3 | Video processing and facial feature extraction | Week 4 |
| 4 | Temporal model development and training | Weeks 5–6 |
| 5 | Comparative evaluation and ablation studies | Week 7 |
| 6 | Prototype and technical documentation | Week 8 |

## Methodological Considerations

Several aspects will be considered to ensure reliable experimental results:

- **Data Leakage:** Data splitting will be performed by subject or video whenever possible, avoiding frame-level leakage.
- **Class Imbalance:** Class weighting and appropriate evaluation metrics will be considered.
- **Domain Gap:** Differences between controlled facial images and nighttime driving videos will be evaluated.
- **Label Independence:** Temporal labels should come from independent annotations rather than being generated exclusively from the EAR/MAR thresholds used as model inputs.
- **Cross-Validation:** Video-level validation will be considered to reduce overfitting and improve generalization.
- **Reproducibility:** Random seeds, dataset splits, and model configurations will be documented.

## Expected Deliverables

- Image preprocessing and augmentation scripts.
- Trained CNN classification models.
- Video processing and facial feature extraction modules.
- Temporal deep learning models.
- Comparative experimental results.
- Driver drowsiness detection demonstration.
- Technical documentation and research report.

## Expected Output

The final prototype is intended to display three driver alertness levels:

| State | Description |
|---|---|
| 🟢 Normal | Driver appears alert. |
| 🟡 Caution | Possible signs of drowsiness detected. |
| 🔴 Danger | Strong signs of drowsiness detected. |

These alert levels will be defined and evaluated during model development. The system is an experimental research prototype and is not intended to replace certified driver-monitoring or safety systems.

## Project Status

**Status:** Sprints 1-5 completed (research prototype)

All planned experiments were executed: image classification (eyes and mouth), temporal feature extraction, temporal models with ablations, and the cross-dataset check. Main results: 99.5-100% eye accuracy, 92.6-97.7% mouth accuracy, and 95.2% balanced accuracy in cross-validation for the best temporal model. The cross-dataset transfer to nighttime videos did not work (AUC 0.48-0.60), and the available labels correspond to microsleep vs. yawning rather than alert vs. drowsy.

- Final technical report: [docs/report.md](docs/report.md)
- Backlog and sprint evidence: [docs/backlog.md](docs/backlog.md)
- Reproducibility and commands: [docs/reproducibility.md](docs/reproducibility.md)
- Three-level demo: [demo/README.md](demo/README.md)

The system is an experimental research prototype and is not intended to replace certified driver-monitoring or safety systems.

---

**Keywords:** Deep Learning · Computer Vision · Driver Drowsiness Detection · CNN · MobileNetV2 · BiLSTM · Transformer · MediaPipe · EAR · MAR · PERCLOS · Nighttime Driving
