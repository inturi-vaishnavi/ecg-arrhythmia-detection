# ECG Arrhythmia Detection Using Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
</p>

<p align="center">
  <b>A deep learning-based approach to ECG heartbeat classification using a 1D Convolutional Neural Network.</b>
</p>

---

## Overview

Cardiac arrhythmias are irregularities in the rate or rhythm of the heartbeat. Electrocardiograms (ECGs) provide valuable information about cardiac electrical activity and can be analysed to identify different heartbeat patterns.

This project aims to develop a deep learning-based ECG classification system using a **1D Convolutional Neural Network (1D CNN)**. It processes ECG signals, extracts heartbeat segments and classifies them into different heartbeat categories.

The project uses the **MIT-BIH Arrhythmia Database** for model development and evaluation.

## Objectives

- Process and analyse raw ECG signals.
- Perform signal filtering and noise reduction.
- Segment ECG signals into individual heartbeats.
- Classify heartbeat patterns using a 1D CNN.
- Evaluate model performance using standard classification metrics.
- Visualize ECG signals, classification results and model performance.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computation |
| Pandas | Data handling |
| SciPy | ECG signal processing |
| WFDB | ECG dataset access |
| TensorFlow / Keras | Deep learning model |
| Scikit-learn | Evaluation metrics |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |

## Model Architecture

The project uses a **1D Convolutional Neural Network** designed to learn patterns from sequential ECG signals.

Planned architecture:

1. Input ECG heartbeat segments
2. 1D Convolutional layers
3. Batch Normalization
4. ReLU activation
5. Max Pooling
6. Additional convolutional layers
7. Flattening
8. Fully Connected layers
9. Softmax classification output

## Dataset

**MIT-BIH Arrhythmia Database**

The dataset is available through PhysioNet and contains annotated ECG recordings used extensively in cardiac rhythm analysis research.

Dataset source: [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

The project will use the AAMI heartbeat classification framework:

| Class | Description |
|---|---|
| N | Normal beats |
| S | Supraventricular ectopic beats |
| V | Ventricular ectopic beats |
| F | Fusion beats |
| Q | Unknown or unclassifiable beats |

Patient-level data separation will be used to reduce data leakage between training and testing.

## Model Evaluation

The model will be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Per-class performance

Particular attention will be given to class imbalance, as abnormal heartbeat categories may have substantially fewer samples than normal beats.

## Project Structure

```text
ecg-arrhythmia-detection/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│
├── outputs/
│   ├── plots/
│   └── reports/
│
├── config.py
├── main.py
├── requirements.txt
└── .gitignore
```

## Planned Workflow

1. ECG dataset acquisition and exploration.
2. Signal preprocessing and noise reduction.
3. Heartbeat segmentation and labelling.
4. 1D CNN model development.
5. Model training and validation.
6. Performance evaluation.
7. Visualization and result analysis.

## Future Improvements

- Experiment with advanced deep learning architectures.
- Explore attention-based ECG classification.
- Improve performance on minority heartbeat classes.
- Develop an interactive ECG prediction interface.
- Investigate explainable AI techniques for model interpretation.

## Disclaimer

This project is intended for educational and research purposes only. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

---

<p align="center">
  <b>Exploring the intersection of Deep Learning and Healthcare AI.</b>
</p>

