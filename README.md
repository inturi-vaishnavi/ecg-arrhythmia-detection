# ECG Arrhythmia Detection Using Deep Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
</p>

An experimental Python project for ECG heartbeat classification using the MIT-BIH Arrhythmia Database and a 1D Convolutional Neural Network.

This project is intended for educational and research purposes. It is not a clinically validated diagnostic system and must not be used for medical decisions.

## Project Overview

The project processes ECG recordings, segments heartbeat windows around reference annotations and maps heartbeat symbols into five AAMI categories. A 1D CNN is trained using patient-level dataset separation and evaluated on an untouched test set.

**Features:**

- WFDB-based dataset loading and annotation inspection
- ECG bandpass filtering
- Reference-annotation heartbeat segmentation
- AAMI heartbeat classification
- Patient-level DS1/DS2 dataset splitting
- 1D CNN training and validation
- Final test evaluation
- Confusion matrix and classification reports
- Reusable inference and prediction utilities

## Dataset

This project uses the [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet.

The verified download command places the `.hea`, `.dat` and `.atr` files directly inside `data/raw/`.

Example:

```text
data/raw/
├── 100.hea
├── 100.dat
├── 100.atr
├── 101.hea
├── 101.dat
├── 101.atr
...
└── 234.atr
```

Raw dataset files, processed arrays and trained models are excluded from Git. A fresh clone does not contain the downloaded recordings, processed dataset or trained models. These must be downloaded or regenerated locally.

## AAMI Heartbeat Classes

The MIT-BIH annotation symbols are mapped into five AAMI heartbeat categories.

| AAMI Class | Annotation Symbols |
|---|---|
| N | `N`, `L`, `R`, `e`, `j` |
| S | `A`, `a`, `J`, `S` |
| V | `V`, `E` |
| F | `F` |
| Q | `/`, `f`, `Q` |

Rhythm markers, waveform markers and other non-beat annotations are excluded rather than assigned to a class.

## Preprocessing

The preprocessing pipeline:

1. Loads local WFDB recordings and reference annotations.
2. Selects `MLII` when available, followed by `V5`, then the first available channel.
3. Applies a fourth-order, zero-phase Butterworth bandpass filter between 0.5 Hz and 40 Hz.
4. Extracts heartbeat windows around reference annotations:
   - 200 ms before each beat
   - 400 ms after each beat
   - 217 samples at 360 Hz
5. Skips segments extending beyond recording boundaries.
6. Produces float32 ECG segments and integer AAMI labels.

The selected experiment normalizes each heartbeat independently using z-score normalization:

```text
(segment - segment_mean) / segment_std
```

A standard deviation at or below `1e-8` uses a safe denominator of `1.0`.

The same normalization function is used during training and inference.

## Patient-Level Dataset Split

The established MIT-BIH DS1/DS2 split is preserved to avoid placing recordings from the same patient across training and testing.

### Training Records

```text
101, 106, 108, 109, 112, 114, 115, 116, 118, 119,
122, 124, 201, 203, 205, 207, 208, 209
```

### Validation Records

```text
215, 220, 223, 230
```

These four records are held out from DS1 for validation.

### Test Records

```text
100, 103, 105, 111, 113, 117, 121, 123, 200, 202,
210, 212, 213, 214, 219, 221, 222, 228, 231, 232,
233, 234
```

Records `102`, `104`, `107` and `217` are excluded because they are not included in the established DS1/DS2 experiment lists.

The test set is used only for final evaluation. It is not used for training or model selection.

## 1D CNN Architecture

The model uses three convolutional blocks followed by fully connected layers.

| Layer | Configuration |
|---|---|
| Input | `(217, 1)` |
| Conv1D | 32 filters, kernel size 5, ReLU |
| Batch Normalization | — |
| MaxPooling1D | — |
| Conv1D | 64 filters, kernel size 5, ReLU |
| Batch Normalization | — |
| MaxPooling1D | — |
| Conv1D | 128 filters, kernel size 3, ReLU |
| Batch Normalization | — |
| Global Average Pooling | — |
| Dropout | 0.35 |
| Dense | 64 units, ReLU |
| Dropout | 0.25 |
| Output | 5 units, softmax |

**Training configuration:**

- Optimizer: Adam
- Initial learning rate: `0.001`
- Loss function: Sparse categorical crossentropy
- Random seed: `42`
- EarlyStopping and ReduceLROnPlateau callbacks

## Training Experiments

Two experiments were conducted to investigate the effect of class imbalance and input normalization.

### First Experiment

The original experiment used plain inverse-frequency class weights.

| Class | Training Samples | Class Weight |
|---|---:|---:|
| N | 36,406 | 0.2238 |
| S | 774 | 10.5264 |
| V | 3,150 | 2.5865 |
| F | 399 | 20.4195 |
| Q | 8 | 1018.425 |

The experiment completed 12 epochs, with a best validation accuracy of approximately 23.79%.

The Q class had only 8 training samples and received an extremely high weight. The validation set contained no Q samples, making minority-class evaluation unreliable.

### Selected Second Experiment

The second experiment retained the same CNN architecture and introduced:

- Per-heartbeat z-score normalization
- Bounded square-root inverse-frequency class weights
- Macro F1 as the primary validation model-selection metric
- Accuracy as a secondary metric
- EarlyStopping and ReduceLROnPlateau

The updated class weights were:

| Class | Class Weight |
|---|---:|
| N | 0.4731 |
| S | 3.2444 |
| V | 1.6083 |
| F | 4.5188 |
| Q | 5.0000 |

The experiment completed 14 epochs and restored the best checkpoint from epoch 6.

**Validation results:**

| Metric | Result |
|---|---:|
| Accuracy | 87.55% |
| Macro Precision | 39.93% |
| Macro Recall | 33.31% |
| Macro F1 | 33.87% |

The second experiment was selected because it achieved a higher validation macro F1 score with less extreme class weights.

## Final Test Results

The selected model was evaluated on the untouched DS2 test set.

**Model:**

```text
outputs/models/ecg_1d_cnn_second_experiment.keras
```

### Overall Metrics

| Metric | Result |
|---|---:|
| Accuracy | 87.08% |
| Macro Precision | 32.00% |
| Macro Recall | 34.46% |
| Macro F1 | 33.10% |
| Weighted Precision | 87.48% |
| Weighted Recall | 87.08% |
| Weighted F1 | 87.24% |

### Classification Report

| AAMI Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| N | 93.52% | 92.09% | 92.80% | 44,242 |
| S | 3.00% | 3.59% | 3.27% | 1,837 |
| V | 63.50% | 76.61% | 69.44% | 3,220 |
| F | 0.00% | 0.00% | 0.00% | 388 |
| Q | 0.00% | 0.00% | 0.00% | 7 |
| Macro Average | 32.00% | 34.46% | 33.10% | 49,694 |
| Weighted Average | 87.48% | 87.08% | 87.24% | 49,694 |

Accuracy alone is insufficient for this imbalanced dataset because it is strongly influenced by the large N-class population. Macro metrics and per-class recall show that minority-class performance remains weak.

The model did not correctly identify F-class samples in the test set. Q classification is also unreliable because there are only seven Q test samples and no Q samples in validation.

### Confusion Matrix

![Final test confusion matrix](outputs/plots/final_confusion_matrix_second_experiment.png)

## Project Structure

```text
ecg-arrhythmia-detection/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── audit_training.py
│   └── explore_dataset.py
├── outputs/
│   ├── models/
│   ├── plots/
│   └── reports/
├── config.py
├── main.py
├── requirements.txt
└── .gitignore
```

## Installation

Python 3.12 64-bit on Windows is the verified environment for this project. Linux and macOS setup instructions are provided below but have not been independently tested.

### Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Dataset Acquisition

Run the following command from the repository root after installing the dependencies:

```bash
python -c "from pathlib import Path; import wfdb; wfdb.dl_database('mitdb', str(Path('data/raw').resolve()), records='all', annotators='all', keep_subdirs=True, overwrite=False, version='1.0.0', verbose=True)"
```

The verified current download places the recording files directly inside `data/raw/`.

## Execution

Run all commands from the repository root.

**Display the project workflow:**

```bash
python main.py
```

**Explore the downloaded dataset:**

```bash
python -m src.explore_dataset
```

**Generate the processed dataset:**

```bash
python -m src.preprocessing
```

**Run the original training experiment:**

```bash
python -m src.train
```

**Run the controlled second training experiment:**

```bash
python -c "from src.train import main_second_experiment; main_second_experiment()"
```

**Run the final test evaluation:**

```bash
python -m src.evaluate
```

**Run validation-only diagnostics:**

```bash
python -m src.audit_training
```

### Execution Notes

- `python -m src.preprocessing` regenerates and overwrites the processed dataset and metadata.
- `python -m src.train` runs the original experiment and may overwrite its model, history and report files.
- The second-experiment command generates the selected model and separately named second-experiment artifacts.
- `python -m src.evaluate` uses the test set for final evaluation only.
- The audit command uses validation data for diagnostics.

## Inference

Complete preprocessing and second-experiment training before running inference.

```python
import numpy as np

from config import MODEL_OUTPUT_DIR
from src.predict import predict_heartbeat_classes

segments = np.load("data/processed/mitdb_aami.npz")["X_validation"][:1]
model_path = MODEL_OUTPUT_DIR / "ecg_1d_cnn_second_experiment.keras"

print(predict_heartbeat_classes(segments, model_path))
```

The inference function applies the same per-heartbeat normalization used during training and returns AAMI class names.

## Generated Artifacts

Important generated files include:

```text
outputs/models/ecg_1d_cnn.keras
outputs/models/ecg_1d_cnn_second_experiment.keras

outputs/reports/training_report.json
outputs/reports/training_history.json
outputs/reports/training_report_second_experiment.json
outputs/reports/training_history_second_experiment.json
outputs/reports/validation_diagnostic_report.json
outputs/reports/final_evaluation_second_experiment.json
outputs/reports/final_classification_report_second_experiment.txt

outputs/plots/final_confusion_matrix_second_experiment.png
```

Trained models and processed datasets are excluded from Git and must be regenerated locally. Reports and plots may be included in the repository if committed.

## Limitations

- The project is experimental and not clinically validated.
- The dataset is strongly imbalanced.
- Overall accuracy is dominated by the N class.
- S-class performance is very weak.
- F classification has 388 test samples but zero precision and recall.
- Q classification has only seven test samples and no validation samples.
- The model does not reliably identify all five heartbeat categories.

## Future Improvements

- Add validation support for Q samples while preserving patient-level separation.
- Investigate additional bounded class-weighting strategies.
- Improve S, F and Q classification using carefully justified data and evaluation approaches.
- Explore per-record normalization and additional ECG preprocessing strategies.
- Compare alternative 1D CNN receptive fields and architectures.
- Add patient-level cross-validation where feasible.
- Improve uncertainty reporting and per-record performance analysis.

## Disclaimer

This project is intended for educational and research purposes only. It is not a clinically validated diagnostic system and must not be used for medical decisions.