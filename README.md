# Explainable Pneumonia Detection from Chest X-ray Images

A deep learning and explainable AI project for classifying pneumonia from chest X-ray images. This project combines **MobileNetV2**, **XGBoost**, and multiple Explainable AI (XAI) techniques to investigate both classification performance and model interpretability.

## Project Overview

Deep learning models can achieve strong classification performance, but understanding the regions of an image that influence their predictions is also important, particularly in medical imaging.

This project explores pneumonia classification using chest X-ray images and investigates how different explainability methods can help interpret model predictions. It also introduces a spatial penalty approach to encourage the CNN model to focus more on lung regions.

## Objectives

- Develop a CNN-based model to classify chest X-ray images as NORMAL or PNEUMONIA.
- Extract deep learning features and evaluate an XGBoost classifier.
- Apply Explainable AI techniques to interpret model predictions.
- Use lung segmentation masks to quantitatively evaluate the spatial distribution of model attention.
- Investigate a spatial penalty approach to encourage attention within lung regions.

## Dataset

The project uses the [Chest X-Ray Images (Pneumonia) dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) from Kaggle.

The original dataset was balanced by randomly sampling equal numbers of NORMAL and PNEUMONIA images. The balanced dataset was then divided into:

| Split | Percentage | Images |
|---|---:|---:|
| Training | 70% | 2,216 |
| Validation | 20% | 632 |
| Testing | 10% | 318 |
| **Total** | **100%** | **3,166** |

Images were resized to 224 × 224 pixels for the classification models.

## Methodology

### 1. Data Preprocessing

- Balanced the NORMAL and PNEUMONIA classes.
- Created training, validation, and testing subsets.
- Resized images to 224 × 224 pixels.
- Applied MobileNetV2 preprocessing.
- Used TensorFlow data pipelines with caching and prefetching.

### 2. CNN Classification – MobileNetV2

A transfer learning approach was implemented using MobileNetV2 with ImageNet pretrained weights.

The classification architecture consists of:

- MobileNetV2 feature extraction backbone
- Global Average Pooling
- Dropout (0.2)
- Dense output layer with sigmoid activation

The model was trained using the Adam optimiser and binary cross-entropy loss.

### 3. Deep Feature Extraction and XGBoost

Features were extracted from the CNN model and used as input to an XGBoost classifier.

This experiment investigated whether a traditional machine learning classifier could achieve competitive performance using deep learning representations.

### 4. Explainable AI (XAI)

Several explainability techniques were explored:

- **Grad-CAM:** Generates class activation heatmaps to highlight influential image regions.
- **Score-CAM:** Uses activation maps and prediction scores to generate visual explanations.
- **LRP (Layer-wise Relevance Propagation):** Investigates the contribution of image regions to model predictions.
- **SHAP:** Explains feature importance for the XGBoost classifier.

### 5. Lung Segmentation and Spatial Evaluation

A separately loaded lung segmentation model was used to generate lung masks.

The generated masks were compared with model heatmaps to investigate how much of the model's attention was located within the lung regions.

The evaluation included:

- Percentage of attention inside the lung mask.
- Intersection over Union (IoU), using a heatmap threshold of 0.3.

### 6. Spatial Penalty Experiment

A further CNN training experiment introduced a spatial penalty based on lung masks.

The objective was to encourage the model to focus more on lung regions while performing pneumonia classification.

The resulting model was evaluated separately to examine the trade-off between classification performance and spatial attention behaviour.

## Results

The following test accuracies are reported in the notebook:

| Model | Test Accuracy |
|---|---:|
| MobileNetV2 | 93.71% |
| XGBoost | 94.34% |
| MobileNetV2 with Spatial Penalty | 85.22% |

The baseline MobileNetV2 model achieved strong classification performance. XGBoost achieved a slightly higher test accuracy using CNN-extracted features.

The spatial penalty experiment resulted in lower classification accuracy, highlighting a trade-off that requires consideration when introducing spatial constraints.

## Technologies and Tools

- Python
- TensorFlow / Keras
- MobileNetV2
- XGBoost
- SHAP
- OpenCV
- Scikit-learn
- NumPy and Pandas
- Matplotlib and Seaborn
- Google Colab
- Kaggle

## Repository Contents

| File | Description |
|---|---|
| `pneumonia_detection_xai.ipynb` | Main Jupyter Notebook containing the project implementation |
| `README.md` | Project overview, methodology, technologies, and results |

## Running the Project

The notebook was developed using Google Colab.

1. Open `pneumonia_detection_xai.ipynb` in Google Colab using the **Open in Colab** link.
2. Obtain the dataset from Kaggle using the dataset link above.
3. Configure Kaggle API access in Colab.
4. Mount Google Drive if required by the notebook.
5. Check and update the file paths used for datasets, saved models, and segmentation resources.
6. Run the notebook cells in sequence.

**Important:** The notebook references Google Drive paths and an externally loaded lung segmentation model (`model.h5`). These resources are not included in this repository. Their paths and availability need to be configured before running the complete workflow.

## Limitations

- The project is an experimental research implementation, not a clinically validated diagnostic system.
- Classification accuracy alone does not establish the clinical reliability of a model.
- The segmentation model and some external resources are not included in this repository.
- The spatial penalty experiment showed a reduction in classification accuracy, illustrating the trade-off between classification performance and spatial constraints.

## Author

**Abtin Ghorbani**

MSc Artificial Intelligence

Nottingham Trent University

[GitHub Profile](https://github.com/Abtin-Ghorbani)
