# Face Recognition System using the LFW Dataset

A Jupyter Notebook project that explores face recognition using two machine-learning pipelines on the **Labeled Faces in the Wild (LFW)** dataset.

## Project title

**Face Recognition System using LFW Dataset – Haar Cascade, HOG, EfficientNet Lite0 and SVM**

Suggested GitHub repository name: `face-recognition-lfw`

## Project overview

This notebook contains two implementations:

### Pipeline 1: OpenCV + Haar Cascade + HOG + SVM
- Detects faces with OpenCV's Haar Cascade frontal-face detector.
- Resizes detected face images to 128 × 128 pixels.
- Extracts image features using Histogram of Oriented Gradients (HOG).
- Encodes identity labels and trains an SVM classifier.
- Evaluates the model and displays a training distribution and confusion matrix.
- Saves the trained classifier and label encoder in a `.pkl` file.

### Pipeline 2: LFW + MTCNN + EfficientNet Lite0 + SVM
- Loads the LFW dataset through scikit-learn.
- Uses MTCNN for face detection, with a fallback to the supplied face crop when no face is detected.
- Extracts 1,280-dimensional feature vectors using a pretrained EfficientNet Lite0 feature extractor from TensorFlow Hub.
- Trains an SVM classifier using a scikit-learn pipeline with feature standardization.
- Reports accuracy and classification metrics, plots a confusion matrix, and displays sample predictions with bounding boxes and confidence scores.
- Saves the model, label encoder, and model metadata in a `.pkl` file.

## Repository structure

```text
face-recognition-lfw/
├── face_recognition_lfw.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Requirements

- Python 3.10 or 3.11 is a sensible starting point for this notebook's computer-vision and TensorFlow dependencies.
- Jupyter Notebook or JupyterLab
- Internet access for downloading the LFW dataset and the TensorFlow Hub model used in Pipeline 2
- Sufficient memory and disk space for dataset processing and model inference

Install the packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start Jupyter:

```bash
jupyter notebook
```

Open `face_recognition_lfw.ipynb` and run the cells in order.

## Dataset

The notebook uses the **Labeled Faces in the Wild (LFW)** dataset.

- Pipeline 1 expects the dataset to be available as folders of person images.
- Pipeline 2 downloads the dataset using `sklearn.datasets.fetch_lfw_people`.

For Pipeline 1, update `BASE_DIR` and `DATASET_DIR` in the configuration cell to match the location of your LFW folders. Do not use another computer's absolute file path.

## Model output

The notebook saves a model file named `face_recognition_model.pkl` in the configured output location. This file is generated when the notebook is run and is intentionally excluded from Git using `.gitignore`.

## Evaluation

The notebook prints accuracy and a classification report and visualizes a confusion matrix. Actual results depend on the dataset version, selected identities, preprocessing, dependency versions, and train/test split. Run the notebook to obtain your own results; no accuracy value is claimed here.

## Important notes

- The notebook contains **two alternative pipelines**. Run one pipeline at a time; they are separate implementations and have different dependencies and dataset configuration.
- Pipeline 1 currently contains a local absolute dataset path. Change it before running on another machine.
- Pipeline 2 downloads LFW automatically and downloads the EfficientNet Lite0 feature extractor from TensorFlow Hub.
- The notebook has not been represented as a production-ready or real-time face recognition application.
- Face images are biometric data. Use the dataset and any predictions responsibly, respect privacy, and obtain consent before processing people's images.

## License

Add a license file only after choosing a license whose terms you are willing to follow. Also check the LFW dataset and pretrained model terms before redistributing their data or artifacts.
