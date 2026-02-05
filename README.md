
# Project: Deep Learning for Speech Feature Classification

## 1. Project Overview

This project implements various deep learning models for the classification of speech features, likely for language or speaker recognition. The project utilizes extracted audio features stored in CSV format to train and evaluate models, specifically focusing on Deep Neural Networks (DNN), Recurrent Neural Networks (RNN), and Bidirectional Long Short-Term Memory (BiLSTM) architectures.

## 2. Repository Structure

The folder contains a total of **over 275 files**, with **245 audio files** forming the core source material. The key machine learning components are organized as follows:

| Component | File Type | Description |
|:---|:---|:---|
| **Deep Learning Models** | Jupyter Notebook (`.ipynb`) | Contains the Python code for data loading, analysis, model construction (DNN, RNN, BiLSTM), and training. |
| **Full Datasets** | CSV (`.csv`) | The complete sets of extracted features used for training and final evaluation. |
| **Partial Datasets** | CSV (`.csv`) | Subset of feature files (located in the `Feature Extraction Files` path). |

### Key Files and Paths

*   `DNN&RNN&BiLSTM.ipynb`: The main notebook for model implementation and analysis.
*   `TrainFulldata.csv`: The complete feature dataset for model training.
*   `TestFulldata.csv`: The complete feature dataset for model testing/evaluation.
*   `Feature Extraction Files/`: Contains partial datasets like `Sankrit_train1pt5.csv` and `Sankrit_test1pt5.csv`.

## 3. Data Description

The project uses feature data that has been extracted from the audio files. The CSV data adheres to the following structure:

*   **Format:** Comma-Separated Values (`.csv`).
*   **Columns:**
    *   `fname`: The original filename of the audio sample.
    *   `Label`: The target class for classification (e.g., **Gujrati**, **Sankrit**).
    *   **256 Numerical Features (Columns 1-256):** These are the core features extracted from the raw audio data.

The project notebook demonstrates initial steps like loading `TrainFulldata.csv` and analyzing the `Label` class distribution.

## 4. Methodology and Models

The core of the project is the `DNN&RNN&BiLSTM.ipynb` notebook, which sets up and trains three distinct deep learning models for sequence classification:

*   **Deep Neural Network (DNN):** A standard feedforward network architecture.
*   **Recurrent Neural Network (RNN):** A network structure designed to process sequential data.
*   **Bidirectional Long Short-Term Memory (BiLSTM):** An advanced RNN variant that processes the sequence in both forward and backward directions to better capture context.

The implementation uses standard deep learning layers, including `Dense` layers, `Flatten`, `Dropout`, and specialized layers like `Conv2D`, `MaxPool2D`, `TimeDistributed`, and `LSTM`.

## 5. Setup and Dependencies

To run this project, you will need a Python environment, preferably within a Jupyter Notebook or Colaboratory environment, with the following dependencies:

*   `pandas`
*   `numpy`
*   `matplotlib` (specifically `matplotlib.pyplot` for data visualization)
*   `tensorflow`
*   `keras` (Deep learning framework, used for model construction)
*   `sklearn` (specifically `sklearn.model_selection` and `sklearn.utils.class_weight`)

## 6. Getting Started

1.  **Environment Setup:** Ensure you have the required dependencies installed (see Section 5).
2.  **Data Access:** The notebook includes code to mount your Google Drive: `from google.colab import drive; drive.mount('/content/drive')`. Run this cell to access the datasets located in the folder.
3.  **Run the Notebook:** Open and execute the cells in `DNN&RNN&BiLSTM.ipynb` sequentially to load the data, analyze the class distribution, and proceed with training the different deep learning models.

```
