# Music Genre Classification using CNN and Classical Algorithms

A machine learning project that combines Convolutional Neural Networks (CNNs) with traditional classification algorithms to predict music genres from audio files. This implementation follows the methodology from the Stanford research paper "Combining CNN and Classical Algorithms for Music Genre Classification".

## Project Overview

This project explores three different approaches to music genre classification:

1. **Classical Machine Learning Only** - Traditional algorithms (Logistic Regression, SVM, Random Forest, GDA) working directly on audio features
2. **Deep Learning Only** - A Dilated CNN trained end-to-end on spectrograms
3. **Hybrid Approach** - Using CNN as a feature extractor, then feeding those features to classical algorithms

The interesting finding? The hybrid approach actually outperforms the CNN alone, achieving ~87% accuracy compared to ~84% with just the CNN.

## Dataset

This project uses the **GTZAN Genre Collection** dataset, which contains:
- 1000 audio tracks, each 30 seconds long
- 10 different genres (we use 5: classical, hip-hop, metal, pop, blues)
- 100 tracks per genre in WAV format

**Download the dataset:**
- [Kaggle - GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
- [Official Marsyas](http://marsyas.info/downloads/datasets.html)

## Project Structure
ML_project/
├── genere_dataset/
│   └── genres_original/
│       ├── blues/
│       ├── classical/
│       ├── hiphop/
│       ├── metal/
│       └── pop/
├── preprocessing.py              # Extract MFCC features from audio
├── classical_baseline.py         # Train baseline classical algorithms
├── dilated_cnn.py               # Train the Dilated CNN
├── combined_model.py            # Train hybrid models (CNN + Classical)
├── main.py                      # GUI to run entire pipeline
├── demo_classifier.py           # Live demo to test on any audio file
├── requirements.txt             # Python dependencies
└── README.md

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- Windows/Linux/Mac OS
- ~2GB free disk space for dataset
- (Optional) CUDA-compatible GPU for faster training

### Installation

1. **Clone or download this project**
```bash
cd ML_project

Create a virtual environment (recommended)

python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate

Install dependencies

pip install -r requirements.txt
If you encounter issues with TensorFlow, try:
# For CPU only (simpler)
pip install tensorflow-cpu==2.15.0

# For Windows with GPU
pip install tensorflow[and-cuda]

Download and extract the GTZAN dataset

Place the dataset so your structure looks like:
ML_project/
└── genere_dataset/
    └── genres_original/
        ├── blues/
        ├── classical/
        ├── hiphop/
        ├── metal/
        └── pop/
Each genre folder should contain 100 .wav files.
Running the Project
Option 1: Run Everything with GUI (Easiest)
python main.py
This opens a nice GUI that:

Shows pipeline progress with color-coded status
Displays real-time console output
Lets you view results in organized tabs
Lists all generated visualizations

Just click "Run Full Pipeline" and wait. The entire process takes 30-60 minutes depending on your hardware.
Option 2: Run Scripts Individually
If you prefer running things step by step:
Step 1: Preprocess the audio data
python preprocessing.py
This extracts MFCC features from all audio files and saves them to data.json. Takes about 5-10 minutes.

Step 2: Train baseline classical algorithms
python classical_baseline.py
Trains LR, GDA, Random Forest, and SVM on raw features and PCA-reduced features. Takes 2-5 minutes.

Step 3: Train the Dilated CNN
python dilated_cnn.py
Trains the CNN and extracts features from intermediate layers. This is the longest step, taking 15-30 minutes. You'll see training progress with accuracy improving each epoch.

Step 4: Train hybrid models
python combined_model.py
Trains classical algorithms on CNN-extracted features. Takes 5-10 minutes.

Option 3: Test the Trained Models
After training, you can test the models on new audio:
bashpython demo_classifier.py
This opens an interactive demo where you can:

Load any WAV file from the dataset
Upload your own 30-second music clips
See predictions from all three approaches side-by-side
View confidence scores and probability distributions

Expected Results
Based on the research paper and our experiments:
ApproachTest AccuracyClassical Only (raw features)~77%Classical + PCA~81%CNN Only~84%CNN + Logistic Regression~87% CNN + Random Forest~87%
The hybrid approach wins! Why? The CNN learns powerful features, and the simpler classical algorithms provide a regularization effect that prevents overfitting.
Generated Files and Visualizations
After running the pipeline, you'll get:
Data Files:

data.json - Preprocessed MFCC features (500 samples)
cnn_features.npz - CNN-extracted features for classical algorithms
best_dcnn_model.keras - Trained CNN model

Visualizations:

training_history.png - CNN training curves
dcnn_confusion_matrix.png - CNN predictions breakdown
3d_visualization_DCNN_Layer_1.png - How Layer 1 separates genres
3d_visualization_DCNN_Layer_2.png - How Layer 2 separates genres
combined_confusion_matrices.png - All models compared
confusion_matrix_LR_*.png - Individual baseline results

Understanding the Results
What makes this interesting?
Most people assume deep learning always beats classical ML, but this project shows that's not always true. By using the CNN as a smart feature extractor and then applying simpler algorithms, we get:

Better generalization (less overfitting)
Faster inference
More interpretable results
Higher accuracy!

Genre Performance:

Classical music is easiest to identify (~95% accuracy) - it has very distinct characteristics
Metal is hardest (~70% accuracy) - it shares features with rock and has high variability
Blues, Pop, Hip-hop fall in between (~80-85%)

Troubleshooting
"Dataset not found" error:

Check that your folder structure matches exactly: genere_dataset/genres_original/
Make sure you have the audio files, not just CSVs

Out of memory during CNN training:

Reduce batch size in dilated_cnn.py (change batch_size=32 to batch_size=16)
Close other applications

TensorFlow warnings:

GPU warnings are usually fine to ignore
The code works on CPU, just slower

Terminal stuck after closing GUI:

This should be fixed now, but if it happens, just close the terminal window

Low accuracy results:

Make sure you're using 20 MFCC coefficients (check preprocessing.py)
Verify you have 100 files per genre
Try running again - there's some randomness in initialization

Technical Details
Feature Extraction:

MFCC (Mel-Frequency Cepstral Coefficients) with 20 coefficients
30-second audio clips at 22050 Hz sample rate
Results in ~1300 time frames per song

CNN Architecture:

2 Dilated Convolutional layers (dilation rates: 4 and 2)
Average pooling and dropout for regularization
Extracts 320-dimensional features (Layer 1) and 48-dimensional features (Layer 2)

Classical Algorithms:

Softmax Logistic Regression
Gaussian Discriminant Analysis
Random Forest (max depth 7)
Support Vector Machine with RBF kernel

References
This project is based on:

Paper: "Combining CNN and Classical Algorithms for Music Genre Classification" by Li, Xue, and Zhang (Stanford University)
Dataset: GTZAN Genre Collection by Tzanetakis and Cook

Notes

Training time varies significantly based on hardware (15-60 minutes total)
Results may vary slightly (±2-3%) due to random initialization
The project uses an 80/20 train/test split with stratification
All random seeds are set for reproducibility where possible

Future Improvements
Some ideas if you want to extend this:

Try LSTM or GRU networks for temporal modeling
Experiment with different audio features (chroma, spectral contrast)
Add more genres from the GTZAN dataset
Implement real-time classification from microphone input
Try ensemble methods combining all three approaches

License
This is an educational project. The GTZAN dataset has its own usage terms - please check before using in production.