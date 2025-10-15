import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
import json

# Path to the GTZAN dataset
DATASET_PATH = "genere_dataset/genres_original"
JSON_PATH = "data.json"
SAMPLES_TO_CONSIDER = 22050 * 30  # 30 seconds of audio

def preprocess_dataset(dataset_path, json_path, n_mfcc=20, hop_length=512, n_fft=2048):
    """
    Extracts MFCCs from music dataset and saves them into a json file.
    :param dataset_path (str): Path to dataset
    :param json_path (str): Path to json file to save data
    :param n_mfcc (int): Number of MFCCs to extract
    :param hop_length (int): Hop length for the STFT
    :param n_fft (int): Number of samples per frame for the STFT
    """
    
    # The paper uses these 5 genres 
    genres_to_include = ["classical", "hiphop", "metal", "pop", "blues"]
    
    # Create genre to index mapping
    genre_to_index = {genre: idx for idx, genre in enumerate(genres_to_include)}
    
    data = {
        "mappings": genres_to_include.copy(),
        "mfcc": [],
        "labels": []
    }
    
    for dirpath, dirnames, filenames in os.walk(dataset_path):
        
        # Ensure we're at a genre folder level
        if dirpath is not dataset_path:
            
            # Get the genre name
            genre = os.path.basename(dirpath)
            
            # Skip genres not in our list
            if genre not in genres_to_include:
                continue
            
            print(f"\nProcessing genre: {genre}")
            
            # Process all audio files in the genre directory
            for f in filenames:
                if f.endswith(".wav"):
                    file_path = os.path.join(dirpath, f)
                    
                    # Load audio file
                    try:
                        signal, sr = librosa.load(file_path)
                    except Exception as e:
                        print(f"Could not load file {file_path}: {e}")
                        continue
                    
                    # Ensure audio is at least 30 seconds
                    if len(signal) >= SAMPLES_TO_CONSIDER:
                        
                        # Enforce 30-second length
                        signal = signal[:SAMPLES_TO_CONSIDER]
                        
                        # Extract MFCCs
                        MFCCs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc, 
                                                     n_fft=n_fft, hop_length=hop_length)
                        
                        # Store data
                        data["mfcc"].append(MFCCs.T.tolist())  # Transpose to (time, features)
                        data["labels"].append(genre_to_index[genre])
                        print(f"Processed: {file_path}", end='\r')
    
    # Save data to a JSON file
    with open(json_path, "w") as fp:
        json.dump(data, fp, indent=4)
    
    print(f"\n\nData preprocessing complete!")
    print(f"Total samples: {len(data['labels'])}")
    print(f"Genres: {data['mappings']}")
    print(f"Data saved to {json_path}")

def load_data(json_path):
    """Loads training dataset from a json file."""
    with open(json_path, "r") as fp:
        data = json.load(fp)
    
    X = np.array(data["mfcc"])
    y = np.array(data["labels"])
    
    return X, y

if __name__ == "__main__":
    # Check if preprocessed data exists
    if not os.path.exists(JSON_PATH):
        preprocess_dataset(DATASET_PATH, JSON_PATH)
    
    # Load the data from the JSON file
    X, y = load_data(JSON_PATH)
    
    # The paper specifies a 80/20 train/test split 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, 
                                                        random_state=42, stratify=y)
    
    print("\nData successfully loaded and split.")
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test labels shape: {y_test.shape}")
    
    # Expected output: (400, time_frames, 20) for train, (100, time_frames, 20) for test