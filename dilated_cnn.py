import numpy as np
import json
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(json_path):
    """Loads dataset from json file."""
    with open(json_path, "r") as fp:
        data = json.load(fp)
    
    X = np.array(data["mfcc"])
    y = np.array(data["labels"])
    mappings = data["mappings"]
    
    return X, y, mappings

def prepare_data_for_cnn(X, y):
    """
    Prepare data for CNN input.
    CNN expects shape: (samples, time_steps, features)
    MFCC is already in this format after transpose in preprocessing
    """
    # Convert labels to categorical (one-hot encoding)
    y_categorical = keras.utils.to_categorical(y, num_classes=5)
    
    return X, y_categorical

def build_dilated_cnn(input_shape, num_classes=5):
    """
    Build the Dilated CNN architecture from the paper.
    
    Architecture from Table IV.1 (best model: DC A DC A O):
    - Dilated Conv Layer 1: 8 filters, size 8, dilation 4, avg pool 32, dropout 0.5
    - Dilated Conv Layer 2: 16 filters, size 4, dilation 2, avg pool 8, dropout 0.5
    - Fully Connected + Softmax
    """
    
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=input_shape),
        
        # Dilated Convolution Block 1
        layers.Conv1D(filters=8, kernel_size=8, dilation_rate=4, 
                     activation='relu', padding='same', name='conv1'),
        layers.AveragePooling1D(pool_size=32, name='pool1'),
        layers.Dropout(0.5),
        layers.BatchNormalization(),
        
        # Dilated Convolution Block 2
        layers.Conv1D(filters=16, kernel_size=4, dilation_rate=2, 
                     activation='relu', padding='same', name='conv2'),
        layers.AveragePooling1D(pool_size=8, name='pool2'),
        layers.Dropout(0.5),
        layers.BatchNormalization(),
        
        # Flatten and Fully Connected
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax', name='output')
    ])
    
    return model

def plot_training_history(history):
    """Plot training and validation accuracy/loss."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()
    
    print("Training history plot saved as 'training_history.png'")

def plot_confusion_matrix(y_true, y_pred, genre_names):
    """Plot confusion matrix."""
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=genre_names, yticklabels=genre_names)
    plt.title('Dilated CNN Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('dcnn_confusion_matrix.png')
    plt.close()
    
    print("Confusion matrix saved as 'dcnn_confusion_matrix.png'")

if __name__ == "__main__":
    
    JSON_PATH = "data.json"
    
    # Load data
    print("Loading data...")
    X, y, genre_names = load_data(JSON_PATH)
    
    print(f"Data shape: {X.shape}")
    print(f"Number of samples: {len(y)}")
    print(f"Genres: {genre_names}")
    
    # Split data (80/20 as per paper)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Prepare data for CNN
    X_train_cnn, y_train_cat = prepare_data_for_cnn(X_train, y_train)
    X_test_cnn, y_test_cat = prepare_data_for_cnn(X_test, y_test)
    
    print(f"\nCNN Input shape: {X_train_cnn.shape}")
    print(f"Labels shape: {y_train_cat.shape}")
    
    # Build model
    input_shape = (X_train_cnn.shape[1], X_train_cnn.shape[2])  # (time_steps, features)
    print(f"\nBuilding Dilated CNN with input shape: {input_shape}")
    
    model = build_dilated_cnn(input_shape)
    
    # Print model summary
    model.summary()
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    model_checkpoint = ModelCheckpoint(
        'best_dcnn_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Train model
    print("\n" + "="*80)
    print("Training Dilated CNN...")
    print("="*80)
    
    history = model.fit(
        X_train_cnn, y_train_cat,
        validation_data=(X_test_cnn, y_test_cat),
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping, model_checkpoint],
        verbose=1
    )
    
    # Load best model
    model = keras.models.load_model('best_dcnn_model.keras')
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("Evaluating Dilated CNN...")
    print("="*80)
    
    train_loss, train_acc = model.evaluate(X_train_cnn, y_train_cat, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_cnn, y_test_cat, verbose=0)
    
    print(f"\nDilated CNN Results:")
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Predictions
    y_pred_cat = model.predict(X_test_cnn, verbose=0)
    y_pred = np.argmax(y_pred_cat, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=genre_names))
    
    # Plot training history
    plot_training_history(history)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, genre_names)
    
    # Extract CNN features BEFORE loading the model
    print("\n" + "="*80)
    print("Extracting CNN features for classical algorithms...")
    print("="*80)

    # Find pooling layers
    pool1_idx = None
    pool2_idx = None
    
    print("\nModel layers:")
    for idx, layer in enumerate(model.layers):
        print(f"  Layer {idx}: {layer.name} - {type(layer).__name__}")
        if 'pool1' in layer.name:
            pool1_idx = idx
        elif 'pool2' in layer.name:
            pool2_idx = idx
    
    if pool1_idx is None or pool2_idx is None:
        print("\n Using fallback indices")
        pool1_idx = 1
        pool2_idx = 5
    
    print(f"\nUsing pool1 at index {pool1_idx}, pool2 at index {pool2_idx}")
    
    # Create intermediate models to extract features
    # Build a functional model from the sequential one
    input_layer = keras.Input(shape=input_shape)
    x = input_layer
    
    # Pass through layers up to pool1
    for layer in model.layers[:pool1_idx+1]:
        x = layer(x)
    layer1_output = x
    
    # Continue to pool2
    for layer in model.layers[pool1_idx+1:pool2_idx+1]:
        x = layer(x)
    layer2_output = x
    
    # Create feature extractor models
    layer1_model = keras.Model(inputs=input_layer, outputs=layer1_output)
    layer2_model = keras.Model(inputs=input_layer, outputs=layer2_output)
    
    # Extract features
    print("\nExtracting Layer 1 features...")
    X_train_layer1 = layer1_model.predict(X_train_cnn, verbose=0)
    X_test_layer1 = layer1_model.predict(X_test_cnn, verbose=0)
    
    print("Extracting Layer 2 features...")
    X_train_layer2 = layer2_model.predict(X_train_cnn, verbose=0)
    X_test_layer2 = layer2_model.predict(X_test_cnn, verbose=0)
    
    # Flatten
    X_train_layer1_flat = X_train_layer1.reshape(X_train_layer1.shape[0], -1)
    X_test_layer1_flat = X_test_layer1.reshape(X_test_layer1.shape[0], -1)
    X_train_layer2_flat = X_train_layer2.reshape(X_train_layer2.shape[0], -1)
    X_test_layer2_flat = X_test_layer2.reshape(X_test_layer2.shape[0], -1)
    
    print(f"\nExtracted feature shapes:")
    print(f"  Layer 1: {X_train_layer1_flat.shape}")
    print(f"  Layer 2: {X_train_layer2_flat.shape}")
    
    # Save features
    np.savez("cnn_features.npz",
             X_train_layer1=X_train_layer1_flat,
             X_test_layer1=X_test_layer1_flat,
             X_train_layer2=X_train_layer2_flat,
             X_test_layer2=X_test_layer2_flat,
             y_train=y_train,
             y_test=y_test)
    
    print(f"\n CNN features saved to cnn_features.npz")
    
    # NOW load best model for evaluation
    print("\n" + "="*80)
    print("Loading best model for evaluation...")
    print("="*80)
    
    best_model = keras.models.load_model('best_dcnn_model.keras')
    
    # Evaluate
    train_loss, train_acc = best_model.evaluate(X_train_cnn, y_train_cat, verbose=0)
    test_loss, test_acc = best_model.evaluate(X_test_cnn, y_test_cat, verbose=0)
    
    print(f"\nDilated CNN Results:")
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Predictions
    y_pred_cat = best_model.predict(X_test_cnn, verbose=0)
    y_pred = np.argmax(y_pred_cat, axis=1)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=genre_names))
    
    # Plot training history
    plot_training_history(history)
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, genre_names)
    
    print("\n" + "="*80)
    print(" Dilated CNN training complete!")
    print("="*80)
    print("\nNext step: Run combined_model.py to train classical algorithms on CNN features")