# -*- coding: utf-8 -*-
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import json
import librosa
import os
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import pickle
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

class MusicGenreClassifierDemo:
    def __init__(self, root):
        self.root = root
        self.root.title("Music Genre Classifier - Live Demo")
        self.root.geometry("1000x700")
        self.root.configure(bg='#f0f0f0')
        
        # Load models and data
        self.load_models()
        
        # Variables
        self.current_audio_path = None
        self.current_mfcc = None
        self.true_genre = None
        
        self.setup_ui()
    
    def load_models(self):
        """Load trained models and necessary data."""
        
        try:
            # Load genre mappings
            with open("data.json", "r") as f:
                data = json.load(f)
                self.genre_names = data["mappings"]
            
            # Load CNN model
            self.cnn_model = keras.models.load_model('best_dcnn_model.keras')
            print("[OK] CNN model loaded")
            
            # Load CNN features for training classical models
            features = np.load("cnn_features.npz")
            X_train_layer2 = features['X_train_layer2']
            y_train = features['y_train']
            
            # Train Logistic Regression on CNN features (best performer)
            print("Training Logistic Regression on CNN features...")
            self.lr_model = LogisticRegression(
                multi_class='multinomial', 
                solver='lbfgs', 
                max_iter=1000, 
                random_state=42
            )
            self.lr_model.fit(X_train_layer2, y_train)
            
            # Train Random Forest on CNN features
            print("Training Random Forest on CNN features...")
            self.rf_model = RandomForestClassifier(
                max_depth=7, 
                n_estimators=100, 
                random_state=42
            )
            self.rf_model.fit(X_train_layer2, y_train)
            
            print("[OK] All models loaded successfully!")
            
        except Exception as e:
            messagebox.showerror(
                "Error Loading Models",
                f"Failed to load models:\n{str(e)}\n\nPlease run the training pipeline first."
            )
            raise
    
    def setup_ui(self):
        """Setup the GUI layout."""
        
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
        title_frame.pack(fill='x', pady=(0, 10))
        
        title_label = tk.Label(
            title_frame,
            text="🎵 Music Genre Classifier - Live Demo",
            font=('Arial', 22, 'bold'),
            bg='#2c3e50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        # Main container
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill='both', expand=True, padx=20, pady=10)
        
        # Left panel - File selection and controls
        left_panel = tk.Frame(main_container, bg='white', relief='raised', borderwidth=2)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # File selection section
        file_section = tk.LabelFrame(
            left_panel,
            text="Select Audio File",
            font=('Arial', 12, 'bold'),
            bg='white',
            padx=10,
            pady=10
        )
        file_section.pack(fill='x', padx=10, pady=10)
        
        # Browse button
        browse_btn = tk.Button(
            file_section,
            text="Browse Audio File (.wav)",
            command=self.browse_file,
            font=('Arial', 11),
            bg='#3498db',
            fg='white',
            padx=20,
            pady=10,
            cursor='hand2'
        )
        browse_btn.pack(pady=5)
        
        # Quick test from dataset
        quick_test_label = tk.Label(
            file_section,
            text="OR Quick Test from Dataset:",
            font=('Arial', 10),
            bg='white'
        )
        quick_test_label.pack(pady=(10, 5))
        
        # Genre selection
        genre_frame = tk.Frame(file_section, bg='white')
        genre_frame.pack(pady=5)
        
        tk.Label(genre_frame, text="Genre:", bg='white').pack(side='left', padx=5)
        
        self.genre_var = tk.StringVar(value=self.genre_names[0])
        genre_dropdown = ttk.Combobox(
            genre_frame,
            textvariable=self.genre_var,
            values=self.genre_names,
            state='readonly',
            width=15
        )
        genre_dropdown.pack(side='left', padx=5)
        
        # Random file button
        random_btn = tk.Button(
            file_section,
            text="Load Random File from Selected Genre",
            command=self.load_random_from_genre,
            font=('Arial', 10),
            bg='#27ae60',
            fg='white',
            padx=15,
            pady=8,
            cursor='hand2'
        )
        random_btn.pack(pady=10)
        
        # Current file display
        self.file_label = tk.Label(
            file_section,
            text="No file loaded",
            font=('Arial', 9),
            bg='#ecf0f1',
            fg='#34495e',
            wraplength=300,
            height=3
        )
        self.file_label.pack(fill='x', pady=5)
        
        # Classify button
        self.classify_btn = tk.Button(
            left_panel,
            text="▶ CLASSIFY MUSIC",
            command=self.classify_audio,
            font=('Arial', 14, 'bold'),
            bg='#e74c3c',
            fg='white',
            padx=30,
            pady=15,
            cursor='hand2',
            state='disabled'
        )
        self.classify_btn.pack(pady=20)
        
        # Results section
        results_section = tk.LabelFrame(
            left_panel,
            text="Classification Results",
            font=('Arial', 12, 'bold'),
            bg='white',
            padx=10,
            pady=10
        )
        results_section.pack(fill='both', expand=True, padx=10, pady=10)
        
        self.results_text = tk.Text(
            results_section,
            height=15,
            font=('Courier', 10),
            bg='#f8f9fa',
            wrap=tk.WORD
        )
        self.results_text.pack(fill='both', expand=True)
        
        # Right panel - Visualization
        right_panel = tk.Frame(main_container, bg='white', relief='raised', borderwidth=2)
        right_panel.pack(side='right', fill='both', expand=True)
        
        viz_title = tk.Label(
            right_panel,
            text="Prediction Probabilities",
            font=('Arial', 14, 'bold'),
            bg='white'
        )
        viz_title.pack(pady=10)
        
        # Canvas for plots
        self.plot_frame = tk.Frame(right_panel, bg='white')
        self.plot_frame.pack(fill='both', expand=True, padx=10, pady=10)
    
    def browse_file(self):
        """Browse and select an audio file."""
        
        filename = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
        )
        
        if filename:
            self.load_audio_file(filename)
    
    def load_random_from_genre(self):
        """Load a random audio file from the selected genre."""
        
        genre = self.genre_var.get()
        genre_path = os.path.join("genere_dataset", "genres_original", genre)
        
        if not os.path.exists(genre_path):
            messagebox.showerror("Error", f"Genre folder not found: {genre_path}")
            return
        
        # Get all wav files
        wav_files = [f for f in os.listdir(genre_path) if f.endswith('.wav')]
        
        if not wav_files:
            messagebox.showerror("Error", f"No WAV files found in {genre}")
            return
        
        # Select random file
        import random
        random_file = random.choice(wav_files)
        file_path = os.path.join(genre_path, random_file)
        
        self.load_audio_file(file_path, true_genre=genre)
    
    def load_audio_file(self, file_path, true_genre=None):
        """Load and process audio file."""
        
        try:
            self.current_audio_path = file_path
            self.true_genre = true_genre
            
            # Update file label
            filename = os.path.basename(file_path)
            display_text = f"Loaded: {filename}"
            if true_genre:
                display_text += f"\n\nTrue Genre: {true_genre.upper()}"
            
            self.file_label.config(text=display_text, bg='#d5f4e6', fg='#27ae60')
            
            # Extract MFCC features
            self.extract_features(file_path)
            
            # Enable classify button
            self.classify_btn.config(state='normal')
            
            # Clear previous results
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, "File loaded successfully!\n\n")
            self.results_text.insert(tk.END, "Click 'CLASSIFY MUSIC' to predict the genre.")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load audio file:\n{str(e)}")
    
    def extract_features(self, file_path):
        """Extract MFCC features from audio file."""
        
        try:
            # Load audio
            signal, sr = librosa.load(file_path, duration=30)
            
            # Ensure 30 seconds
            samples_to_consider = 22050 * 30
            if len(signal) >= samples_to_consider:
                signal = signal[:samples_to_consider]
            else:
                # Pad if shorter
                signal = np.pad(signal, (0, samples_to_consider - len(signal)))
            
            # Extract MFCCs (20 coefficients to match training)
            mfcc = librosa.feature.mfcc(
                y=signal, 
                sr=sr, 
                n_mfcc=20, 
                n_fft=2048, 
                hop_length=512
            )
            
            # Transpose to match training format
            self.current_mfcc = mfcc.T
            
            print(f"Extracted MFCC shape: {self.current_mfcc.shape}")
            
        except Exception as e:
            raise Exception(f"Feature extraction failed: {str(e)}")
    
    def classify_audio(self):
        """Classify the loaded audio using all three approaches."""
        
        if self.current_mfcc is None:
            messagebox.showwarning("No Audio", "Please load an audio file first!")
            return
        
        try:
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, "Classifying...\n\n")
            self.root.update()
            
            # Prepare input for CNN (add batch dimension)
            mfcc_cnn = np.expand_dims(self.current_mfcc, axis=0)
            
            # 1. CNN Classification
            cnn_pred_probs = self.cnn_model.predict(mfcc_cnn, verbose=0)[0]
            cnn_pred_class = np.argmax(cnn_pred_probs)
            cnn_pred_genre = self.genre_names[cnn_pred_class]
            cnn_confidence = cnn_pred_probs[cnn_pred_class] * 100
            
            # Extract CNN Layer 2 features for classical algorithms
            layer2_idx = None
            for idx, layer in enumerate(self.cnn_model.layers):
                if 'pool2' in layer.name:
                    layer2_idx = idx
                    break
            
            if layer2_idx is None:
                layer2_idx = 5  # Fallback
            
            # Create feature extractor
            input_layer = keras.Input(shape=self.current_mfcc.shape)
            x = input_layer
            for layer in self.cnn_model.layers[:layer2_idx+1]:
                x = layer(x)
            
            feature_extractor = keras.Model(inputs=input_layer, outputs=x)
            cnn_features = feature_extractor.predict(mfcc_cnn, verbose=0)
            cnn_features_flat = cnn_features.reshape(1, -1)
            
            # 2. Logistic Regression on CNN features
            lr_pred_class = self.lr_model.predict(cnn_features_flat)[0]
            lr_pred_probs = self.lr_model.predict_proba(cnn_features_flat)[0]
            lr_pred_genre = self.genre_names[lr_pred_class]
            lr_confidence = lr_pred_probs[lr_pred_class] * 100
            
            # 3. Random Forest on CNN features
            rf_pred_class = self.rf_model.predict(cnn_features_flat)[0]
            rf_pred_probs = self.rf_model.predict_proba(cnn_features_flat)[0]
            rf_pred_genre = self.genre_names[rf_pred_class]
            rf_confidence = rf_pred_probs[rf_pred_class] * 100
            
            # Display results
            self.display_results(
                cnn_pred_genre, cnn_confidence, cnn_pred_probs,
                lr_pred_genre, lr_confidence, lr_pred_probs,
                rf_pred_genre, rf_confidence, rf_pred_probs
            )
            
            # Plot probabilities
            self.plot_probabilities(cnn_pred_probs, lr_pred_probs, rf_pred_probs)
            
        except Exception as e:
            messagebox.showerror("Classification Error", f"Failed to classify:\n{str(e)}")
    
    def display_results(self, cnn_genre, cnn_conf, cnn_probs,
                       lr_genre, lr_conf, lr_probs,
                       rf_genre, rf_conf, rf_probs):
        """Display classification results in text widget."""
        
        self.results_text.delete(1.0, tk.END)
        
        # Header
        self.results_text.insert(tk.END, "="*50 + "\n")
        self.results_text.insert(tk.END, "     CLASSIFICATION RESULTS\n")
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        # True genre if available
        if self.true_genre:
            self.results_text.insert(tk.END, f"TRUE GENRE: {self.true_genre.upper()}\n\n")
            self.results_text.insert(tk.END, "-"*50 + "\n\n")
        
        # CNN Only
        self.results_text.insert(tk.END, "1. CNN Only (Deep Learning)\n")
        self.results_text.insert(tk.END, f"   Predicted: {cnn_genre.upper()}\n")
        self.results_text.insert(tk.END, f"   Confidence: {cnn_conf:.2f}%\n")
        if self.true_genre:
            correct = "✓ CORRECT" if cnn_genre == self.true_genre else "✗ WRONG"
            self.results_text.insert(tk.END, f"   Result: {correct}\n")
        self.results_text.insert(tk.END, "\n")
        
        # Hybrid - Logistic Regression
        self.results_text.insert(tk.END, "2. Hybrid: CNN + Logistic Regression\n")
        self.results_text.insert(tk.END, f"   Predicted: {lr_genre.upper()}\n")
        self.results_text.insert(tk.END, f"   Confidence: {lr_conf:.2f}%\n")
        if self.true_genre:
            correct = "✓ CORRECT" if lr_genre == self.true_genre else "✗ WRONG"
            self.results_text.insert(tk.END, f"   Result: {correct}\n")
        self.results_text.insert(tk.END, "\n")
        
        # Hybrid - Random Forest
        self.results_text.insert(tk.END, "3. Hybrid: CNN + Random Forest\n")
        self.results_text.insert(tk.END, f"   Predicted: {rf_genre.upper()}\n")
        self.results_text.insert(tk.END, f"   Confidence: {rf_conf:.2f}%\n")
        if self.true_genre:
            correct = "✓ CORRECT" if rf_genre == self.true_genre else "✗ WRONG"
            self.results_text.insert(tk.END, f"   Result: {correct}\n")
        self.results_text.insert(tk.END, "\n")
        
        self.results_text.insert(tk.END, "="*50 + "\n\n")
        
        # Summary
        predictions = [cnn_genre, lr_genre, rf_genre]
        if len(set(predictions)) == 1:
            self.results_text.insert(tk.END, f"CONSENSUS: All models agree on {cnn_genre.upper()}!\n")
        else:
            self.results_text.insert(tk.END, "Models have different predictions.\n")
            self.results_text.insert(tk.END, "Check the probability chart for details.\n")
    
    def plot_probabilities(self, cnn_probs, lr_probs, rf_probs):
        """Plot prediction probabilities for all models."""
        
        # Clear previous plot
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        models = ['CNN Only', 'CNN + LR', 'CNN + RF']
        probs_list = [cnn_probs, lr_probs, rf_probs]
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        for idx, (ax, model_name, probs, color) in enumerate(zip(axes, models, probs_list, colors)):
            bars = ax.bar(self.genre_names, probs * 100, color=color, alpha=0.7)
            
            # Highlight max prediction
            max_idx = np.argmax(probs)
            bars[max_idx].set_color(color)
            bars[max_idx].set_alpha(1.0)
            bars[max_idx].set_edgecolor('black')
            bars[max_idx].set_linewidth(2)
            
            ax.set_title(model_name, fontsize=11, fontweight='bold')
            ax.set_ylabel('Probability (%)', fontsize=9)
            ax.set_ylim([0, 100])
            ax.tick_params(axis='x', rotation=45, labelsize=8)
            ax.tick_params(axis='y', labelsize=8)
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, prob in zip(bars, probs):
                height = bar.get_height()
                if height > 5:  # Only show if bar is tall enough
                    ax.text(bar.get_x() + bar.get_width()/2., height/2,
                           f'{prob*100:.1f}%',
                           ha='center', va='center', fontsize=7, fontweight='bold')
        
        plt.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)

def main():
    root = tk.Tk()
    app = MusicGenreClassifierDemo(root)
    root.mainloop()

if __name__ == "__main__":
    main()