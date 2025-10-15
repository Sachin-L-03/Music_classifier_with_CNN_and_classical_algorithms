# -*- coding: utf-8 -*-
"""
Display the ACTUAL results from your training runs + genre-wise breakdown
for both CNN and Hybrid (CNN + Classical) models.
"""

import numpy as np
import json
import os
from tensorflow import keras
import matplotlib.pyplot as plt

def load_actual_results():
    """Load and display actual results from saved models and features."""

    print("\n" + "="*80)
    print("                  YOUR ACTUAL MODEL RESULTS")
    print("="*80 + "\n")

    cnn_test_acc = None
    hybrid_test_acc = None
    model = None
    X_test = None
    y_test = None
    data = None

    # 1️⃣ Load CNN model and evaluate
    if os.path.exists('best_dcnn_model.keras'):
        print("[OK] CNN model found")

        # Load dataset
        with open("data.json", "r") as f:
            data = json.load(f)
        from sklearn.model_selection import train_test_split
        X = np.array(data["mfcc"])
        y = np.array(data["labels"])
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        # Evaluate CNN
        model = keras.models.load_model('best_dcnn_model.keras')
        y_test_cat = keras.utils.to_categorical(y_test, num_classes=5)
        test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        cnn_test_acc = test_acc
        print(f"\nCNN Model Test Accuracy: {test_acc:.4f}")

    else:
        print("[ERROR] CNN model not found. Run dilated_cnn.py first.")

    # 2️⃣ Load CNN features and train classical models
    if os.path.exists('cnn_features.npz'):
        print("\n[OK] CNN features found")

        features = np.load("cnn_features.npz")
        X_train_l2 = features['X_train_layer2']
        X_test_l2 = features['X_test_layer2']
        y_train = features['y_train']
        y_test = features['y_test']

        from sklearn.linear_model import LogisticRegression
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

        algorithms = {
            'Logistic Regression': LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42),
            'GDA': LinearDiscriminantAnalysis(),
            'Random Forest': RandomForestClassifier(max_depth=7, n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', gamma='scale', random_state=42)
        }

        print("\nTraining Classical Algorithms on CNN Layer 2 features...")
        print("="*80)
        best_model = None
        best_name = ""
        best_acc = 0

        for name, clf in algorithms.items():
            clf.fit(X_train_l2, y_train)
            acc = accuracy_score(y_test, clf.predict(X_test_l2))
            print(f"{name:<25} Test Accuracy: {acc:.4f}")
            if acc > best_acc:
                best_acc = acc
                best_model = clf
                best_name = name

        hybrid_test_acc = best_acc
        print("\n" + "="*80)
        print(f"Best Hybrid Model → {best_name} with Test Accuracy: {hybrid_test_acc:.4f}")

    else:
        print("\n[ERROR] CNN features not found. Run dilated_cnn.py first.")
        return

    # ----------------------------------------------------------------------
    # 3️⃣  GENRE-WISE RESULTS — CNN ONLY
    # ----------------------------------------------------------------------
    if model is not None and X_test is not None and data is not None:
        print("\n" + "="*80)
        print("                 GENRE-WISE RESULTS (CNN Model)")
        print("="*80)

        from sklearn.metrics import classification_report
        y_pred_cnn = np.argmax(model.predict(X_test), axis=1)
        target_names = data["mappings"]
        print(classification_report(y_test, y_pred_cnn, target_names=target_names))

        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred_cnn, average=None)
        plt.figure(figsize=(8, 5))
        plt.bar(target_names, f1, color='cornflowerblue', edgecolor='black')
        plt.title("Genre-wise F1-Scores (CNN Model)")
        plt.ylabel("F1-Score")
        plt.ylim(0, 1.05)
        plt.xticks(rotation=30)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig("genre_results_CNN.png")
        plt.close()
        print("[OK] Saved genre-wise chart for CNN → genre_results_CNN.png")

    # ----------------------------------------------------------------------
    # 4️⃣  GENRE-WISE RESULTS — HYBRID MODEL
    # ----------------------------------------------------------------------
    if best_model is not None:
        print("\n" + "="*80)
        print(f"              GENRE-WISE RESULTS (Hybrid: {best_name})")
        print("="*80)

        y_pred_hybrid = best_model.predict(X_test_l2)
        print(classification_report(y_test, y_pred_hybrid, target_names=target_names))

        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred_hybrid, average=None)
        plt.figure(figsize=(8, 5))
        plt.bar(target_names, f1, color='lightgreen', edgecolor='black')
        plt.title(f"Genre-wise F1-Scores (Hybrid: {best_name})")
        plt.ylabel("F1-Score")
        plt.ylim(0, 1.05)
        plt.xticks(rotation=30)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig("genre_results_HYBRID.png")
        plt.close()
        print("[OK] Saved genre-wise chart for Hybrid → genre_results_HYBRID.png")

    # ----------------------------------------------------------------------
    # 5️⃣  COMPARISON SUMMARY
    # ----------------------------------------------------------------------
    print("\n" + "="*80)
    print("                         COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Model Type':<25} {'Test Accuracy':<15}")
    print("-"*50)
    print(f"{'CNN (Deep Learning)':<25} {cnn_test_acc if cnn_test_acc else 'N/A':<15}")
    print(f"{'Hybrid (' + best_name + ')':<25} {hybrid_test_acc if hybrid_test_acc else 'N/A':<15}")

    if cnn_test_acc and hybrid_test_acc:
        diff = (hybrid_test_acc - cnn_test_acc) * 100
        if diff > 0:
            print(f"\n[SUCCESS] Hybrid model beats CNN by {diff:.2f}% ✅")
        else:
            print(f"\n[NOTE] CNN performed slightly better ({abs(diff):.2f}%)")

    print("\nBar charts saved as:")
    print(" - genre_results_CNN.png")
    print(" - genre_results_HYBRID.png")
    print("="*80)
    print("All results displayed successfully ✅")

if __name__ == "__main__":
    load_actual_results()
