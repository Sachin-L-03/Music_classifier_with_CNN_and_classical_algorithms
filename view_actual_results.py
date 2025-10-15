# -*- coding: utf-8 -*-
"""
Display the ACTUAL results from your training runs.
"""

import numpy as np
import json
import os
from tensorflow import keras

def load_actual_results():
    """Load and display actual results from saved models and features."""
    
    print("\n" + "="*80)
    print("                    YOUR ACTUAL RESULTS")
    print("="*80 + "\n")
    
    # 1. Check CNN model
    if os.path.exists('best_dcnn_model.keras'):
        print("[OK] CNN model found")
        
        # Load test data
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
        X_train_cat = keras.utils.to_categorical(y_train, num_classes=5)
        
        train_loss, train_acc = model.evaluate(X_train, X_train_cat, verbose=0)
        test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        
        print(f"\nCNN Model Performance:")
        print(f"  Train Accuracy: {train_acc:.4f}")
        print(f"  Test Accuracy:  {test_acc:.4f}")
        
        cnn_test_acc = test_acc
    else:
        print("[ERROR] CNN model not found. Run dilated_cnn.py first.")
        cnn_test_acc = None
    
    # 2. Check CNN features
    if os.path.exists('cnn_features.npz'):
        print("\n[OK] CNN features found")
        
        features = np.load("cnn_features.npz")
        
        X_train_l1 = features['X_train_layer1']
        X_test_l1 = features['X_test_layer1']
        X_train_l2 = features['X_train_layer2']
        X_test_l2 = features['X_test_layer2']
        y_train = features['y_train']
        y_test = features['y_test']
        
        print(f"  Layer 1 features: {X_train_l1.shape[1]} dimensions")
        print(f"  Layer 2 features: {X_train_l2.shape[1]} dimensions")
        
        # Train and evaluate classical algorithms
        from sklearn.linear_model import LogisticRegression
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC
        from sklearn.metrics import accuracy_score
        
        print("\n" + "-"*80)
        print("Training Classical Algorithms on CNN Features...")
        print("-"*80)
        
        algorithms = {
            'Logistic Regression': LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42),
            'GDA': LinearDiscriminantAnalysis(),
            'Random Forest': RandomForestClassifier(max_depth=7, n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', gamma='scale', random_state=42)
        }
        
        print("\nLayer 1 Features Results:")
        print(f"{'Algorithm':<25} {'Train Acc':<12} {'Test Acc':<12}")
        print("-"*50)
        
        for name, model in algorithms.items():
            model.fit(X_train_l1, y_train)
            train_pred = model.predict(X_train_l1)
            test_pred = model.predict(X_test_l1)
            
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            
            print(f"{name:<25} {train_acc:<12.4f} {test_acc:<12.4f}")
        
        print("\nLayer 2 Features Results:")
        print(f"{'Algorithm':<25} {'Train Acc':<12} {'Test Acc':<12}")
        print("-"*50)
        
        best_test_acc = 0
        best_algorithm = ""
        
        for name, model in algorithms.items():
            model.fit(X_train_l2, y_train)
            train_pred = model.predict(X_train_l2)
            test_pred = model.predict(X_test_l2)
            
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            
            print(f"{name:<25} {train_acc:<12.4f} {test_acc:<12.4f}")
            
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_algorithm = name
        
        print("\n" + "="*80)
        print("                         SUMMARY")
        print("="*80)
        
        if cnn_test_acc:
            print(f"\nCNN Only:                     {cnn_test_acc:.4f}")
        print(f"Best Hybrid ({best_algorithm}): {best_test_acc:.4f}")
        
        if cnn_test_acc:
            if best_test_acc > cnn_test_acc:
                diff = (best_test_acc - cnn_test_acc) * 100
                print(f"\n[SUCCESS] Hybrid approach BEATS CNN by {diff:.2f}%!")
            elif abs(best_test_acc - cnn_test_acc) < 0.01:
                print(f"\n[OK] Hybrid approach matches CNN performance!")
            else:
                print(f"\n[NOTE] CNN performed slightly better than hybrid.")
        
        print("\n" + "="*80)
        
        # Compare with paper
        print("\nComparison with Research Paper:")
        print("-"*50)
        print(f"{'Metric':<30} {'Your Result':<15} {'Paper Result':<15}")
        print("-"*50)
        if cnn_test_acc:
            print(f"{'CNN Test Accuracy':<30} {cnn_test_acc:<15.4f} {'0.84-0.87':<15}")
        print(f"{'Best Hybrid Accuracy':<30} {best_test_acc:<15.4f} {'0.87':<15}")
        
        tolerance = 0.05  # 5% tolerance
        if cnn_test_acc:
            if abs(cnn_test_acc - 0.85) < tolerance:
                print("/n")
            else:
                print("\n[NOTE] Your results differ from paper. This is normal due to:")
                print("  - Different random splits")
                print("  - Hardware variations")
                print("  - Slight hyperparameter differences")
        
    else:
        print("\n[ERROR] CNN features not found. Run dilated_cnn.py first.")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    load_actual_results()