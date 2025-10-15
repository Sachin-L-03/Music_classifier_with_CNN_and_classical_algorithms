import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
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

def flatten_mfcc(X):
    """Flatten 3D MFCC arrays to 2D for classical algorithms."""
    n_samples = X.shape[0]
    return X.reshape(n_samples, -1)

def apply_pca(X_train, X_test, n_components=50):
    """Apply PCA dimensionality reduction."""
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    print(f"Explained variance ratio: {sum(pca.explained_variance_ratio_):.4f}")
    
    return X_train_pca, X_test_pca, pca

def train_classical_algorithms(X_train, X_test, y_train, y_test, feature_name="Raw"):
    """Train all 4 classical algorithms and return results."""
    
    results = {}
    
    # 1. Softmax Logistic Regression
    print(f"\n{'='*50}")
    print(f"Training Logistic Regression on {feature_name} features...")
    lr = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    
    lr_train_acc = accuracy_score(y_train, lr.predict(X_train))
    lr_test_acc = accuracy_score(y_test, lr.predict(X_test))
    
    results['LR'] = {
        'model': lr,
        'train_acc': lr_train_acc,
        'test_acc': lr_test_acc,
        'predictions': lr.predict(X_test)
    }
    
    print(f"LR - Train Accuracy: {lr_train_acc:.4f}, Test Accuracy: {lr_test_acc:.4f}")
    
    # 2. Gaussian Discriminant Analysis (LDA in sklearn)
    print(f"\nTraining GDA on {feature_name} features...")
    gda = LinearDiscriminantAnalysis()
    gda.fit(X_train, y_train)
    
    gda_train_acc = accuracy_score(y_train, gda.predict(X_train))
    gda_test_acc = accuracy_score(y_test, gda.predict(X_test))
    
    results['GDA'] = {
        'model': gda,
        'train_acc': gda_train_acc,
        'test_acc': gda_test_acc,
        'predictions': gda.predict(X_test)
    }
    
    print(f"GDA - Train Accuracy: {gda_train_acc:.4f}, Test Accuracy: {gda_test_acc:.4f}")
    
    # 3. Random Forest
    print(f"\nTraining Random Forest on {feature_name} features...")
    rf = RandomForestClassifier(max_depth=7, n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    rf_train_acc = accuracy_score(y_train, rf.predict(X_train))
    rf_test_acc = accuracy_score(y_test, rf.predict(X_test))
    
    results['RF'] = {
        'model': rf,
        'train_acc': rf_train_acc,
        'test_acc': rf_test_acc,
        'predictions': rf.predict(X_test)
    }
    
    print(f"RF - Train Accuracy: {rf_train_acc:.4f}, Test Accuracy: {rf_test_acc:.4f}")
    
    # 4. SVM with RBF kernel
    print(f"\nTraining SVM on {feature_name} features...")
    svm = SVC(kernel='rbf', gamma='scale', decision_function_shape='ovo', random_state=42)
    svm.fit(X_train, y_train)
    
    svm_train_acc = accuracy_score(y_train, svm.predict(X_train))
    svm_test_acc = accuracy_score(y_test, svm.predict(X_test))
    
    results['SVM'] = {
        'model': svm,
        'train_acc': svm_train_acc,
        'test_acc': svm_test_acc,
        'predictions': svm.predict(X_test)
    }
    
    print(f"SVM - Train Accuracy: {svm_train_acc:.4f}, Test Accuracy: {svm_test_acc:.4f}")
    
    return results

def plot_confusion_matrix(y_test, predictions, genre_names, algorithm_name, feature_name):
    """Plot confusion matrix for a given algorithm."""
    cm = confusion_matrix(y_test, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=genre_names, yticklabels=genre_names)
    plt.title(f'{algorithm_name} Confusion Matrix ({feature_name})')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{algorithm_name}_{feature_name}.png')
    plt.close()

def create_results_table(raw_results, pca_results):
    """Create a comparison table like in the paper."""
    
    print("\n" + "="*80)
    print("BASELINE RESULTS COMPARISON (Table V.3 format)")
    print("="*80)
    
    algorithms = ['LR', 'GDA', 'RF', 'SVM']
    
    # Print header
    print(f"\n{'Features (length)':<30} {'LR':<15} {'GDA':<15} {'RF':<15} {'SVM':<15}")
    print("-" * 90)
    
    # Raw input results
    raw_train = [f"{raw_results[alg]['train_acc']:.4f}" for alg in algorithms]
    raw_test = [f"{raw_results[alg]['test_acc']:.4f}" for alg in algorithms]
    
    print(f"{'Raw input (train)':<30} {raw_train[0]:<15} {raw_train[1]:<15} {raw_train[2]:<15} {raw_train[3]:<15}")
    print(f"{'Raw input (test)':<30} {raw_test[0]:<15} {raw_test[1]:<15} {raw_test[2]:<15} {raw_test[3]:<15}")
    
    # PCA results
    pca_train = [f"{pca_results[alg]['train_acc']:.4f}" for alg in algorithms]
    pca_test = [f"{pca_results[alg]['test_acc']:.4f}" for alg in algorithms]
    
    print(f"{'PCA reduced (50) (train)':<30} {pca_train[0]:<15} {pca_train[1]:<15} {pca_train[2]:<15} {pca_train[3]:<15}")
    print(f"{'PCA reduced (50) (test)':<30} {pca_test[0]:<15} {pca_test[1]:<15} {pca_test[2]:<15} {pca_test[3]:<15}")
    
    print("="*80)

if __name__ == "__main__":
    
    JSON_PATH = "data.json"
    
    # Load data
    print("Loading data...")
    X, y, genre_names = load_data(JSON_PATH)
    
    print(f"Data shape: {X.shape}")
    print(f"Genres: {genre_names}")
    
    # Split data (80/20 as per paper)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"\nTrain set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Flatten MFCC features
    print("\nFlattening MFCC features...")
    X_train_flat = flatten_mfcc(X_train)
    X_test_flat = flatten_mfcc(X_test)
    
    print(f"Flattened train shape: {X_train_flat.shape}")
    print(f"Flattened test shape: {X_test_flat.shape}")
    
    # Train on raw flattened features
    print("\n" + "="*80)
    print("BASELINE: Training on RAW flattened MFCC features")
    print("="*80)
    raw_results = train_classical_algorithms(X_train_flat, X_test_flat, y_train, y_test, "Raw MFCC")
    
    # Apply PCA and train
    print("\n" + "="*80)
    print("BASELINE: Training on PCA-reduced features (50 components)")
    print("="*80)
    X_train_pca, X_test_pca, pca = apply_pca(X_train_flat, X_test_flat, n_components=50)
    pca_results = train_classical_algorithms(X_train_pca, X_test_pca, y_train, y_test, "PCA-50")
    
    # Create results table
    create_results_table(raw_results, pca_results)
    
    # Plot confusion matrices for best performing algorithms
    print("\nGenerating confusion matrices...")
    for alg in ['LR', 'RF']:
        plot_confusion_matrix(y_test, pca_results[alg]['predictions'], 
                            genre_names, alg, "PCA-50")
    
    print("\nBaseline classical algorithms complete!")
    print("Next step: Build the Dilated CNN")