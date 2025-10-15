import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
import json

def load_cnn_features(feature_path="cnn_features.npz"):
    """Load CNN extracted features."""
    data = np.load(feature_path)
    
    X_train_layer1 = data['X_train_layer1']
    X_test_layer1 = data['X_test_layer1']
    X_train_layer2 = data['X_train_layer2']
    X_test_layer2 = data['X_test_layer2']
    y_train = data['y_train']
    y_test = data['y_test']
    
    return X_train_layer1, X_test_layer1, X_train_layer2, X_test_layer2, y_train, y_test

def load_genre_names(json_path="data.json"):
    """Load genre names from data file."""
    with open(json_path, "r") as fp:
        data = json.load(fp)
    return data["mappings"]

def train_classical_on_features(X_train, X_test, y_train, y_test, feature_name):
    """Train all 4 classical algorithms on given features."""
    
    results = {}
    
    print(f"\n{'='*70}")
    print(f"Training Classical Algorithms on {feature_name}")
    print(f"Feature shape: Train={X_train.shape}, Test={X_test.shape}")
    print(f"{'='*70}")
    
    # 1. Logistic Regression
    print(f"\n[1/4] Training Logistic Regression...")
    lr = LogisticRegression(multi_class='multinomial', solver='lbfgs', 
                           max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    
    lr_train_acc = accuracy_score(y_train, lr.predict(X_train))
    lr_test_acc = accuracy_score(y_test, lr.predict(X_test))
    
    results['LR'] = {
        'model': lr,
        'train_acc': lr_train_acc,
        'test_acc': lr_test_acc,
        'predictions': lr.predict(X_test)
    }
    
    print(f"   Train: {lr_train_acc:.4f} | Test: {lr_test_acc:.4f}")
    
    # 2. GDA (Linear Discriminant Analysis)
    print(f"\n[2/4] Training GDA...")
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
    
    print(f"   Train: {gda_train_acc:.4f} | Test: {gda_test_acc:.4f}")
    
    # 3. Random Forest
    print(f"\n[3/4] Training Random Forest...")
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
    
    print(f"   Train: {rf_train_acc:.4f} | Test: {rf_test_acc:.4f}")
    
    # 4. SVM
    print(f"\n[4/4] Training SVM...")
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
    
    print(f"   Train: {svm_train_acc:.4f} | Test: {svm_test_acc:.4f}")
    
    return results

def visualize_features_3d(X_train, X_test, y_train, y_test, genre_names, feature_name):
    """
    Visualize high-dimensional features in 3D using PCA (like Figure IV.3 in paper).
    """
    
    # Apply PCA to reduce to 3D
    pca = PCA(n_components=3)
    X_train_3d = pca.fit_transform(X_train)
    X_test_3d = pca.transform(X_test)
    
    # Plot test set
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Color map for genres
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    
    for i, genre in enumerate(genre_names):
        mask = y_test == i
        ax.scatter(X_test_3d[mask, 0], 
                  X_test_3d[mask, 1], 
                  X_test_3d[mask, 2],
                  c=colors[i], 
                  label=genre, 
                  s=50, 
                  alpha=0.7,
                  edgecolors='k')
    
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_zlabel('PC3')
    ax.set_title(f'3D PCA Visualization - {feature_name}')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f'3d_visualization_{feature_name.replace(" ", "_")}.png', dpi=150)
    plt.close()
    
    print(f"3D visualization saved for {feature_name}")
    
    explained_var = sum(pca.explained_variance_ratio_)
    print(f"Explained variance (3 components): {explained_var:.4f}")

def plot_best_confusion_matrices(results_layer1, results_layer2, y_test, genre_names):
    """Plot confusion matrices for best performing models."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # LR Layer 1
    cm = confusion_matrix(y_test, results_layer1['LR']['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=genre_names, yticklabels=genre_names)
    axes[0, 0].set_title(f'LR - Layer 1 (Acc: {results_layer1["LR"]["test_acc"]:.3f})')
    axes[0, 0].set_ylabel('True')
    axes[0, 0].set_xlabel('Predicted')
    
    # LR Layer 2
    cm = confusion_matrix(y_test, results_layer2['LR']['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=axes[0, 1],
                xticklabels=genre_names, yticklabels=genre_names)
    axes[0, 1].set_title(f'LR - Layer 2 (Acc: {results_layer2["LR"]["test_acc"]:.3f})')
    axes[0, 1].set_ylabel('True')
    axes[0, 1].set_xlabel('Predicted')
    
    # RF Layer 1
    cm = confusion_matrix(y_test, results_layer1['RF']['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[1, 0],
                xticklabels=genre_names, yticklabels=genre_names)
    axes[1, 0].set_title(f'RF - Layer 1 (Acc: {results_layer1["RF"]["test_acc"]:.3f})')
    axes[1, 0].set_ylabel('True')
    axes[1, 0].set_xlabel('Predicted')
    
    # RF Layer 2
    cm = confusion_matrix(y_test, results_layer2['RF']['predictions'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=axes[1, 1],
                xticklabels=genre_names, yticklabels=genre_names)
    axes[1, 1].set_title(f'RF - Layer 2 (Acc: {results_layer2["RF"]["test_acc"]:.3f})')
    axes[1, 1].set_ylabel('True')
    axes[1, 1].set_xlabel('Predicted')
    
    plt.tight_layout()
    plt.savefig('combined_confusion_matrices.png', dpi=150)
    plt.close()
    
    print("\nCombined confusion matrices saved.")

def create_final_results_table(raw_results, pca_results, layer1_results, layer2_results, dcnn_acc):
    """
    Create the complete comparison table like Table V.3 in the paper.
    """
    
    print("\n" + "="*100)
    print("FINAL RESULTS - TABLE V.3 COMPARISON")
    print("="*100)
    
    algorithms = ['LR', 'GDA', 'RF', 'SVM']
    
    # Header
    print(f"\n{'Features':<35} {'Type':<8} {'LR':<12} {'GDA':<12} {'RF':<12} {'SVM':<12}")
    print("-" * 100)
    
    # Raw input
    raw_train = [f"{raw_results[alg]['train_acc']:.4f}" for alg in algorithms]
    raw_test = [f"{raw_results[alg]['test_acc']:.4f}" for alg in algorithms]
    
    print(f"{'Raw flattened MFCC (25800)':<35} {'train':<8} {raw_train[0]:<12} {raw_train[1]:<12} {raw_train[2]:<12} {raw_train[3]:<12}")
    print(f"{'Raw flattened MFCC (25800)':<35} {'test':<8} {raw_test[0]:<12} {raw_test[1]:<12} {raw_test[2]:<12} {raw_test[3]:<12}")
    
    print()
    
    # PCA reduced
    pca_train = [f"{pca_results[alg]['train_acc']:.4f}" for alg in algorithms]
    pca_test = [f"{pca_results[alg]['test_acc']:.4f}" for alg in algorithms]
    
    print(f"{'PCA reduced (50)':<35} {'train':<8} {pca_train[0]:<12} {pca_train[1]:<12} {pca_train[2]:<12} {pca_train[3]:<12}")
    print(f"{'PCA reduced (50)':<35} {'test':<8} {pca_test[0]:<12} {pca_test[1]:<12} {pca_test[2]:<12} {pca_test[3]:<12}")
    
    print()
    
    # DCNN Layer 1
    l1_train = [f"{layer1_results[alg]['train_acc']:.4f}" for alg in algorithms]
    l1_test = [f"{layer1_results[alg]['test_acc']:.4f}" for alg in algorithms]
    
    print(f"{'DCNN Layer 1 (320)':<35} {'train':<8} {l1_train[0]:<12} {l1_train[1]:<12} {l1_train[2]:<12} {l1_train[3]:<12}")
    print(f"{'DCNN Layer 1 (320)':<35} {'test':<8} {l1_test[0]:<12} {l1_test[1]:<12} {l1_test[2]:<12} {l1_test[3]:<12}")
    
    print()
    
    # DCNN Layer 2
    l2_train = [f"{layer2_results[alg]['train_acc']:.4f}" for alg in algorithms]
    l2_test = [f"{layer2_results[alg]['test_acc']:.4f}" for alg in algorithms]
    
    print(f"{'DCNN Layer 2 (48)':<35} {'train':<8} {l2_train[0]:<12} {l2_train[1]:<12} {l2_train[2]:<12} {l2_train[3]:<12}")
    print(f"{'DCNN Layer 2 (48)':<35} {'test':<8} {l2_test[0]:<12} {l2_test[1]:<12} {l2_test[2]:<12} {l2_test[3]:<12}")
    
    print()
    print("-" * 100)
    print(f"{'DCNN (Baseline)':<35} {'test':<8} {dcnn_acc:<12}")
    print("="*100)
    
    # Find best performers
    print("\n KEY FINDINGS:")
    
    best_layer1 = max(algorithms, key=lambda alg: layer1_results[alg]['test_acc'])
    best_layer1_acc = layer1_results[best_layer1]['test_acc']
    
    best_layer2 = max(algorithms, key=lambda alg: layer2_results[alg]['test_acc'])
    best_layer2_acc = layer2_results[best_layer2]['test_acc']
    
    print(f"   • Best on Layer 1 features: {best_layer1} with {best_layer1_acc:.4f} accuracy")
    print(f"   • Best on Layer 2 features: {best_layer2} with {best_layer2_acc:.4f} accuracy")
    print(f"   • DCNN baseline: {dcnn_acc:.4f} accuracy")
    
    if best_layer1_acc > dcnn_acc or best_layer2_acc > dcnn_acc:
        print(f"\n    Classical algorithms OUTPERFORM the CNN! (Key paper finding)")
    
    print()

if __name__ == "__main__":
    
    # Load CNN extracted features
    print("Loading CNN extracted features...")
    X_train_l1, X_test_l1, X_train_l2, X_test_l2, y_train, y_test = load_cnn_features()
    
    # Load genre names
    genre_names = load_genre_names()
    
    print(f"\nLoaded features:")
    print(f"  Layer 1: Train={X_train_l1.shape}, Test={X_test_l1.shape}")
    print(f"  Layer 2: Train={X_train_l2.shape}, Test={X_test_l2.shape}")
    print(f"  Genres: {genre_names}")
    
    # Train classical algorithms on Layer 1 features
    print("\n" + "="*80)
    print("STEP 1: Training on DCNN Layer 1 Features")
    print("="*80)
    results_layer1 = train_classical_on_features(X_train_l1, X_test_l1, y_train, y_test, "DCNN Layer 1")
    
    # Train classical algorithms on Layer 2 features
    print("\n" + "="*80)
    print("STEP 2: Training on DCNN Layer 2 Features")
    print("="*80)
    results_layer2 = train_classical_on_features(X_train_l2, X_test_l2, y_train, y_test, "DCNN Layer 2")
    
    # Load baseline results (you need to run classical_baseline.py first to get these)
    # For now, we'll use placeholder values - replace with actual results
    print("\n" + "="*80)
    print("NOTE: Run 'classical_baseline.py' first to get baseline results")
    print("="*80)
    
    # Placeholder baseline results (replace with actual from classical_baseline.py)
    raw_results = {
        'LR': {'train_acc': 1.0, 'test_acc': 0.77},
        'GDA': {'train_acc': 0.8875, 'test_acc': 0.77},
        'RF': {'train_acc': 1.0, 'test_acc': 0.76},
        'SVM': {'train_acc': 1.0, 'test_acc': 0.28}
    }
    
    pca_results = {
        'LR': {'train_acc': 0.925, 'test_acc': 0.81},
        'GDA': {'train_acc': 0.84, 'test_acc': 0.79},
        'RF': {'train_acc': 1.0, 'test_acc': 0.77},
        'SVM': {'train_acc': 1.0, 'test_acc': 0.21}
    }
    
    dcnn_test_acc = 0.84  # Replace with actual DCNN test accuracy
    
    # Create final results table
    create_final_results_table(raw_results, pca_results, results_layer1, results_layer2, dcnn_test_acc)
    
    # Visualize features in 3D (like Figure IV.3 in paper)
    print("\n" + "="*80)
    print("Generating 3D PCA Visualizations...")
    print("="*80)
    
    visualize_features_3d(X_train_l1, X_test_l1, y_train, y_test, genre_names, "DCNN Layer 1")
    visualize_features_3d(X_train_l2, X_test_l2, y_train, y_test, genre_names, "DCNN Layer 2")
    
    # Plot confusion matrices
    print("\n" + "="*80)
    print("Generating Confusion Matrices...")
    print("="*80)
    
    plot_best_confusion_matrices(results_layer1, results_layer2, y_test, genre_names)
    
    print("\n" + "="*80)
    print(" ALL EXPERIMENTS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  • 3d_visualization_DCNN_Layer_1.png")
    print("  • 3d_visualization_DCNN_Layer_2.png")
    print("  • combined_confusion_matrices.png")
    print("\nKey Paper Finding:")
    print("  Classical algorithms trained on CNN features can OUTPERFORM the CNN itself!")