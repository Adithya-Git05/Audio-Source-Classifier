"""
Compare Random Forest and CNN models for audio classification.
Displays performance metrics side-by-side.
"""

import os
import pickle
from pathlib import Path
import sys

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("TensorFlow not installed. Install with: pip install tensorflow")
    raise

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def load_and_evaluate():
    """Load and evaluate both models on the same test set."""
    
    project_root = Path(__file__).parent
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    
    print("=" * 80)
    print("MODEL COMPARISON: Random Forest vs CNN")
    print("=" * 80)
    
    # Load feature data and split
    print("\nLoading data...")
    X = np.load(outputs_dir / "X.npy")
    y = np.load(outputs_dir / "y.npy")
    
    # Split data identically to training scripts
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Total samples: {len(X)}")
    print(f"Train set: {len(X_train)}, Test set: {len(X_test)}")
    
    # Load class names
    from src.data_loader import DataLoader
    loader = DataLoader()
    dataset_path = project_root / "dataset"
    audio_paths, labels_load, class_mapping, class_names = loader.load_dataset(
        str(dataset_path), balance=True
    )
    print(f"Classes: {class_names}")
    
    # Load Random Forest model
    print("\n" + "-" * 80)
    print("Loading Random Forest model...")
    try:
        with open(models_dir / "audio_classifier.pkl", "rb") as f:
            rf_model = pickle.load(f)
        
        rf_pred = rf_model.predict(X_test)
        rf_accuracy = accuracy_score(y_test, rf_pred)
        print(f"[OK] Random Forest loaded successfully")
        print(f"  Test Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
    except FileNotFoundError:
        print("[ERROR] Random Forest model not found. Run: python main.py")
        return
    
    # Load CNN model
    print("\n" + "-" * 80)
    print("Loading CNN model...")
    try:
        cnn_model = keras.models.load_model(models_dir / "cnn_genre_classifier.h5")
        
        # Regenerate spectrograms for test set
        print("Generating spectrograms for test set evaluation...")
        from src.cnn_model import SpectrogramGenerator
        from tqdm import tqdm
        
        # Get test audio file indices
        test_audio_paths_subset = [audio_paths[i] for i in range(len(y_train), len(y_train) + len(y_test))]
        
        # Generate spectrograms for test set
        spec_gen = SpectrogramGenerator(sample_rate=22050)
        X_test_cnn_list = []
        
        for audio_path in tqdm(test_audio_paths_subset, desc="Generating spectrograms"):
            try:
                spec = spec_gen.generate_spectrogram(audio_path)
                spec_norm = spec_gen.normalize_spectrogram(spec)
                spec_padded = spec_gen.pad_or_truncate(spec_norm)
                spec_final = np.expand_dims(spec_padded, axis=-1)
                X_test_cnn_list.append(spec_final)
            except Exception as e:
                print(f"  Warning: Could not process {audio_path}: {e}")
        
        if X_test_cnn_list:
            X_test_cnn = np.array(X_test_cnn_list)
            cnn_pred_proba = cnn_model.predict(X_test_cnn, verbose=0)
            cnn_pred = np.argmax(cnn_pred_proba, axis=1)
            cnn_accuracy = accuracy_score(y_test[:len(cnn_pred)], cnn_pred)
            print(f"[OK] CNN loaded successfully")
            print(f"  Test Accuracy: {cnn_accuracy:.4f} ({cnn_accuracy*100:.2f}%)")
        else:
            print("Could not generate CNN spectrograms")
            cnn_accuracy = None
            cnn_pred = None
            
    except FileNotFoundError:
        print("[ERROR] CNN model not found. Run: python train_cnn.py")
        return
    except Exception as e:
        print(f"[ERROR] Error loading CNN: {e}")
        import traceback
        traceback.print_exc()
        cnn_accuracy = None
        cnn_pred = None
    
    # Display comparison
    print("\n" + "=" * 80)
    print("PERFORMANCE COMPARISON")
    print("=" * 80)
    
    print(f"\nRandom Forest Accuracy:  {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
    
    if cnn_accuracy is not None:
        print(f"CNN Accuracy:             {cnn_accuracy:.4f} ({cnn_accuracy*100:.2f}%)")
        
        accuracy_diff = cnn_accuracy - rf_accuracy
        if accuracy_diff > 0:
            print(f"\n[RESULT] CNN performs {accuracy_diff:.4f} ({accuracy_diff*100:.2f}%) better than Random Forest")
        elif accuracy_diff < 0:
            print(f"\n[RESULT] Random Forest performs {-accuracy_diff:.4f} ({-accuracy_diff*100:.2f}%) better than CNN")
        else:
            print("\n[RESULT] Both models perform equally")
        
        print("\n" + "=" * 80)
        print("COMPARISON COMPLETE")
        print("=" * 80)
    else:
        print("\nRandom Forest model evaluated successfully.")
        print("CNN model could not be evaluated.")


if __name__ == "__main__":
    load_and_evaluate()
