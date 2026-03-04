"""
Training script for CNN-based music genre classification.
Uses Mel spectrograms and convolutional neural networks.
"""

import os
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader import DataLoader
from cnn_model import SpectrogramGenerator, CNNModel
from utils import ModelSaver, Visualizer


def main():
    """Execute CNN-based music genre classification pipeline."""

    project_root = Path(__file__).parent
    models_dir = project_root / "models"
    outputs_dir = project_root / "outputs"
    dataset_path = project_root / "dataset"

    print("=" * 80)
    print("CNN-BASED MUSIC GENRE CLASSIFICATION PIPELINE")
    print("=" * 80)
    print("Architecture: Mel Spectrogram -> CNN -> Genre Prediction")
    print("=" * 80)

    try:
        # Step 1: Load Dataset
        print("\n[STEP 1] Loading Dataset from Folder Structure")
        print("-" * 80)

        data_loader = DataLoader(sample_rate=22050)
        audio_paths, labels, class_mapping, class_names = data_loader.load_dataset(
            str(dataset_path),
            balance=True
        )

        print(f"Classes: {class_names}")
        print(f"Total audio files: {len(audio_paths)}")

        # Step 2: Generate Spectrograms
        print("\n[STEP 2] Generating Mel Spectrograms")
        print("-" * 80)

        spectrogram_gen = SpectrogramGenerator(sample_rate=22050, n_mels=128, duration=30.0)
        spectrograms, failed_indices = spectrogram_gen.batch_generate(audio_paths)

        # Remove failed samples from labels using the failed indices
        if failed_indices:
            # Create boolean mask for valid samples
            valid_mask = np.ones(len(audio_paths), dtype=bool)
            valid_mask[failed_indices] = False
            
            labels = labels[valid_mask]
            audio_paths = [p for i, p in enumerate(audio_paths) if valid_mask[i]]
            
            # spectrograms are already filtered (only contains successful loads)

        print(f"Spectrogram shape: {spectrograms.shape}")
        print(f"Height (Mel bins): {spectrograms.shape[1]}")
        print(f"Width (Time steps): {spectrograms.shape[2]}")
        print(f"Channels: {spectrograms.shape[3]}")

        # Step 3: Encode labels
        print("\n[STEP 3] Encoding Labels")
        print("-" * 80)

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(labels)
        y_categorical = to_categorical(y_encoded, num_classes=len(class_names))

        print(f"Encoded labels shape: {y_categorical.shape}")
        print(f"Classes: {class_names}")

        # Step 4: Train/Test Split
        print("\n[STEP 4] Splitting Data (Stratified 80/20)")
        print("-" * 80)

        X_train, X_test, y_train, y_test = train_test_split(
            spectrograms,
            y_categorical,
            test_size=0.2,
            random_state=42,
            stratify=y_encoded
        )

        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")

        # Additional split for validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.2,
            random_state=42,
            stratify=np.argmax(y_train, axis=1)
        )

        print(f"Validation set: {X_val.shape[0]} samples")

        # Step 5: Build CNN Model
        print("\n[STEP 5] Building CNN Architecture")
        print("-" * 80)

        cnn_model = CNNModel(num_genres=len(class_names))
        input_shape = X_train.shape[1:]  # (height, width, channels)
        cnn_model.build_model(input_shape)

        print(f"Input shape: {input_shape}")
        print("Model architecture:")
        cnn_model.model.summary()

        # Step 6: Train Model
        print("\n[STEP 6] Training CNN Model")
        print("-" * 80)

        history = cnn_model.train(
            X_train, y_train,
            X_val, y_val,
            epochs=20,
            batch_size=16,
            verbose=1
        )

        # Step 7: Evaluate Model
        print("\n[STEP 7] Evaluating CNN Model")
        print("-" * 80)

        results = cnn_model.evaluate(X_test, y_test)

        print(f"\nTest Accuracy: {results['accuracy']:.4f}")
        print(f"Test Loss: {results['loss']:.4f}")

        # Print per-class metrics
        from sklearn.metrics import classification_report, confusion_matrix

        y_pred = results["predictions"]
        y_test_labels = results["true_labels"]

        print("\nClassification Report:")
        print(classification_report(
            y_test_labels,
            y_pred,
            target_names=class_names,
            digits=4
        ))

        cm = confusion_matrix(y_test_labels, y_pred)
        print("\nConfusion Matrix:")
        print(cm)

        # Step 8: Save Model
        print("\n[STEP 8] Saving Model and Artifacts")
        print("-" * 80)

        model_path = models_dir / "cnn_genre_classifier.h5"
        cnn_model.save(str(model_path))

        # Step 9: Visualizations
        print("\n[STEP 9] Generating Visualizations")
        print("-" * 80)

        # Confusion matrix
        confusion_matrix_path = outputs_dir / "cnn_confusion_matrix.png"
        Visualizer.plot_confusion_matrix(
            cm,
            class_names,
            str(confusion_matrix_path)
        )

        # Training history
        history_path = outputs_dir / "cnn_training_history.png"
        Visualizer.plot_training_history(history, str(history_path))

        # Example spectrograms
        spectrogram_path = outputs_dir / "spectrogram_examples.png"
        Visualizer.plot_spectrogram_examples(
            spectrograms[:10],
            y_encoded[:10],
            class_names,
            str(spectrogram_path)
        )

        print("\n" + "=" * 80)
        print("CNN PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"Model saved to: {model_path}")
        print(f"Visualizations saved to: {outputs_dir}/")
        print("=" * 80)

    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
